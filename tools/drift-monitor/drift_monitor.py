"""Hand vs Index controller drift monitor for Space Calibrator.

Space Calibrator aligns Lighthouse space to the ALVR headset's space once, and base station re-solves and other drift
can move it afterwards. The Vision Pro tracks the hands the Index controllers are strapped to, so its hand poses say
where each controller should be. This reads the HMD and both Index controllers from SteamVR at 100 Hz and the
headset's head-relative hand poses (the ALVR client's hand pose stream, Bonjour _alvrhands._tcp, port 9965), keeps
only still, well-tracked moments, and every few minutes fits how far Lighthouse space has moved from headset space.

  python drift_monitor.py [--headset IP[:PORT]] [--port 9964] [--autocorrect] [--set NAME=VALUE ...]

It needs a baseline first: the rigid offset from each hand to its controller, learned at a known-good moment. That
happens by itself when Space Calibrator's calibration changes (calibrate, then stand still), or on POST /baseline.
While it learns (~40 s), hold your hands still for a second or two at a time, in a few different poses.

HTTP control (default port 9964):
  GET  /status                state, last estimate, gate statistics, Space Calibrator status
  POST /baseline              learn the baseline now
  POST /reset                 drop the current window, estimates and alert state (keeps the baseline)
  POST /autocorrect?on=0|1    send corrections to Space Calibrator when an estimate is confident
  GET  /drift.csv             every window's result

Each window is logged to drift.csv, with the reasons when it fails a quality gate. Past --threshold-cm or
--threshold-deg it speaks an alert, and with auto-correct on (here and in Space Calibrator) it sends Space Calibrator
the inverse of the drift, capped, over UDP 127.0.0.1:9966. The Params class in drift_estimator.py lists every tunable;
--set changes one. Needs openvr, numpy and zeroconf. Runs as an OpenVR background app that never starts SteamVR,
waits for it and reconnects; under pythonw it logs to drift_monitor.log.
"""

from __future__ import annotations

import argparse
import csv
import http.client
import json
import math
import os
import socket
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import openvr

import drift_estimator as de

HERE = Path(__file__).resolve().parent
HEADSET_PORT = 9965
CSV_COLUMNS = ["time", "local_time", "passed", "reasons", "left_samples", "right_samples", "bins", "drift_cm",
               "drift_x_cm", "drift_y_cm", "drift_z_cm", "yaw_deg", "pitch_deg", "roll_deg", "pitch_ori_deg",
               "roll_ori_deg", "yaw_pos_deg", "yaw_ori_deg", "residual_cm", "se_cm", "se_deg", "lr_cm",
               "lr_yaw_deg", "grip_left_cm", "grip_right_cm", "grip_left_deg", "grip_right_deg", "centroid_x",
               "centroid_y", "centroid_z", "alert", "correction_id", "correction_accepted", "correction_error",
               "rejected_samples"]
_PERF_START, _UNIX_START = time.perf_counter(), time.time()


def now() -> float:
    """PC Unix time from the monotonic clock, so a wall clock step can't reorder samples."""
    return _UNIX_START + time.perf_counter() - _PERF_START


def log(message: str):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}", flush=True)


def speak(text: str):
    """Says text with Windows' speech synthesizer in a separate process, so it never holds up tracking."""
    log(f"say: {text}")
    if sys.platform != "win32":
        return
    script = ("Add-Type -AssemblyName System.Speech; "
              "(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak($env:DRIFT_MONITOR_SAY)")
    try:
        subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                         env=dict(os.environ, DRIFT_MONITOR_SAY=text), stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except OSError as error:
        log(f"speech failed: {error}")


# ---------------------------------------------------------------- Space Calibrator

class SpaceCalibrator:
    """Client for the Space Calibrator fork's control port: JSON datagrams, each answered by a reply to the sender."""

    def __init__(self, address: tuple[str, int], timeout: float = 1.0):
        self.address, self.timeout = address, timeout
        self.lock = threading.Lock()
        self.socket: socket.socket | None = None

    def request(self, message: dict) -> dict | None:
        with self.lock:
            try:
                if self.socket is None:
                    self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                    self.socket.bind(("127.0.0.1", 0))
                self.socket.setblocking(False)
                try:
                    while True:
                        self.socket.recvfrom(65536)
                except OSError:
                    pass
                self.socket.sendto(json.dumps(message).encode(), self.address)
                deadline = time.monotonic() + self.timeout
                while (remaining := deadline - time.monotonic()) > 0:
                    self.socket.settimeout(remaining)
                    reply = json.loads(self.socket.recvfrom(65536)[0])
                    if reply.get("type") == message["type"] and reply.get("id") == message.get("id", reply.get("id")):
                        return reply
            except (OSError, ValueError):
                # Windows reports an earlier datagram's ICMP port-unreachable on the next receive; start over.
                if self.socket is not None:
                    self.socket.close()
                self.socket = None
            return None

    def status(self) -> dict | None:
        return self.request({"v": 1, "type": "status"})

    def correct(self, correction_id: int, rotation: list, translation: list, blend_seconds: float,
                reason: str) -> dict | None:
        return self.request({"v": 1, "type": "correct", "id": correction_id, "rotation": rotation,
                             "translation": translation, "blend_seconds": blend_seconds, "reason": reason})


# ---------------------------------------------------------------- monitor state

class Monitor:
    """Everything between the samples and the results: pairing, gates, the baseline, windows, alerts and
    corrections. step() advances it; the other public methods may be called from any thread."""

    def __init__(self, params: de.Params, data_dir: Path, calibrator, say=speak, autocorrect: bool | None = None,
                 clock=now):
        self.params = params
        self.data_dir = data_dir
        self.calibrator = calibrator
        self.say = say
        self.clock = clock
        self.lock = threading.RLock()
        self.history = de.PoseHistory()
        self.headset_clock = de.ClockMapper()
        self.pairer = de.Pairer(params)
        self.pending: deque[de.HandSample] = deque()
        self.pairs: deque[de.Pair] = deque()
        self.learning: dict | None = None
        self.learning_result: str | None = None
        self.invalid_until = 0.0
        self.invalid_reason = "starting"
        self.next_estimate: float | None = None
        self.estimates: deque[de.Estimate] = deque(maxlen=10)
        self.streak: list[de.Estimate] = []
        self.sample_stats: Counter = Counter()
        self.window_samples: Counter = Counter()
        self.window_stats: Counter = Counter()
        self.calibrator_state: dict = {"reply": False}
        self.next_calibrator_poll = 0.0
        self.last_correction: dict | None = None
        self.correction_id = int(time.time())
        self.last_alert: dict | None = None
        self.note: str | None = None
        self.steamvr_connected = False
        self.devices: dict = {}
        self.headset: dict = {"connected": None, "lines": 0}
        self.base_moves: deque = deque(maxlen=20)
        self.baseline_path = data_dir / "baseline.json"
        self.state_path = data_dir / "drift_monitor_state.json"
        self.csv_path = data_dir / "drift.csv"
        self.baseline = self._load_json(self.baseline_path)
        if self.baseline and self.baseline.get("reference") != params.reference:
            log(f"baseline was learned for the {self.baseline.get('reference')} joint, not {params.reference}; relearn")
            self.baseline = None
        saved = self._load_json(self.state_path) or {}
        self.autocorrect = bool(saved.get("autocorrect", False)) if autocorrect is None else autocorrect
        self._save_state()

    @staticmethod
    def _load_json(path: Path) -> dict | None:
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            return None

    def _save_state(self):
        self.state_path.write_text(json.dumps({"autocorrect": self.autocorrect}))

    # ------------------------------------------------------------ inputs (any thread)

    def add_hands_line(self, line: dict, received: float):
        samples = de.parse_hands_line(line, received, self.params.reference)
        if "sent" in line:
            self.headset_clock.add(float(line["sent"]), received)
        with self.lock:
            self.headset["lines"] += 1
            self.headset["last_line"] = received
            seen = self.headset.setdefault("last_t", {})
            for sample in samples:
                # The stream repeats the latest sample after a second without hand updates.
                if sample.t > seen.get(sample.hand, 0.0):
                    seen[sample.hand] = sample.t
                    self.pending.append(sample)
            while len(self.pending) > 20000:
                self.pending.popleft()

    def set_headset(self, address: str | None):
        with self.lock:
            self.headset["connected"] = address
            if address:
                log(f"hand stream from {address}")

    def set_steamvr(self, connected: bool, devices: dict | None = None):
        with self.lock:
            self.steamvr_connected = connected
            if devices is not None:
                self.devices = devices

    def base_stations_moved(self, t: float, moves: list[dict]):
        with self.lock:
            self.base_moves.append({"t": time.time(), "moves": moves})
            log("base station pose changed: " + ", ".join(
                f"{m['serial']} {m['distance_cm']:.1f} cm {m['angle_deg']:.2f} deg" for m in moves))
            self._invalidate("base station moved", t + self.params.base_quiet_seconds)

    # ------------------------------------------------------------ control (HTTP thread)

    def request_baseline(self, reason: str = "requested") -> dict:
        with self.lock:
            self._start_learning(reason, self.clock())
            return {"learning": True, "collect_from_s": self.params.learn_delay}

    def reset(self) -> dict:
        with self.lock:
            self.pairs.clear()
            self.estimates.clear()
            self.streak = []
            self.sample_stats.clear()
            self.window_samples.clear()
            self.window_stats.clear()
            self.last_alert = None
            self.learning = None
            self.note = None
            self.next_estimate = self.clock() + self.params.interval_seconds
            log("reset")
            return {"reset": True}

    def set_autocorrect(self, on: bool) -> dict:
        with self.lock:
            self.autocorrect = on
            self._save_state()
            log(f"auto-correct {'on' if on else 'off'}")
            return {"autocorrect": on}

    # ------------------------------------------------------------ processing (estimator thread)

    def step(self, t: float):
        polled = t >= self.next_calibrator_poll
        if polled:
            self.next_calibrator_poll = t + 5.0
            status = self.calibrator.status()
        with self.lock:
            if polled:
                self._apply_calibrator_status(t, status)
            self._process_samples(t)
            self._learn(t)
            if self.baseline and not self.learning:
                if self.next_estimate is None:
                    self.next_estimate = max(t, self.invalid_until) + self.params.interval_seconds
                elif t >= self.next_estimate:
                    self._estimate(t)

    def _invalidate(self, reason: str, until: float):
        if until >= self.invalid_until:
            self.invalid_until, self.invalid_reason = until, reason
        self.pairs = deque(pair for pair in self.pairs if pair.t >= until)
        self.streak = []
        self.next_estimate = max(self.next_estimate or 0.0, until + self.params.interval_seconds)

    def _start_learning(self, reason: str, t: float):
        collect_from = t + self.params.learn_delay
        self.learning = {"reason": reason, "requested": t, "collect_from": collect_from, "pairs": {0: [], 1: []}}
        self.learning_result = None
        self._invalidate("learning the baseline", collect_from)
        log(f"learning the baseline ({reason}); hold still in a few hand poses")

    def _process_samples(self, t: float):
        p = self.params
        while self.pending and self.pending[0].received < t - 30:
            self.pending.popleft()
            self.sample_stats["no_openvr_data"] += 1
        latest, offset = self.history.latest, self.headset_clock.offset
        if latest is None or offset is None:
            return
        ready = []
        while self.pending and self.pending[0].t + offset <= latest - p.still_span - 0.02:
            ready.append(self.pending.popleft())
        if not ready:
            return
        times, rows = self.history.window(min(s.t for s in ready) + offset - p.still_span - 0.2,
                                          max(s.t for s in ready) + offset + p.still_span + 0.2)
        for sample, pair, reasons in self.pairer.pair(ready, times, rows, offset):
            if pair is not None and pair.t < self.invalid_until:
                pair, reasons = None, [self.invalid_reason]
            self.sample_stats["samples"] += 1
            self.window_samples["samples"] += 1
            if pair is None:
                for reason in reasons:
                    self.sample_stats[reason] += 1
                    self.window_samples[reason] += 1
                continue
            self.sample_stats["accepted"] += 1
            self.window_samples["accepted"] += 1
            if self.learning:
                self.learning["pairs"][pair.hand].append(pair)
            else:
                self.pairs.append(pair)
        cutoff = max(t - p.window_seconds, self.invalid_until)
        while self.pairs and self.pairs[0].t < cutoff:
            self.pairs.popleft()

    def _learn(self, t: float):
        p = self.params
        if not self.learning:
            return
        pairs = self.learning["pairs"]
        counts = {h: len(pairs[h]) for h in (0, 1)}
        bins = {h: len({int(pair.t) for pair in pairs[h]}) for h in (0, 1)}
        if all(counts[h] >= p.learn_samples and bins[h] >= p.learn_bins for h in (0, 1)):
            hands = {name: de.learn_baseline(pairs[index]) for index, name in enumerate(de.HANDS)}
            self.baseline = {
                "version": 1, "learned_at": time.time(), "reason": self.learning["reason"],
                "reference": p.reference, "hands": hands,
                "controllers": {name: (self.devices.get(name) or {}).get("serial") for name in de.HANDS},
                "calibration_changed_at": self.calibrator_state.get("calibration_changed_at"),
            }
            self.baseline_path.write_text(json.dumps(self.baseline, indent=1))
            self.learning_result = "learned " + ", ".join(
                f"{name} {hands[name]['samples']} samples (spread {hands[name]['spread_cm']:.2f} cm, "
                f"{hands[name]['spread_deg']:.1f} deg)" for name in de.HANDS)
            log(f"baseline {self.learning_result}")
            self.learning = None
            self.estimates.clear()
            self._invalidate("baseline learned", t)
        elif t - self.learning["collect_from"] > p.learn_timeout:
            self.learning_result = "failed: " + ", ".join(
                f"{name} {counts[i]} clean samples in {bins[i]} s" for i, name in enumerate(de.HANDS))
            log(f"baseline {self.learning_result}; the previous baseline stays")
            self.learning = None
            self._invalidate("baseline learning failed", t)

    def _apply_calibrator_status(self, t: float, status: dict | None):
        p = self.params
        previous = self.calibrator_state
        if status is None:
            if previous.get("reply"):
                log("Space Calibrator stopped answering")
            self.calibrator_state = {**previous, "reply": False}
            return
        state = {
            "reply": True, "polled": time.time(), "calibrated": bool(status.get("calibrated")),
            "calibration_changed_at": status.get("calibration_changed_at"),
            "auto_correct": bool(status.get("auto_correct")), "lock": status.get("lock") or {},
            "last_correction": status.get("last_correction"),
        }
        self.calibrator_state = state
        if not previous.get("reply"):
            # First answer, or Space Calibrator restarted: take its state as the reference.
            log(f"Space Calibrator answering (calibrated {state['calibrated']}, auto-correct {state['auto_correct']})")
            return
        lock_moved = state["lock"].get("events") != (previous.get("lock") or {}).get("events")
        if state["calibration_changed_at"] != previous.get("calibration_changed_at"):
            ours = bool(self.last_correction and self.last_correction["accepted"]
                        and t - self.last_correction["t"] < p.blend_seconds + 20)
            reported = state["last_correction"] or {}
            if self.last_correction and reported.get("id") == self.last_correction["id"]:
                ours = True
            if ours:
                kind = "our correction"
            elif lock_moved:
                kind = "base station lock"
            elif state["last_correction"] != previous.get("last_correction"):
                kind = "another correction"
            else:
                kind = "calibration"
            log(f"Space Calibrator calibration changed ({kind})")
            self._invalidate(f"calibration changed ({kind})", t + p.settle_seconds)
            if kind == "calibration":
                self._start_learning("Space Calibrator calibrated", t)
        elif lock_moved:
            log("Space Calibrator's base station lock adjusted the calibration")
            self._invalidate("base station lock", t + p.settle_seconds)

    def _estimate(self, t: float):
        p = self.params
        self.next_estimate = t + p.interval_seconds
        start = max(t - p.window_seconds, self.invalid_until)
        pairs = [pair for pair in self.pairs if pair.t >= start]
        baselines = {index: de.baseline_matrix(self.baseline["hands"][name]) for index, name in enumerate(de.HANDS)}
        estimate = de.fit_drift(pairs, baselines, p, t)
        # Each offset is specific to how that controller sits in its strap.
        learned_with = self.baseline.get("controllers") or {}
        for name in de.HANDS:
            serial = (self.devices.get(name) or {}).get("serial")
            if learned_with.get(name) and serial and serial != learned_with[name]:
                estimate.reasons.append(f"controller changed since the baseline: {name} is {serial}, "
                                        f"was {learned_with[name]}")
        self.estimates.append(estimate)
        self.window_stats["windows"] += 1
        rejected = {k: v for k, v in self.window_samples.items() if k not in ("samples", "accepted")}
        self.window_samples.clear()
        if estimate.passed:
            self.window_stats["passed"] += 1
            self.streak.append(estimate)
        else:
            for reason in estimate.reasons:
                self.window_stats[reason.split(":")[0]] += 1
            if not estimate.data_limited:
                self.streak = []

        alert, record = False, None
        if estimate.passed and estimate.over_threshold(p):
            record = self._maybe_correct(t, estimate)
            last = self.last_alert
            alert = (record is not None or last is None or t - last["t"] >= p.alert_repeat_seconds
                     or estimate.drift_cm >= 1.5 * last["drift_cm"] + 0.5
                     or abs(estimate.yaw_deg) >= 1.5 * abs(last["yaw_deg"]) + 0.3)
            if alert:
                self.last_alert = {"t": t, "drift_cm": estimate.drift_cm, "yaw_deg": estimate.yaw_deg}
                text = f"Controller drift {estimate.drift_cm:.1f} centimeters, {abs(estimate.yaw_deg):.1f} degrees"
                if record and record["accepted"]:
                    text += ", corrected"
                self.say(text)
        elif estimate.passed:
            self.note = None

        summary = estimate.summary()
        if estimate.passed:
            log(f"window: drift {estimate.drift_cm:.2f} cm "
                f"({' '.join(f'{a} {v:+.2f}' for a, v in zip('xyz', estimate.drift_vector_cm))}), "
                f"yaw {estimate.yaw_deg:+.2f} deg, pitch {estimate.pitch_deg:+.2f}, roll {estimate.roll_deg:+.2f}, "
                f"residual {estimate.residual_cm:.2f} cm, {estimate.samples[0]}+{estimate.samples[1]} samples"
                + (" -> ALERT" if alert else "")
                + (f", correction {record['id']} {'accepted' if record['accepted'] else 'failed: ' + str(record['error'])}"
                   if record else "")
                + (f" ({self.note})" if self.note and estimate.over_threshold(p) and not record else ""))
        else:
            log("window rejected: " + "; ".join(estimate.reasons)
                + ("; samples rejected: " + ", ".join(f"{k} {v}" for k, v in sorted(rejected.items())) if rejected else ""))
        self._write_csv(summary, alert, record, rejected)

    def _maybe_correct(self, t: float, estimate: de.Estimate) -> dict | None:
        p = self.params
        state = self.calibrator_state
        if not self.autocorrect:
            self.note = "auto-correct is off"
        elif len(self.streak) < p.confirm_windows or not de.agree(self.streak[-p.confirm_windows:], p):
            self.note = f"waiting for {p.confirm_windows} agreeing windows"
        elif not state.get("reply"):
            self.note = "Space Calibrator isn't answering on its control port"
        elif not state.get("calibrated"):
            self.note = "Space Calibrator isn't calibrated"
        elif not state.get("auto_correct"):
            self.note = "auto-correct is off in Space Calibrator"
        elif self.last_correction and t - self.last_correction["t"] < p.correction_interval:
            self.note = "a correction was sent less than correction_interval ago"
        else:
            rotation, translation, shift_cm, yaw_deg = de.correction(estimate, p)
            self.correction_id += 1
            reason = (f"drift monitor: {estimate.drift_cm:.2f} cm, yaw {estimate.yaw_deg:+.2f} deg, "
                      f"{sum(estimate.samples)} samples")
            reply = self.calibrator.correct(self.correction_id, rotation, translation, p.blend_seconds, reason)
            accepted = bool(reply and reply.get("accepted"))
            self.last_correction = {
                "id": self.correction_id, "t": t, "time": time.time(), "rotation": rotation,
                "translation": translation, "shift_cm": round(shift_cm, 3), "yaw_deg": round(yaw_deg, 3),
                "accepted": accepted, "error": None if accepted else (reply or {}).get("error", "no reply"),
            }
            log(f"correction {self.correction_id}: shift {shift_cm:.2f} cm, yaw {yaw_deg:+.2f} deg -> "
                f"{'accepted' if accepted else self.last_correction['error']}")
            self.note = None
            if accepted:
                self._invalidate("correction applied", t + p.blend_seconds + p.settle_seconds)
            return self.last_correction
        return None

    def _write_csv(self, summary: dict, alert: bool, record: dict | None, rejected: dict):
        new = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
        vector = summary.get("drift_vector_cm") or ["", "", ""]
        centroid = summary.get("centroid") or ["", "", ""]
        row = [round(time.time(), 3), time.strftime("%Y-%m-%d %H:%M:%S"), int(summary["passed"]),
               "; ".join(summary["reasons"]), summary["samples"]["left"], summary["samples"]["right"],
               summary["bins"], summary.get("drift_cm", ""), *vector,
               *[summary.get(k, "") for k in ("yaw_deg", "pitch_deg", "roll_deg", "pitch_ori_deg", "roll_ori_deg",
                                              "yaw_pos_deg", "yaw_ori_deg", "residual_cm", "se_cm", "se_deg",
                                              "lr_cm", "lr_yaw_deg")],
               *(summary.get("grip_cm") or ["", ""]), *(summary.get("grip_deg") or ["", ""]),
               *centroid, int(alert), record["id"] if record else "",
               int(record["accepted"]) if record else "", (record or {}).get("error") or "",
               ";".join(f"{k}={v}" for k, v in sorted(rejected.items()))]
        try:
            with open(self.csv_path, "a", newline="") as f:
                writer = csv.writer(f)
                if new:
                    writer.writerow(CSV_COLUMNS)
                writer.writerow(row)
        except OSError as error:
            log(f"couldn't write {self.csv_path.name}: {error}")

    # ------------------------------------------------------------ status

    def status(self) -> dict:
        with self.lock:
            t = self.clock()
            if not self.steamvr_connected:
                state = "waiting_for_steamvr"
            elif not self.headset.get("connected"):
                state = "waiting_for_headset"
            elif self.learning:
                state = "learning"
            elif not self.baseline:
                state = "no_baseline"
            elif t < self.invalid_until:
                state = "settling"
            else:
                state = "monitoring"
            learning = None
            if self.learning:
                pairs = self.learning["pairs"]
                learning = {
                    "reason": self.learning["reason"],
                    "collecting": t >= self.learning["collect_from"],
                    "elapsed_s": round(t - self.learning["collect_from"], 1),
                    "samples": {name: len(pairs[i]) for i, name in enumerate(de.HANDS)},
                    "seconds": {name: len({int(pair.t) for pair in pairs[i]}) for i, name in enumerate(de.HANDS)},
                    "needed": {"samples": self.params.learn_samples, "seconds": self.params.learn_bins},
                }
            window_pairs = [pair for pair in self.pairs if pair.t >= max(t - self.params.window_seconds,
                                                                         self.invalid_until)]
            offset = self.headset_clock.offset
            headset = dict(self.headset)
            headset.pop("last_t", None)
            if "last_line" in headset:
                headset["last_line_age_s"] = round(t - headset.pop("last_line"), 2)
            headset["clock_offset_s"] = round(offset, 4) if offset is not None else None
            return {
                "state": state,
                "settling": {"reason": self.invalid_reason, "remaining_s": round(self.invalid_until - t, 1)}
                if t < self.invalid_until else None,
                "steamvr_connected": self.steamvr_connected,
                "devices": self.devices,
                "headset": headset,
                "baseline": self.baseline,
                "learning": learning,
                "learning_result": self.learning_result,
                "window": {
                    "samples": {name: sum(1 for pair in window_pairs if pair.hand == i)
                                for i, name in enumerate(de.HANDS)},
                    "seconds": len({(pair.hand, int(pair.t)) for pair in window_pairs}),
                    "next_estimate_in_s": round(self.next_estimate - t, 1) if self.next_estimate else None,
                    "rejected_samples": {k: v for k, v in self.window_samples.items() if k not in ("samples", "accepted")},
                },
                "last_estimate": self.estimates[-1].summary() if self.estimates else None,
                "recent_passed": [e.summary() for e in self.estimates if e.passed][-3:],
                "agreeing_windows": len(self.streak),
                "gate_stats": {"samples": dict(self.sample_stats), "windows": dict(self.window_stats)},
                "autocorrect": self.autocorrect,
                "note": self.note,
                "space_calibrator": self.calibrator_state,
                "last_correction": self.last_correction,
                "last_alert": self.last_alert,
                "base_station_moves": list(self.base_moves)[-5:],
                "params": vars(self.params),
            }


# ---------------------------------------------------------------- headset hand stream

def discover_headset(timeout: float = 3.0) -> str | None:
    try:
        from zeroconf import ServiceBrowser, Zeroconf
    except ImportError:
        return None
    found: list[str] = []

    class Listener:
        def add_service(self, zc, type_, name):
            info = zc.get_service_info(type_, name, timeout=2000)
            if info:
                found.extend(f"{a}:{info.port}" for a in info.parsed_addresses() if ":" not in a)

        def update_service(self, *args):
            pass

        def remove_service(self, *args):
            pass

    zc = Zeroconf()
    try:
        ServiceBrowser(zc, "_alvrhands._tcp.local.", Listener())
        deadline = time.time() + timeout
        while not found and time.time() < deadline:
            time.sleep(0.1)
    finally:
        zc.close()
    return found[0] if found else None


class HandStream(threading.Thread):
    """Reads the headset's /hands stream into the monitor, finding the headset by Bonjour unless told where it is."""

    def __init__(self, monitor: Monitor, headset: str | None):
        super().__init__(daemon=True)
        self.monitor, self.headset = monitor, headset

    def run(self):
        backoff = 1.0
        waiting_logged = False
        while True:
            target = self.headset or os.environ.get("ALVR_HANDS_HEADSET") or discover_headset()
            if not target:
                if not waiting_logged:
                    log("waiting for the headset (Bonjour _alvrhands._tcp); is ALVR's hand pose stream on?")
                    waiting_logged = True
                time.sleep(backoff)
                backoff = min(backoff * 2, 10.0)
                continue
            host, _, port = target.partition(":")
            try:
                self._read(host, int(port or HEADSET_PORT))
                backoff = 1.0
            except (OSError, http.client.HTTPException, ValueError) as error:
                log(f"hand stream from {target} ended: {error}")
            self.monitor.set_headset(None)
            waiting_logged = False
            time.sleep(backoff)
            backoff = min(backoff * 2, 10.0)

    def _read(self, host: str, port: int):
        connection = http.client.HTTPConnection(host, port, timeout=5)
        connection.request("GET", "/hands?hz=30")
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}: {response.read(200)!r}")
        self.monitor.set_headset(f"{host}:{port}")
        while True:
            line = response.fp.readline()
            if not line:
                raise ValueError("stream closed")
            received = now()
            try:
                data = json.loads(line)
            except ValueError:
                continue
            self.monitor.add_hands_line(data, received)


# ---------------------------------------------------------------- SteamVR

def pose_row(pose) -> list[float]:
    """[x, y, z, qw, qx, qy, qz] from an OpenVR pose."""
    m = pose.mDeviceToAbsoluteTracking
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0:
        s = 0.5 / math.sqrt(trace + 1.0)
        q = (0.25 / s, (m[2][1] - m[1][2]) * s, (m[0][2] - m[2][0]) * s, (m[1][0] - m[0][1]) * s)
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = 2.0 * math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2])
        q = ((m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s)
    elif m[1][1] > m[2][2]:
        s = 2.0 * math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2])
        q = ((m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s)
    else:
        s = 2.0 * math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1])
        q = ((m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s)
    norm = math.sqrt(sum(v * v for v in q)) or 1.0
    return [m[0][3], m[1][3], m[2][3], *(v / norm for v in q)]


def pose_ok(pose) -> bool:
    return bool(pose.bDeviceIsConnected and pose.bPoseIsValid
                and pose.eTrackingResult == openvr.TrackingResult_Running_OK)


class SteamVR:
    """Reads the HMD and both Index controllers into the monitor's history, and watches base station poses."""
    CONTROLLER_EVENTS = (openvr.VREvent_TrackedDeviceActivated, openvr.VREvent_TrackedDeviceDeactivated,
                         openvr.VREvent_TrackedDeviceUpdated, openvr.VREvent_TrackedDeviceRoleChanged)

    def __init__(self, monitor: Monitor, rate: float):
        self.monitor, self.rate = monitor, rate

    def run(self):
        while True:
            try:
                vr = openvr.init(openvr.VRApplication_Background)
            except openvr.OpenVRError:
                time.sleep(3)
                continue
            log("connected to SteamVR")
            self.monitor.set_steamvr(True)
            try:
                self._poll(vr)
            except Exception:
                log("SteamVR loop failed:\n" + traceback.format_exc())
            finally:
                self.monitor.set_steamvr(False, {})
                openvr.shutdown()
                log("disconnected from SteamVR")
            time.sleep(3)

    @staticmethod
    def _describe(vr, index: int) -> dict:
        def prop(p):
            try:
                return vr.getStringTrackedDeviceProperty(index, p)
            except openvr.OpenVRError:
                return ""
        try:
            role = vr.getInt32TrackedDeviceProperty(index, openvr.Prop_ControllerRoleHint_Int32)
        except openvr.OpenVRError:
            role = openvr.TrackedControllerRole_Invalid
        return {"index": index, "class": vr.getTrackedDeviceClass(index), "serial": prop(openvr.Prop_SerialNumber_String),
                "model": prop(openvr.Prop_ModelNumber_String),
                "tracking_system": prop(openvr.Prop_TrackingSystemName_String), "role": role}

    @staticmethod
    def _controllers(devices: dict) -> dict:
        """Lighthouse controllers by hand, from SteamVR's role hint, else from the model name (Knuckles Left/Right).
        Other controllers, like ALVR's own, are ignored."""
        hands: dict = {}
        for d in devices.values():
            if d["class"] != openvr.TrackedDeviceClass_Controller or d["tracking_system"] != "lighthouse":
                continue
            name = f"{d['model']} {d['serial']}".lower()
            if d["role"] == openvr.TrackedControllerRole_LeftHand or (d["role"] != openvr.TrackedControllerRole_RightHand and "left" in name):
                hands.setdefault("left", d)
            elif d["role"] == openvr.TrackedControllerRole_RightHand or "right" in name:
                hands.setdefault("right", d)
        return hands

    def _poll(self, vr):
        event = openvr.VREvent_t()
        poses = (openvr.TrackedDevicePose_t * openvr.k_unMaxTrackedDeviceCount)()
        raw = (openvr.TrackedDevicePose_t * openvr.k_unMaxTrackedDeviceCount)()
        devices: dict[int, dict] = {}
        hands: dict = {}
        base_poses: dict[int, list[float]] = {}
        period = 1.0 / self.rate
        next_tick = time.perf_counter()
        next_refresh = 0.0
        tick = 0
        while True:
            while vr.pollNextEvent(event):
                if event.eventType == openvr.VREvent_Quit:
                    # SteamVR waits for background apps to acknowledge before it shuts down.
                    vr.acknowledgeQuit_Exiting()
                    return
                if event.eventType in self.CONTROLLER_EVENTS:
                    devices.pop(event.trackedDeviceIndex, None)
                    next_refresh = 0.0

            vr.getDeviceToAbsoluteTrackingPose(openvr.TrackingUniverseStanding, 0, poses)
            t = now()
            if t >= next_refresh:
                for index, pose in enumerate(poses):
                    if pose.bDeviceIsConnected and index not in devices:
                        devices[index] = self._describe(vr, index)
                    elif not pose.bDeviceIsConnected:
                        devices.pop(index, None)
                hands = self._controllers(devices)
                self.monitor.set_steamvr(True, {
                    **{name: {"serial": d["serial"], "index": d["index"], "model": d["model"]} for name, d in hands.items()},
                    "base_stations": sum(1 for d in devices.values()
                                         if d["class"] == openvr.TrackedDeviceClass_TrackingReference),
                })
                next_refresh = t + 2.0

            row = np.zeros(de.PoseHistory.WIDTH)
            hmd = poses[openvr.k_unTrackedDeviceIndex_Hmd]
            row[de.PoseHistory.HMD] = pose_row(hmd)
            row[de.PoseHistory.HMD_OK] = pose_ok(hmd)
            for name, columns, ok_column in (("left", de.PoseHistory.LEFT, de.PoseHistory.LEFT_OK),
                                             ("right", de.PoseHistory.RIGHT, de.PoseHistory.RIGHT_OK)):
                if name in hands:
                    pose = poses[hands[name]["index"]]
                    row[columns] = pose_row(pose)
                    row[ok_column] = pose_ok(pose)
                else:
                    row[columns.start + 3] = 1.0
            self.monitor.history.append(t, row)

            if tick % 10 == 0:
                # Raw universe, like the Lighthouse watcher: base station poses stay exactly constant between re-solves.
                vr.getDeviceToAbsoluteTrackingPose(openvr.TrackingUniverseRawAndUncalibrated, 0, raw)
                moves = []
                for index, d in devices.items():
                    if d["class"] != openvr.TrackedDeviceClass_TrackingReference or not raw[index].bPoseIsValid:
                        continue
                    values = pose_row(raw[index])
                    last = base_poses.get(index)
                    base_poses[index] = values
                    if last is not None and max(abs(a - b) for a, b in zip(values, last)) > 1e-6:
                        dot = min(1.0, abs(sum(a * b for a, b in zip(values[3:], last[3:]))))
                        moves.append({"serial": d["serial"], "distance_cm": math.dist(values[:3], last[:3]) * 100,
                                      "angle_deg": math.degrees(2 * math.acos(dot))})
                if moves:
                    self.monitor.base_stations_moved(t, moves)
            tick += 1

            next_tick += period
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.perf_counter()


# ---------------------------------------------------------------- HTTP control

def serve(monitor: Monitor, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _reply(self, code: int, body: bytes, kind: str = "application/json"):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200):
            self._reply(code, de.dumps(obj).encode())

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                self._reply(200, b"drift monitor\nGET  /status\nPOST /baseline\nPOST /reset\n"
                                 b"POST /autocorrect?on=0|1\nGET  /drift.csv\n", "text/plain")
            elif path == "/status":
                self._json(monitor.status())
            elif path == "/drift.csv" and monitor.csv_path.exists():
                self._reply(200, monitor.csv_path.read_bytes(), "text/csv")
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            url = urlparse(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path == "/baseline":
                self._json(monitor.request_baseline())
            elif url.path == "/reset":
                self._json(monitor.reset())
            elif url.path == "/autocorrect" and query.get("on") in ("0", "1"):
                self._json(monitor.set_autocorrect(query["on"] == "1"))
            else:
                self._json({"error": "not found"}, 404)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log(f"control on http://0.0.0.0:{port}/status")
    return server


def run_estimator(monitor: Monitor):
    while True:
        try:
            monitor.step(now())
        except Exception:
            log("estimator failed:\n" + traceback.format_exc())
        time.sleep(0.5)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=9964, help="HTTP control port")
    parser.add_argument("--rate", type=float, default=100.0, help="SteamVR samples per second")
    parser.add_argument("--headset", help="headset IP or IP:port (default: Bonjour discovery)")
    parser.add_argument("--calibrator", default="127.0.0.1:9966", help="Space Calibrator control address")
    parser.add_argument("--threshold-cm", type=float, help="alert past this drift (default 1.5)")
    parser.add_argument("--threshold-deg", type=float, help="alert past this yaw drift (default 1.0)")
    parser.add_argument("--autocorrect", action="store_true", help="turn auto-correct on (it's remembered)")
    parser.add_argument("--no-speech", action="store_true", help="log alerts instead of speaking them")
    parser.add_argument("--data-dir", type=Path, default=HERE, help="where baseline.json and drift.csv live")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="override a Params value")
    args = parser.parse_args(argv)
    if sys.stdout is None:
        sys.stdout = sys.stderr = open(args.data_dir / "drift_monitor.log", "a", buffering=1)

    params = de.Params()
    if args.threshold_cm is not None:
        params.threshold_cm = args.threshold_cm
    if args.threshold_deg is not None:
        params.threshold_deg = args.threshold_deg
    for assignment in args.set:
        name, _, value = assignment.partition("=")
        params.set(name.strip(), value.strip())
    host, _, port = args.calibrator.partition(":")
    args.data_dir.mkdir(parents=True, exist_ok=True)
    monitor = Monitor(params, args.data_dir, SpaceCalibrator((host, int(port or 9966))),
                      say=(lambda text: log(f"alert: {text}")) if args.no_speech else speak,
                      autocorrect=True if args.autocorrect else None)
    log(f"started; baseline {'loaded' if monitor.baseline else 'missing (POST /baseline or calibrate)'}, "
        f"auto-correct {'on' if monitor.autocorrect else 'off'}")
    serve(monitor, args.port)
    HandStream(monitor, args.headset).start()
    threading.Thread(target=run_estimator, args=(monitor,), daemon=True).start()
    SteamVR(monitor, args.rate).run()


if __name__ == "__main__":
    main()
