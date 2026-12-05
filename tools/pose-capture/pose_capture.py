# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "matplotlib>=3.8"]
# ///
"""Guided pose capture and alignment analysis for mixed headset + Lighthouse tracker setups.

Talks to pose_recorder.py on the PC, speaks a short sequence of moves, downloads the recording and writes a report:

  uv run pose_capture.py status
  uv run pose_capture.py guided              spoken moves, then the report
  uv run pose_capture.py analyze SESSION_DIR

The report estimates how far the trackers' coordinate space is tilted relative to the headset's (from the heights of
planted feet while walking), how the hip tracker drifts against the head during knee bends, where the head pivots
during nods, and per-device jitter, dropouts and drift.

Environment:
  ALVR_POSE_RECORDER         recorder IP[:port] (port 9963 by default)
  ALVR_POSE_RECORDER_START   shell command that starts the recorder on the PC when it isn't answering
  ALVR_POSE_SESSIONS         where sessions are saved (default: ~/alvr-pose-sessions)
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np

RECORDER_PORT = 9963
RECORDER_START = os.environ.get("ALVR_POSE_RECORDER_START")
SESSIONS = Path(os.environ.get("ALVR_POSE_SESSIONS", Path.home() / "alvr-pose-sessions"))
RUNNING_OK = 200

STEPS = [
    ("still_start", "Stand still, relaxed, and look straight ahead.", 6),
    ("squats", "Do three slow squats. Keep your head level and keep looking straight ahead.", 16),
    ("knee_bends", "Keep your back straight and bend your knees to lower your head a little, then come back up. "
                   "Do that three times.", 13),
    ("nods", "Keeping your body still, slowly nod your head up and down three times.", 10),
    ("tilts", "Tilt your head toward each shoulder, three times.", 10),
    ("turns", "Turn your head left and right, three times.", 10),
    ("walk_forward", "Take two normal steps forward, pause, then take two steps back to where you started.", 12),
    ("walk_side", "Take two steps to your left, pause, then take two steps back.", 12),
    ("still_end", "Stand still again and look straight ahead.", 6),
]


# ---------------------------------------------------------------- recorder control

class Recorder:
    def __init__(self, address: str | None):
        address = address or os.environ.get("ALVR_POSE_RECORDER")
        if not address:
            sys.exit("Set ALVR_POSE_RECORDER or pass --recorder IP[:port].")
        if ":" not in address:
            address = f"{address}:{RECORDER_PORT}"
        self.base = f"http://{address}"

    def _call(self, path: str, method: str = "GET", timeout: float = 5.0) -> bytes:
        request = urllib.request.Request(self.base + path, method=method)
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()

    def status(self, timeout: float = 5.0) -> dict:
        return json.loads(self._call("/status", timeout=timeout))

    def connect(self) -> dict:
        """The recorder's status, after starting it with $ALVR_POSE_RECORDER_START if it isn't answering."""
        for attempt in range(31):
            try:
                return self.status(timeout=3)
            except (urllib.error.URLError, OSError, ValueError):
                if not RECORDER_START:
                    break
                if attempt == 0:
                    print("Starting the pose recorder on the PC...", flush=True)
                    result = subprocess.run(RECORDER_START, shell=True, capture_output=True, text=True, timeout=180)
                    if result.returncode:
                        print((result.stderr or result.stdout).strip()[-600:], file=sys.stderr)
                        break
                else:
                    time.sleep(1)
        sys.exit(f"Can't reach the pose recorder at {self.base}. This Mac has to be on the PC's network, with "
                 "pose_recorder.py running on the PC.")

    def start(self, name: str) -> str:
        return json.loads(self._call(f"/start?name={urllib.request.quote(name)}", "POST"))["recording"]

    def mark(self, label: str) -> None:
        self._call(f"/mark?label={urllib.request.quote(label)}", "POST")

    def stop(self) -> None:
        self._call("/stop", "POST")

    def download(self, name: str, folder: Path) -> None:
        for suffix in (".csv", ".marks.csv", ".devices.json"):
            (folder / f"recording{suffix}").write_bytes(self._call(f"/recordings/{name}{suffix}", timeout=60))


def say(text: str, enabled: bool) -> None:
    print(f">>> {text}", flush=True)
    if enabled:
        subprocess.run(["say", "-r", "185", text], check=False)


def describe_devices(status: dict) -> str:
    lines = []
    for d in status.get("devices", []):
        state = "" if d.get("tracking", True) else "  (not tracking)"
        lines.append(f"  [{d['index']}] {d['class']:<17} {d['tracking_system']:<14} {d['model']} {d['serial']}{state}")
    return "\n".join(lines) or "  (none)"


def cmd_guided(args) -> None:
    recorder = Recorder(args.recorder)
    status = recorder.connect()
    if not status["steamvr_connected"]:
        sys.exit("The recorder isn't connected to SteamVR. Start SteamVR and connect the headset first.")
    classes = [d["class"] for d in status["devices"]]
    print("Devices:\n" + describe_devices(status))
    if not any(d["class"] == "HMD" and d.get("tracking", True) for d in status["devices"]):
        sys.exit("The headset isn't tracking yet. Connect it through ALVR and put it on first.")
    if "GenericTracker" not in classes:
        print("No trackers are visible; the alignment checks need them, so only headset checks will run.", file=sys.stderr)

    folder = SESSIONS / f"{datetime.now():%Y%m%d-%H%M%S}-pose"
    folder.mkdir(parents=True)
    name = recorder.start(folder.name)
    say("Starting the pose test. Do each move until you hear the next one.", not args.no_say)
    try:
        for step_id, prompt, seconds in STEPS:
            say(prompt, not args.no_say)
            recorder.mark(f"{step_id}:start")
            time.sleep(seconds)
            recorder.mark(f"{step_id}:end")
        say("Done. You can relax.", not args.no_say)
    finally:
        recorder.stop()
    recorder.download(name, folder)
    report = write_report(folder)
    print(f"Session: {folder}\nReport:  {report}")
    if not args.no_open:
        subprocess.run(["open", str(report)], check=False)


# ---------------------------------------------------------------- analysis

def rotation_matrices(q: np.ndarray) -> np.ndarray:
    """(N, 4) quaternions as (w, x, y, z) -> (N, 3, 3) rotation matrices."""
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], axis=-1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], axis=-1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=-1),
    ], axis=1)


def angle_between(q: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Rotation angle in degrees between each row of q and the reference quaternion."""
    dots = np.abs((q / np.linalg.norm(q, axis=1, keepdims=True)) @ (reference / np.linalg.norm(reference)))
    return np.degrees(2 * np.arccos(np.clip(dots, -1, 1)))


class Session:
    def __init__(self, folder: Path):
        self.folder = folder
        self.devices = {d["index"]: d for d in json.loads((folder / "recording.devices.json").read_text())}
        raw = np.loadtxt(folder / "recording.csv", delimiter=",", skiprows=1, ndmin=2)
        self.series: dict[int, np.ndarray] = {}
        for index in np.unique(raw[:, 1]).astype(int):
            rows = raw[raw[:, 1] == index]
            self.series[index] = rows[np.argsort(rows[:, 0])]
        self.windows: dict[str, tuple[float, float]] = {}
        starts = {}
        marks = (folder / "recording.marks.csv").read_text().strip().splitlines()[1:]
        for line in marks:
            t, label = line.split(",", 1)
            step, _, phase = label.partition(":")
            if phase == "start":
                starts[step] = float(t)
            elif phase == "end" and step in starts:
                self.windows[step] = (starts[step], float(t))
        self.t0 = raw[:, 0].min() if len(raw) else 0.0

    def of_class(self, name: str) -> list[int]:
        return [i for i, d in self.devices.items() if d["class"] == name and i in self.series]

    def window(self, index: int, step: str, trim: float = 0.0, valid_only: bool = True) -> np.ndarray:
        rows = self.series[index]
        if step not in self.windows:
            return rows[:0]
        start, end = self.windows[step]
        rows = rows[(rows[:, 0] >= start + trim) & (rows[:, 0] <= end)]
        return rows[rows[:, 2] == 1] if valid_only else rows


def stance_points(rows: np.ndarray, speed_limit: float = 0.08, min_duration: float = 0.25) -> list[np.ndarray]:
    """Median position of each interval where the device stays nearly still (a planted foot)."""
    if len(rows) < 10:
        return []
    t, p = rows[:, 0], rows[:, 4:7]
    # Millimeter jitter between 100 Hz samples reads as ~0.1 m/s, so smooth over ~0.15 s before differentiating.
    width = max(3, int(round(0.15 / max(float(np.median(np.diff(t))), 1e-3))))
    kernel = np.ones(width) / width
    padded = np.pad(p, ((width // 2, width - 1 - width // 2), (0, 0)), mode="edge")
    smooth = np.column_stack([np.convolve(padded[:, k], kernel, mode="valid") for k in range(3)])
    speed = np.linalg.norm(np.gradient(smooth, t, axis=0), axis=1)
    still = speed < speed_limit
    points, start = [], None
    for i, s in enumerate(np.append(still, False)):
        if s and start is None:
            start = i
        elif not s and start is not None:
            if t[i - 1] - t[start] >= min_duration:
                points.append(np.median(p[start:i], axis=0))
            start = None
    return points


def classify_trackers(session: Session) -> dict[str, list[int]]:
    roles: dict[str, list[int]] = {"feet": [], "waist": [], "other": []}
    heights = {}
    for index in session.of_class("GenericTracker"):
        rows = session.window(index, "still_start")
        if len(rows) == 0:
            rows = session.series[index][session.series[index][:, 2] == 1]
        if len(rows):
            heights[index] = float(np.median(rows[:, 5]))
    feet = sorted((i for i, h in heights.items() if h < 0.35), key=lambda i: heights[i])[:2]
    roles["feet"] = feet
    waist_candidates = [(abs(h - 0.95), i) for i, h in heights.items() if 0.65 <= h <= 1.25 and i not in feet]
    if waist_candidates:
        roles["waist"] = [min(waist_candidates)[1]]
    roles["other"] = [i for i in heights if i not in feet and i not in roles["waist"]]
    roles["heights"] = heights
    return roles


def head_frame_axes(session: Session, hmd: int, step: str) -> tuple[np.ndarray, np.ndarray] | None:
    rows = session.window(hmd, step)
    if len(rows) == 0:
        return None
    r = rotation_matrices(rows[:1, 7:11])[0]
    forward = -r[:, 2]
    forward[1] = 0
    if np.linalg.norm(forward) < 1e-6:
        return None
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 1.0, 0.0])
    return forward, right / np.linalg.norm(right)


def walking_tilt(session: Session, hmd: int, roles: dict, step: str) -> dict | None:
    """Slope of planted-foot height along the walking direction; a level, aligned setup gives ~0."""
    axes = head_frame_axes(session, hmd, step)
    feet = roles["feet"]
    if axes is None or not feet:
        return None
    forward, right = axes
    points, owners = [], []
    for k, index in enumerate(feet):
        for p in stance_points(session.window(index, step)):
            points.append(p)
            owners.append(k)
    if len(points) < 3:
        return {"step": step, "error": f"only {len(points)} planted-foot positions detected"}
    points = np.array(points)
    horizontal = points[:, [0, 2]] - points[:, [0, 2]].mean(axis=0)
    _, _, vt = np.linalg.svd(horizontal, full_matrices=False)
    axis = np.array([vt[0, 0], 0.0, vt[0, 1]])
    reference = forward if abs(axis @ forward) >= abs(axis @ right) else right
    if axis @ reference < 0:
        axis = -axis
    direction = "forward" if reference is forward else "right"
    s = points @ axis
    span = float(s.max() - s.min())
    if span < 0.3:
        return {"step": step, "error": f"feet only moved {span:.2f} m along the walking direction"}
    design = np.column_stack([s] + [(np.array(owners) == k).astype(float) for k in range(len(feet))])
    coef, residuals, *_ = np.linalg.lstsq(design, points[:, 1], rcond=None)
    slope = float(coef[0])
    fitted = design @ coef
    rms = float(np.sqrt(np.mean((points[:, 1] - fitted) ** 2)))

    def device_angle(index: int | None) -> float | None:
        """Tilt seen by a device that moves with the body, from its height along the same walking axis."""
        if index is None:
            return None
        rows = session.window(index, step)
        if len(rows) < 20:
            return None
        proj = rows[:, 4:7] @ axis
        if proj.max() - proj.min() < 0.3:
            return None
        return math.degrees(math.atan(np.polyfit(proj, rows[:, 5], 1)[0]))

    return {
        "step": step, "direction": direction, "slope": slope, "angle_deg": math.degrees(math.atan(slope)),
        "points": len(points), "span_m": span, "fit_rms_cm": rms * 100,
        "waist_angle_deg": device_angle(roles["waist"][0] if roles["waist"] else None),
        "headset_angle_deg": device_angle(hmd),
        "plot": {"s": s.tolist(), "y": points[:, 1].tolist(), "owners": owners, "coef": coef.tolist()},
    }


def vertical_move(session: Session, hmd: int, roles: dict, step: str) -> dict | None:
    rows = session.window(hmd, step)
    if len(rows) < 50:
        return None
    result = {
        "step": step,
        "headset_travel_cm": float(np.ptp(rows[:, 5]) * 100),
        "headset_rotation_deg": float(np.percentile(angle_between(rows[:, 7:11], rows[0, 7:11]), 95)),
    }
    if roles["waist"]:
        waist = session.window(roles["waist"][0], step)
        if len(waist) > 50:
            result["waist_travel_cm"] = float(np.ptp(waist[:, 5]) * 100)
        if len(waist) > 50 and result["waist_travel_cm"] >= 5:
            hmd_y = np.interp(waist[:, 0], rows[:, 0], rows[:, 5])
            hmd_x = np.interp(waist[:, 0], rows[:, 0], rows[:, 4])
            hmd_z = np.interp(waist[:, 0], rows[:, 0], rows[:, 6])
            offset = np.column_stack([waist[:, 4] - hmd_x, waist[:, 6] - hmd_z])
            slope_x, slope_z = (np.polyfit(waist[:, 5], offset[:, k], 1)[0] for k in (0, 1))
            drift = math.hypot(slope_x, slope_z)
            result.update({
                "hip_drift_cm_per_10cm": drift * 10,
                "hip_drift_angle_deg": math.degrees(math.atan(drift)),
                "headset_vs_waist_travel": float(np.ptp(hmd_y) / max(np.ptp(waist[:, 5]), 1e-6)),
            })
    return result


def head_pivot(session: Session, hmd: int, steps: list[str]) -> dict | None:
    """Least-squares fit of p(t) = c + R(t) r: r is the head-frame offset from the neck pivot to the headset.

    Rotation about a single axis can't determine r along that axis, so the fit uses nods, tilts and turns together
    and is skipped if the combined motion still leaves r poorly determined.
    """
    blocks = [b for b in (session.window(hmd, s) for s in steps) if len(b) > 50]
    if len(blocks) < 2:
        return None
    rows = np.vstack(blocks)
    rotation = rotation_matrices(rows[:, 7:11])
    a = np.concatenate([np.tile(np.eye(3), (len(rows), 1)), rotation.reshape(-1, 3)], axis=1)
    singular = np.linalg.svd(a, compute_uv=False)
    if singular[-1] / singular[0] < 1e-3:
        return None
    solution, *_ = np.linalg.lstsq(a, rows[:, 4:7].reshape(-1), rcond=None)
    r = solution[3:]
    residual = np.sqrt(np.mean((a @ solution - rows[:, 4:7].reshape(-1)) ** 2))
    return {"combined": {"distance_cm": float(np.linalg.norm(r) * 100), "up_cm": float(r[1] * 100),
                         "forward_cm": float(-r[2] * 100), "right_cm": float(r[0] * 100),
                         "fit_rms_mm": float(residual * 1000)}}


def yaw_alignment(session: Session, hmd: int, roles: dict) -> dict | None:
    """Rotation about the vertical axis between tracker and headset space, from the walks.

    The hip tracker and headset move along the same path when you walk, so the best-fit rotation from the hip's path
    onto the headset's is the twist between the two spaces. Planted-foot heights can't see a twist. Positive means
    the trackers are turned counterclockwise seen from above.
    """
    if not roles["waist"]:
        return None
    hip = session.series[roles["waist"][0]]
    hip = hip[hip[:, 2] == 1]
    results, paths = {}, []
    for step in ("walk_forward", "walk_side"):
        head = session.window(hmd, step)
        if len(head) < 50 or len(hip) < 50:
            continue
        width = max(3, int(round(0.25 / max(float(np.median(np.diff(head[:, 0]))), 1e-3))))
        kernel = np.ones(width) / width

        def smooth(points: np.ndarray) -> np.ndarray:
            padded = np.pad(points, ((width // 2, width - 1 - width // 2), (0, 0)), mode="edge")
            return np.column_stack([np.convolve(padded[:, k], kernel, mode="valid") for k in range(2)])

        head_path = smooth(head[:, [4, 6]])
        hip_path = smooth(np.column_stack([np.interp(head[:, 0], hip[:, 0], hip[:, k]) for k in (4, 6)]))
        settle = min(50, len(head_path) // 4)
        head_path -= head_path[:settle].mean(axis=0)
        hip_path -= hip_path[:settle].mean(axis=0)
        paths.append((hip_path, head_path))
        results[step] = _path_rotation(hip_path, head_path)
    if len(paths) > 1:
        results["combined"] = _path_rotation(np.vstack([p[0] for p in paths]), np.vstack([p[1] for p in paths]))
    return results or None


def _path_rotation(hip: np.ndarray, head: np.ndarray) -> dict:
    """Least-squares rotation (x, z plane) taking the hip path onto the head path, as the trackers' yaw."""
    h = hip.T @ head
    angle = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
    c, s = math.cos(angle), math.sin(angle)
    residual = head - hip @ np.array([[c, s], [-s, c]])
    return {"yaw_deg": math.degrees(angle), "fit_rms_cm": float(np.sqrt((residual ** 2).sum(axis=1).mean()) * 100),
            "path_m": float(np.linalg.norm(head, axis=1).max())}


def stillness(session: Session) -> list[dict]:
    out = []
    for index, device in sorted(session.devices.items()):
        if index not in session.series or device["class"] == "TrackingReference":
            continue
        rows = session.series[index]
        windows = [session.window(index, s, trim=0.5) for s in ("still_start", "still_end")]
        still = np.vstack([w for w in windows if len(w)]) if any(len(w) for w in windows) else rows[:0]
        jitter = None
        if len(still) > 20:
            parts = [w[:, 4:7] - np.median(w[:, 4:7], axis=0) for w in windows if len(w) > 10]
            jitter = float(np.sqrt(np.mean(np.vstack(parts) ** 2)) * 1000 * math.sqrt(3))
        invalid = rows[:, 2] == 0
        degraded = rows[:, 3] != RUNNING_OK
        gaps = np.diff(rows[:, 0])
        out.append({
            "index": index, "class": device["class"], "system": device["tracking_system"],
            "model": device["model"], "serial": device["serial"],
            "jitter_mm": jitter, "invalid_pct": float(invalid.mean() * 100) if len(rows) else None,
            "degraded_pct": float(degraded.mean() * 100) if len(rows) else None,
            "longest_gap_s": float(gaps.max()) if len(gaps) else None,
            "median_height_m": float(np.median(rows[~invalid, 5])) if (~invalid).any() else None,
        })
    return out


def drift(session: Session, hmd: int, roles: dict) -> list[dict]:
    out = []
    for index in roles["feet"] + roles["waist"] + roles["other"]:
        values = []
        for step in ("still_start", "still_end"):
            dev, head = session.window(index, step, trim=0.5), session.window(hmd, step, trim=0.5)
            if len(dev) < 10 or len(head) < 10:
                break
            values.append(np.median(dev[:, 4:7], axis=0) - np.median(head[:, 4:7], axis=0))
        if len(values) == 2:
            change = values[1] - values[0]
            out.append({"index": index, "horizontal_cm": float(math.hypot(change[0], change[2]) * 100),
                        "vertical_cm": float(change[1] * 100)})
    return out


def analyze(folder: Path) -> dict:
    session = Session(folder)
    hmds = session.of_class("HMD")
    if not hmds:
        raise SystemExit("No headset in this recording.")
    hmd = hmds[0]
    roles = classify_trackers(session)
    return {
        "session": folder.name,
        "duration_s": float(max(r[-1, 0] for r in session.series.values()) - session.t0),
        "headset": session.devices[hmd],
        "roles": {k: v for k, v in roles.items() if k != "heights"},
        "tracker_heights": {str(k): v for k, v in roles["heights"].items()},
        "walking": [w for w in (walking_tilt(session, hmd, roles, s) for s in ("walk_forward", "walk_side")) if w],
        "vertical": [v for v in (vertical_move(session, hmd, roles, s) for s in ("knee_bends", "squats")) if v],
        "pivot": head_pivot(session, hmd, ["nods", "tilts", "turns"]),
        "yaw": yaw_alignment(session, hmd, roles),
        "stillness": stillness(session),
        "drift": drift(session, hmd, roles),
        "windows": {k: [a - session.t0, b - session.t0] for k, (a, b) in session.windows.items()},
    }


def verdicts(result: dict) -> list[str]:
    lines = []
    tilts = [w for w in result["walking"] if "angle_deg" in w]
    for w in tilts:
        label = "forward/back" if w["direction"] == "forward" else "side to side"
        size = abs(w["angle_deg"])
        if size >= 2.0:
            lines.append(f"<b>Trackers are tilted {size:.1f}° {label}</b> relative to the headset: planted feet read "
                         f"{abs(w['slope']) * 100:.1f} cm {'higher' if w['slope'] > 0 else 'lower'} per meter "
                         f"{'forward' if w['direction'] == 'forward' else 'to the right'}. That makes the avatar lean or "
                         f"rock as you move up and down. Recalibrate Space Calibrator.")
        elif size >= 1.0:
            lines.append(f"Trackers are slightly tilted {label} ({size:.1f}°); usually not noticeable.")
        else:
            lines.append(f"Tracker alignment {label} looks level ({w['angle_deg']:+.1f}°).")
    for w in result["walking"]:
        if "error" in w:
            lines.append(f"Couldn't measure tilt during {w['step']}: {w['error']}.")
    if not tilts and not any("error" in w for w in result["walking"]):
        lines.append("No foot trackers were found, so tracker tilt couldn't be measured.")
    yaw = result.get("yaw") or {}
    twist = yaw.get("combined") or next(iter(yaw.values()), None)
    if twist:
        size = abs(twist["yaw_deg"])
        direction = "counterclockwise" if twist["yaw_deg"] > 0 else "clockwise"
        if size >= 3.0:
            lines.append(f"<b>Trackers are turned {size:.1f}° {direction}</b> (seen from above) relative to the headset. "
                         f"That twists the avatar's hips against its head, which can turn nods into partial head "
                         f"rolls. Recalibrate Space Calibrator.")
        elif size >= 1.5:
            lines.append(f"Trackers are turned slightly ({size:.1f}° {direction} seen from above) relative to the "
                         f"headset.")
        else:
            lines.append(f"Tracker and headset directions line up ({twist['yaw_deg']:+.1f}°).")
    for v in result["vertical"]:
        if v["step"] == "knee_bends":
            if v["headset_travel_cm"] < 5:
                lines.append("The headset barely moved up and down during the knee bends, so they couldn't be measured.")
            elif v.get("waist_travel_cm") is not None and v["waist_travel_cm"] < 5:
                lines.append("The hip tracker barely moved during the knee bends, so hip drift couldn't be measured.")
            if v["headset_rotation_deg"] > 10:
                lines.append(f"During the knee bends the headset rotated up to {v['headset_rotation_deg']:.0f}°. If you "
                             f"kept your head level, the headset pose itself is rotating with height.")
            if v.get("hip_drift_angle_deg") is not None and v["hip_drift_angle_deg"] > 8:
                lines.append(f"During the knee bends the hip tracker moved {v['hip_drift_cm_per_10cm']:.1f} cm "
                             f"sideways or forward for every 10 cm down, relative to your head.")
    pivot = (result.get("pivot") or {}).get("combined")
    if pivot:
        if 6 <= pivot["distance_cm"] <= 20:
            lines.append(f"Head rotation pivots {pivot['distance_cm']:.0f} cm from the headset, which is normal.")
        else:
            lines.append(f"<b>Head rotation pivots {pivot['distance_cm']:.0f} cm from the headset</b> (normal is about "
                         f"8–16 cm), which suggests the headset pose's origin is off.")
    else:
        lines.append("The head pivot couldn't be measured; it needs the nods, tilts and turns.")
    noisy = [s for s in result["stillness"] if s["jitter_mm"] is not None and s["jitter_mm"] > 3]
    for s in noisy:
        lines.append(f"{s['class']} {s['serial']} jitters {s['jitter_mm']:.1f} mm while still.")
    for s in result["stillness"]:
        if (s["invalid_pct"] or 0) > 1:
            lines.append(f"{s['class']} {s['serial']} lost tracking {s['invalid_pct']:.1f}% of the time.")
    return lines


def write_report(folder: Path) -> Path:
    result = analyze(folder)
    (folder / "analysis.json").write_text(json.dumps(result, indent=1, default=float))
    charts = draw_charts(folder, result)
    rows = []
    for w in result["walking"]:
        if "angle_deg" in w:
            rows.append(f"<tr><td>{w['step']}</td><td>{w['direction']}</td><td>{w['angle_deg']:+.2f}°</td>"
                        f"<td>{w['slope'] * 100:+.1f} cm/m</td><td>{w['points']}</td><td>{w['span_m']:.2f} m</td>"
                        f"<td>{w['fit_rms_cm']:.1f} cm</td>"
                        f"<td>{'' if w['waist_angle_deg'] is None else format(w['waist_angle_deg'], '+.1f') + '°'}</td>"
                        f"<td>{'' if w['headset_angle_deg'] is None else format(w['headset_angle_deg'], '+.1f') + '°'}</td></tr>")
        else:
            rows.append(f"<tr><td>{w['step']}</td><td colspan=8>{html.escape(w['error'])}</td></tr>")
    vertical_rows = "".join(
        f"<tr><td>{v['step']}</td><td>{v['headset_travel_cm']:.0f} cm</td><td>{v['headset_rotation_deg']:.1f}°</td>"
        f"<td>{v.get('waist_travel_cm', float('nan')):.0f} cm</td><td>{v.get('hip_drift_cm_per_10cm', float('nan')):.1f} cm</td>"
        f"<td>{v.get('hip_drift_angle_deg', float('nan')):.1f}°</td></tr>" for v in result["vertical"])
    yaw_rows = "".join(
        f"<tr><td>{step}</td><td>{y['yaw_deg']:+.1f}°</td><td>{y['path_m']:.2f} m</td><td>{y['fit_rms_cm']:.1f} cm</td></tr>"
        for step, y in (result.get("yaw") or {}).items())
    pivot_rows = "".join(
        f"<tr><td>{k}</td><td>{p['distance_cm']:.1f} cm</td><td>{p['up_cm']:+.1f}</td><td>{p['forward_cm']:+.1f}</td>"
        f"<td>{p['right_cm']:+.1f}</td><td>{p['fit_rms_mm']:.1f} mm</td></tr>" for k, p in (result.get("pivot") or {}).items())
    still_rows = "".join(
        f"<tr><td>{s['index']}</td><td>{s['class']}</td><td>{html.escape(s['system'])}</td><td>{html.escape(s['model'])}</td>"
        f"<td>{html.escape(s['serial'])}</td><td>{'' if s['jitter_mm'] is None else format(s['jitter_mm'], '.1f')}</td>"
        f"<td>{s['invalid_pct']:.1f}%</td><td>{s['degraded_pct']:.1f}%</td><td>{s['longest_gap_s']:.2f} s</td>"
        f"<td>{'' if s['median_height_m'] is None else format(s['median_height_m'], '.2f')}</td></tr>"
        for s in result["stillness"])
    drift_rows = "".join(f"<tr><td>{d['index']}</td><td>{d['horizontal_cm']:.1f} cm</td><td>{d['vertical_cm']:+.1f} cm</td></tr>"
                         for d in result["drift"])
    roles = result["roles"]
    page = f"""<!doctype html><meta charset=utf-8><title>Pose capture {html.escape(result['session'])}</title>
<style>
body {{ font: 14px -apple-system, sans-serif; margin: 20px; background: #111; color: #ddd; max-width: 1200px; }}
table {{ border-collapse: collapse; margin-bottom: 22px; }}
td, th {{ border: 1px solid #333; padding: 3px 8px; text-align: right; }}
th {{ background: #222; }}
li {{ margin-bottom: 6px; }}
img {{ max-width: 100%; background: #fff; margin-bottom: 16px; }}
</style>
<h1>Pose capture {html.escape(result['session'])}</h1>
<p>Headset: {html.escape(result['headset']['tracking_system'])} {html.escape(result['headset']['model'])}.
Feet trackers: {roles['feet'] or 'none found'}, hip tracker: {roles['waist'] or 'none found'}, other trackers: {roles['other'] or 'none'}.
Recording length {result['duration_s']:.0f} s.</p>
<h2>Findings</h2><ul>{''.join(f'<li>{v}</li>' for v in verdicts(result))}</ul>
<h2>Tracker tilt from planted feet</h2>
<table><tr><th>step</th><th>axis</th><th>tilt</th><th>height change</th><th>steps</th><th>distance</th><th>fit error</th><th>hip tracker</th><th>headset</th></tr>{''.join(rows)}</table>
<p>The headset's space is aligned to gravity, so it reads near 0° even when the trackers are tilted. The hip tracker
should agree with the feet if the tilt is real.</p>
<h2>Knee bends and squats</h2>
<table><tr><th>step</th><th>headset travel</th><th>headset rotation</th><th>hip travel</th><th>hip drift per 10 cm down</th><th>drift angle</th></tr>{vertical_rows}</table>
<p>Hip drift is how far the hip tracker moves horizontally, relative to the head, as you go down. Squats push the hips
back, so they drift a lot even with perfect calibration; straight-backed knee bends are the cleaner measure, and their
drift angle should match the tracker tilt.</p>
<h2>Tracker twist relative to the headset</h2>
<table><tr><th>walk</th><th>twist (+ = counterclockwise from above)</th><th>distance</th><th>fit error</th></tr>{yaw_rows}</table>
<p>The hip tracker and the headset follow the same path when you walk; any rotation between their paths is a twist
between tracker space and headset space. Head sway adds a few centimeters of fit error, so the walks can disagree by a
couple of degrees.</p>
<h2>Head rotation pivot</h2>
<table><tr><th>moves</th><th>distance</th><th>up</th><th>forward</th><th>right</th><th>fit error</th></tr>{pivot_rows}</table>
<h2>Devices</h2>
<table><tr><th>#</th><th>class</th><th>system</th><th>model</th><th>serial</th><th>jitter (mm)</th><th>invalid</th><th>degraded</th><th>longest gap</th><th>height (m)</th></tr>{still_rows}</table>
<h2>Drift between the first and last stand-still (relative to the headset)</h2>
<table><tr><th>tracker</th><th>horizontal</th><th>vertical</th></tr>{drift_rows}</table>
{''.join(f'<img src="{c}">' for c in charts)}
"""
    report = folder / "report.html"
    report.write_text(page)
    return report


def draw_charts(folder: Path, result: dict) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    session = Session(folder)
    charts = []
    fig, ax = plt.subplots(figsize=(12, 4))
    for index, rows in session.series.items():
        device = session.devices.get(index, {})
        if device.get("class") in ("HMD", "GenericTracker"):
            valid = rows[rows[:, 2] == 1]
            ax.plot(valid[:, 0] - session.t0, valid[:, 5], lw=1, label=f"{device['class']} {index}")
    bottom = ax.get_ylim()[0]
    for step, (a, b) in result["windows"].items():
        ax.axvspan(a, b, alpha=0.08, color="gray")
        ax.text((a + b) / 2, bottom, step, ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_xlabel("seconds")
    ax.set_ylabel("height (m)")
    ax.legend(fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(folder / "heights.png", dpi=110)
    plt.close(fig)
    charts.append("heights.png")

    walks = [w for w in result["walking"] if "plot" in w]
    if walks:
        fig, axes = plt.subplots(1, len(walks), figsize=(6 * len(walks), 4), squeeze=False)
        for ax, w in zip(axes[0], walks):
            s, y, owners, coef = np.array(w["plot"]["s"]), np.array(w["plot"]["y"]), np.array(w["plot"]["owners"]), w["plot"]["coef"]
            for k in sorted(set(owners)):
                mask = owners == k
                ax.scatter(s[mask], y[mask] * 100, label=f"foot {k + 1}")
                xs = np.linspace(s.min(), s.max(), 2)
                ax.plot(xs, (coef[0] * xs + coef[1 + k]) * 100)
            ax.set_title(f"{w['step']}: {w['angle_deg']:+.2f}° along {w['direction']}")
            ax.set_xlabel(f"meters {w['direction']}")
            ax.set_ylabel("planted foot height (cm)")
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(folder / "walking.png", dpi=110)
        plt.close(fig)
        charts.append("walking.png")
    return charts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recorder", help="recorder IP[:port] (default: $ALVR_POSE_RECORDER)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    guided = sub.add_parser("guided")
    guided.add_argument("--no-say", action="store_true")
    guided.add_argument("--no-open", action="store_true")
    report = sub.add_parser("analyze")
    report.add_argument("session")
    report.add_argument("--no-open", action="store_true")
    args = parser.parse_args()

    if args.command == "status":
        status = Recorder(args.recorder).connect()
        print(f"SteamVR connected: {status['steamvr_connected']}, recording: {status['recording']}, "
              f"{status['samples_since_start']} samples so far\nDevices:\n{describe_devices(status)}")
    elif args.command == "guided":
        cmd_guided(args)
    elif args.command == "analyze":
        report = write_report(Path(args.session).resolve())
        print(report)
        if not args.no_open:
            subprocess.run(["open", str(report)], check=False)


if __name__ == "__main__":
    main()
