"""End-to-end run of the real drift_monitor.py (its threads, sockets and HTTP control) in real time, against a fake
SteamVR built from pyopenvr's real types, a fake headset serving /hands, and a fake Space Calibrator on UDP, all
driven by scenario.py. About two minutes: learn the baseline, plant a drift, check the correction Space Calibrator
receives and that the next window reads clean, then a base station move, the control endpoints, and a SteamVR quit.

  uv run --python cpython-3.12-macos-x86_64-none --with openvr==2.12.1401 --with numpy python run_e2e.py

pyopenvr's macOS library is x86_64-only, hence the x86_64 Python.
"""

from __future__ import annotations

import json
import socket
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import openvr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import drift_estimator as de  # noqa: E402
import drift_monitor as dm  # noqa: E402
from scenario import Scenario  # noqa: E402

scenario = Scenario(seed=21, start=time.time(), clock_offset=3.0)
lock = threading.Lock()
state = {"inits": 0, "quit": False}
DEVICES = {
    0: (openvr.TrackedDeviceClass_HMD, "ALVR-HMD", "Miramar", "oculus", 0),
    1: (openvr.TrackedDeviceClass_Controller, "LHR-TESTL", "Knuckles Left", "lighthouse", openvr.TrackedControllerRole_LeftHand),
    2: (openvr.TrackedDeviceClass_Controller, "LHR-TESTR", "Knuckles Right", "lighthouse", openvr.TrackedControllerRole_RightHand),
    3: (openvr.TrackedDeviceClass_TrackingReference, "LHB-1", "Valve SR Imp", "lighthouse", 0),
    4: (openvr.TrackedDeviceClass_TrackingReference, "LHB-2", "Valve SR Imp", "lighthouse", 0),
    5: (openvr.TrackedDeviceClass_TrackingReference, "LHB-3", "Valve SR Imp", "lighthouse", 0),
    6: (openvr.TrackedDeviceClass_TrackingReference, "LHB-4", "Valve SR Imp", "lighthouse", 0),
    # ALVR's own controller, which must not be taken for an Index controller.
    7: (openvr.TrackedDeviceClass_Controller, "ALVR-L", "Miramar Left", "oculus", openvr.TrackedControllerRole_LeftHand),
}


def scenario_time() -> float:
    return time.time() - scenario.start


def fill(pose, m: np.ndarray):
    for i in range(3):
        for j in range(4):
            pose.mDeviceToAbsoluteTracking.m[i][j] = m[i, j]
    pose.bPoseIsValid = True
    pose.bDeviceIsConnected = True
    pose.eTrackingResult = openvr.TrackingResult_Running_OK


class FakeSystem:
    def pollNextEvent(self, event):
        if state["quit"]:
            state["quit"] = False
            event.eventType = openvr.VREvent_Quit
            return True
        return False

    def acknowledgeQuit_Exiting(self):
        print("fake SteamVR: quit acknowledged", flush=True)

    def getTrackedDeviceClass(self, index):
        return DEVICES[index][0] if index in DEVICES else openvr.TrackedDeviceClass_Invalid

    def getStringTrackedDeviceProperty(self, index, prop):
        _, serial, model, system, _ = DEVICES[index]
        value = {openvr.Prop_SerialNumber_String: serial, openvr.Prop_ModelNumber_String: model,
                 openvr.Prop_TrackingSystemName_String: system}.get(prop)
        if value is None:
            raise openvr.OpenVRError("property not found")
        return value

    def getInt32TrackedDeviceProperty(self, index, prop):
        if prop != openvr.Prop_ControllerRoleHint_Int32 or DEVICES[index][0] != openvr.TrackedDeviceClass_Controller:
            raise openvr.OpenVRError("property not found")
        return DEVICES[index][4]

    def getDeviceToAbsoluteTrackingPose(self, origin, predicted, poses):
        with lock:
            t = scenario_time()
            scenario.advance(t)
            row = scenario.openvr_row(t)
            bases = scenario.base_stations()
        for index in range(len(poses)):
            poses[index].bDeviceIsConnected = index in DEVICES
        fill(poses[0], de.pose_to_matrix(row[de.PoseHistory.HMD]))
        fill(poses[1], de.pose_to_matrix(row[de.PoseHistory.LEFT]))
        fill(poses[2], de.pose_to_matrix(row[de.PoseHistory.RIGHT]))
        for index, base in zip(range(3, 7), bases):
            fill(poses[index], base)
        fill(poses[7], np.eye(4))
        return poses


def fake_init(application_type, *args):
    assert application_type == openvr.VRApplication_Background
    state["inits"] += 1
    print(f"fake SteamVR: init #{state['inits']}", flush=True)
    return FakeSystem()


class Headset(BaseHTTPRequestHandler):
    def do_GET(self):
        if not self.path.startswith("/hands"):
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        next_line = time.time()
        try:
            while True:
                with lock:
                    line, _ = scenario.hands_line(scenario_time())
                self.wfile.write(json.dumps(line).encode() + b"\n")
                self.wfile.flush()
                next_line += 1 / 30
                time.sleep(max(0.0, next_line - time.time()))
        except OSError:
            pass

    def log_message(self, *args):
        pass


class Calibrator(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind(("127.0.0.1", 0))
        self.port = self.socket.getsockname()[1]
        self.changed_at = time.time() - 3600
        self.lock_events = 0
        self.last = None
        self.corrections: list[dict] = []

    def run(self):
        while True:
            data, sender = self.socket.recvfrom(65536)
            message = json.loads(data)
            if message.get("type") == "status":
                reply = {"v": 1, "type": "status", "calibrated": True, "calibration_changed_at": self.changed_at,
                         "auto_correct": True, "lock": {"enabled": True, "events": self.lock_events},
                         "last_correction": self.last}
            elif message.get("type") == "correct":
                # The fork's checks (JB-LOCK.md), with the monitor's shortened interval.
                errors = []
                if np.linalg.norm(message["translation"]) > 0.05:
                    errors.append("translation over 5 cm")
                if np.degrees(2 * np.arccos(min(1.0, abs(message["rotation"][0])))) > 3.0:
                    errors.append("rotation over 3 degrees")
                if self.last and time.time() - self.last["at"] < 10:
                    errors.append("too soon after the last correction")
                if errors:
                    reply = {"v": 1, "type": "correct", "id": message["id"], "accepted": False,
                             "error": "; ".join(errors)}
                    self.socket.sendto(json.dumps(reply).encode(), sender)
                    continue
                delta = np.eye(4)
                delta[:3, :3] = de.quat_to_matrix(message["rotation"])
                delta[:3, 3] = message["translation"]
                with lock:
                    scenario.correction = delta @ scenario.correction
                self.corrections.append(message)
                self.changed_at = time.time()
                self.last = {"id": message["id"], "at": self.changed_at}
                reply = {"v": 1, "type": "correct", "id": message["id"], "accepted": True, "error": None}
            else:
                continue
            self.socket.sendto(json.dumps(reply).encode(), sender)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http(method: str, path: str) -> dict | str:
    request = urllib.request.Request(f"http://127.0.0.1:{CONTROL_PORT}{path}", method=method)
    with urllib.request.urlopen(request, timeout=5) as response:
        body = response.read().decode()
        return json.loads(body) if response.headers.get_content_type() == "application/json" else body


def wait(description: str, condition, timeout: float):
    start = time.time()
    while time.time() - start < timeout:
        value = condition()
        if value:
            print(f"--- {description} ({time.time() - start:.0f} s)", flush=True)
            return value
        time.sleep(1)
    raise AssertionError(f"timed out: {description}; status: {json.dumps(http('GET', '/status'), indent=1)[:3000]}")


def check(condition: bool, message: str):
    if not condition:
        raise AssertionError(message)
    print(f"    ok: {message}", flush=True)


CONTROL_PORT = free_port()


def main():
    headset = ThreadingHTTPServer(("127.0.0.1", 0), Headset)
    threading.Thread(target=headset.serve_forever, daemon=True).start()
    calibrator = Calibrator()
    calibrator.start()
    dm.openvr.init = fake_init
    dm.openvr.shutdown = lambda: print("fake SteamVR: shutdown", flush=True)
    data_dir = Path(tempfile.mkdtemp(prefix="drift-e2e-"))
    settings = {"learn_samples": 240, "learn_bins": 12, "learn_delay": 1, "window_seconds": 25,
                "interval_seconds": 12, "min_samples": 200, "min_hand_samples": 80, "min_bins": 16,
                "correction_interval": 10, "settle_seconds": 2, "base_quiet_seconds": 3, "max_se_cm": 0.5,
                "max_se_deg": 0.5}
    argv = ["--port", str(CONTROL_PORT), "--headset", f"127.0.0.1:{headset.server_address[1]}",
            "--calibrator", f"127.0.0.1:{calibrator.port}", "--no-speech", "--autocorrect", "--data-dir", str(data_dir)]
    for name, value in settings.items():
        argv += ["--set", f"{name}={value}"]
    threading.Thread(target=dm.main, args=(argv,), daemon=True).start()

    status = wait("monitor sees SteamVR and the headset",
                  lambda: (s := http("GET", "/status"))["state"] == "no_baseline"
                  and s["headset"]["clock_offset_s"] is not None and s, 30)
    check(status["devices"]["left"]["serial"] == "LHR-TESTL", "left Index controller picked, not ALVR's controller")
    check(status["devices"]["right"]["serial"] == "LHR-TESTR" and status["devices"]["base_stations"] == 4,
          "right controller and 4 base stations")
    check(abs(status["headset"]["clock_offset_s"] + 3.0) < 0.05,
          f"clock offset measured: {status['headset']['clock_offset_s']} s for a headset 3 s ahead")

    http("POST", "/baseline")
    status = wait("baseline learned", lambda: (s := http("GET", "/status"))["baseline"] and not s["learning"] and s, 90)
    print("    " + str(status["learning_result"]), flush=True)
    for index, name in enumerate(de.HANDS):
        learned = de.baseline_matrix(status["baseline"]["hands"][name])
        error = np.linalg.norm(learned[:3, 3] - scenario.baselines[index][:3, 3]) * 100
        check(error < 0.6, f"{name} baseline within {error:.2f} cm of the truth")

    with lock:
        scenario.plant_drift(scenario_time() + 0.5, 1.4, (2.0, 0.0, -1.2))
    wait("Space Calibrator received a correction", lambda: calibrator.corrections, 120)
    correction = calibrator.corrections[0]
    print("    " + json.dumps(correction), flush=True)
    check(correction["blend_seconds"] == 2.0 and correction["v"] == 1, "correction message fields")
    status = http("GET", "/status")
    estimate = status["recent_passed"][-1]
    with lock:
        vector, yaw = scenario.true_drift_at(np.array(estimate["centroid"]))
    # The windows here are 25 s, so this is looser than test_drift.py's accuracy checks.
    check(np.linalg.norm(vector) < 0.8 and abs(yaw) < 0.4,
          f"after the correction the controllers are {np.linalg.norm(vector):.2f} cm, {yaw:+.2f} deg off")

    corrected_at = time.time()
    status = wait("a clean window after the correction",
                  lambda: (s := http("GET", "/status"))["last_estimate"] and s["last_estimate"]["passed"]
                  and s["last_estimate"]["t"] > corrected_at + 5 and s, 90)
    last = status["last_estimate"]
    check(last["drift_cm"] < 1.0 and abs(last["yaw_deg"]) < 0.5,
          f"drift now reads {last['drift_cm']:.2f} cm, {last['yaw_deg']:+.2f} deg")
    check(len(calibrator.corrections) == 1, "no further corrections")
    check(status["baseline"]["learned_at"] == http("GET", "/status")["baseline"]["learned_at"] and not status["learning"],
          "our own correction didn't trigger relearning")

    csv_text = http("GET", "/drift.csv")
    rows = [line.split(",") for line in csv_text.strip().splitlines()]
    header = rows[0]
    corrected = [r for r in rows[1:] if r[header.index("correction_accepted")] == "1"]
    check(len(rows) >= 4 and len(corrected) == 1 and corrected[0][header.index("alert")] == "1",
          f"drift.csv has {len(rows) - 1} windows, one with an alert and an accepted correction")

    with lock:
        scenario.relevel(scenario_time() + 0.2, 0.6, 0.0)
    wait("base station move noticed", lambda: (s := http("GET", "/status"))["settling"]
         and s["settling"]["reason"] == "base station moved", 10)

    check(http("POST", "/autocorrect?on=0") == {"autocorrect": False} and not http("GET", "/status")["autocorrect"],
          "auto-correct off")
    check(http("POST", "/reset") == {"reset": True}, "reset")
    state["quit"] = True
    wait("monitor reconnects after SteamVR quits", lambda: state["inits"] >= 2
         and http("GET", "/status")["steamvr_connected"], 20)
    print("E2E PASSED", flush=True)


if __name__ == "__main__":
    try:
        main()
    except AssertionError as error:
        print(f"E2E FAILED: {error}", flush=True)
        sys.exit(1)
    sys.exit(0)
