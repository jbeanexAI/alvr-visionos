"""SteamVR pose recorder for diagnosing tracking alignment.

Reads every tracked device's pose from SteamVR at ~100 Hz, as games see them (after Space Calibrator and any other
pose-adjusting drivers), and records them on request. Control it over HTTP (default port 9963):

  GET  /status                  SteamVR connection, devices, current recording
  POST /start?name=NAME         start recording to recordings/NAME.csv
  POST /mark?label=TEXT         add a labeled marker to the current recording (recordings/NAME.marks.csv)
  POST /stop                    finish the current recording
  GET  /recordings/FILE         download NAME.csv, NAME.marks.csv or NAME.devices.json

  python pose_recorder.py [--port 9963] [--rate 100]

Needs `pip install openvr`. Run it in the logged-in desktop session, since OpenVR clients have to share a session with
SteamVR; it waits for SteamVR and reconnects when SteamVR restarts. Under pythonw it logs to pose_recorder.log.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import openvr

HERE = Path(__file__).resolve().parent
RECORDINGS = HERE / "recordings"
CLASS_NAMES = {
    openvr.TrackedDeviceClass_HMD: "HMD",
    openvr.TrackedDeviceClass_Controller: "Controller",
    openvr.TrackedDeviceClass_GenericTracker: "GenericTracker",
    openvr.TrackedDeviceClass_TrackingReference: "TrackingReference",
    openvr.TrackedDeviceClass_DisplayRedirect: "DisplayRedirect",
}
COLUMNS = ["t", "index", "valid", "result", "x", "y", "z", "qw", "qx", "qy", "qz", "vx", "vy", "vz", "wx", "wy", "wz"]


def log(message: str):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}", flush=True)


def quaternion(m) -> tuple[float, float, float, float]:
    """(w, x, y, z) from the rotation part of an OpenVR 3x4 matrix."""
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0:
        s = 0.5 / math.sqrt(trace + 1.0)
        return 0.25 / s, (m[2][1] - m[1][2]) * s, (m[0][2] - m[2][0]) * s, (m[1][0] - m[0][1]) * s
    if m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = 2.0 * math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2])
        return (m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s
    if m[1][1] > m[2][2]:
        s = 2.0 * math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2])
        return (m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s
    s = 2.0 * math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1])
    return (m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s


class Recorder:
    def __init__(self, rate: float):
        self.rate = rate
        self.lock = threading.Lock()
        self.connected = False
        self.devices: dict[int, dict] = {}
        self.name: str | None = None
        self.writer = None
        self.file = None
        self.marks = None
        self.rows = 0
        self.samples = 0
        self.started_at = 0.0

    # ------------------------------------------------------------ control (HTTP thread)

    def start(self, name: str) -> str:
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", name)[:80] or time.strftime("%Y%m%d-%H%M%S")
        with self.lock:
            self._close()
            RECORDINGS.mkdir(exist_ok=True)
            self.file = open(RECORDINGS / f"{name}.csv", "w", newline="")
            self.writer = csv.writer(self.file)
            self.writer.writerow(COLUMNS)
            self.marks = open(RECORDINGS / f"{name}.marks.csv", "w", newline="")
            self.marks.write("t,label\n")
            self.name, self.rows, self.started_at = name, 0, time.time()
            self._write_devices()
        return name

    def mark(self, label: str) -> bool:
        with self.lock:
            if not self.marks:
                return False
            self.marks.write(f"{time.time():.6f},{label.replace(',', ';')}\n")
            self.marks.flush()
            return True

    def stop(self) -> str | None:
        with self.lock:
            name = self.name
            self._close()
            return name

    def status(self) -> dict:
        with self.lock:
            return {
                "steamvr_connected": self.connected,
                "rate_hz": self.rate,
                "devices": list(self.devices.values()),
                "recording": self.name,
                "rows": self.rows,
                "seconds": round(time.time() - self.started_at, 1) if self.name else 0,
                "samples_since_start": self.samples,
            }

    def _close(self):
        if self.file:
            self._write_devices()
            self.file.close()
            self.marks.close()
        self.file = self.writer = self.marks = self.name = None

    def _write_devices(self):
        if self.name:
            (RECORDINGS / f"{self.name}.devices.json").write_text(json.dumps(list(self.devices.values()), indent=1))

    # ------------------------------------------------------------ SteamVR loop (main thread)

    def _describe(self, vr, index: int) -> dict:
        def prop(p):
            try:
                return vr.getStringTrackedDeviceProperty(index, p)
            except openvr.OpenVRError:
                return ""
        return {
            "index": index,
            "class": CLASS_NAMES.get(vr.getTrackedDeviceClass(index), "Invalid"),
            "serial": prop(openvr.Prop_SerialNumber_String),
            "model": prop(openvr.Prop_ModelNumber_String),
            "manufacturer": prop(openvr.Prop_ManufacturerName_String),
            "tracking_system": prop(openvr.Prop_TrackingSystemName_String),
            "controller_type": prop(openvr.Prop_ControllerType_String),
        }

    def run(self):
        while True:
            try:
                vr = openvr.init(openvr.VRApplication_Background)
            except openvr.OpenVRError:
                time.sleep(3)
                continue
            with self.lock:
                self.connected = True
                self.devices = {}
            log("connected to SteamVR")
            try:
                self._poll(vr)
            except Exception:
                log("pose loop failed:\n" + traceback.format_exc())
            finally:
                with self.lock:
                    self.connected = False
                openvr.shutdown()
                log("disconnected from SteamVR")
            time.sleep(3)

    def _poll(self, vr):
        event = openvr.VREvent_t()
        period = 1.0 / self.rate
        next_tick = time.perf_counter()
        poses_type = openvr.TrackedDevicePose_t * openvr.k_unMaxTrackedDeviceCount
        poses = poses_type()
        while True:
            while vr.pollNextEvent(event):
                if event.eventType == openvr.VREvent_Quit:
                    # SteamVR waits for background apps to acknowledge before it shuts down.
                    vr.acknowledgeQuit_Exiting()
                    return
                if event.eventType in (openvr.VREvent_TrackedDeviceActivated, openvr.VREvent_TrackedDeviceDeactivated,
                                       openvr.VREvent_TrackedDeviceUpdated):
                    with self.lock:
                        self.devices.pop(event.trackedDeviceIndex, None)

            vr.getDeviceToAbsoluteTrackingPose(openvr.TrackingUniverseStanding, 0, poses)
            now = time.time()
            rows, tracking = [], {}
            for index, pose in enumerate(poses):
                if not pose.bDeviceIsConnected:
                    continue
                if index not in self.devices:
                    description = self._describe(vr, index)
                    with self.lock:
                        self.devices[index] = description
                        self._write_devices()
                tracking[index] = bool(pose.bPoseIsValid)
                m = pose.mDeviceToAbsoluteTracking
                w, x, y, z = quaternion(m)
                v, a = pose.vVelocity, pose.vAngularVelocity
                rows.append([f"{now:.6f}", index, int(pose.bPoseIsValid), int(pose.eTrackingResult),
                             f"{m[0][3]:.5f}", f"{m[1][3]:.5f}", f"{m[2][3]:.5f}",
                             f"{w:.6f}", f"{x:.6f}", f"{y:.6f}", f"{z:.6f}",
                             f"{v[0]:.4f}", f"{v[1]:.4f}", f"{v[2]:.4f}", f"{a[0]:.4f}", f"{a[1]:.4f}", f"{a[2]:.4f}"])
            with self.lock:
                for index, valid in tracking.items():
                    if index in self.devices:
                        self.devices[index]["tracking"] = valid
                self.samples += 1
                if self.writer:
                    self.writer.writerows(rows)
                    self.rows += len(rows)
                    if self.samples % 50 == 0:
                        self.file.flush()

            next_tick += period
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.perf_counter()


def serve(recorder: Recorder, port: int):
    class Handler(BaseHTTPRequestHandler):
        def _reply(self, code: int, body: bytes, kind: str = "application/json"):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200):
            self._reply(code, json.dumps(obj).encode())

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/status":
                self._json(recorder.status())
            elif url.path.startswith("/recordings/"):
                name = Path(url.path).name
                path = RECORDINGS / name
                if re.fullmatch(r"[A-Za-z0-9_.-]+", name) and path.is_file():
                    self._reply(200, path.read_bytes(), "text/csv" if name.endswith(".csv") else "application/json")
                else:
                    self._json({"error": "not found"}, 404)
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            url = urlparse(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path == "/start":
                self._json({"recording": recorder.start(query.get("name", ""))})
            elif url.path == "/mark":
                ok = recorder.mark(query.get("label", "mark"))
                self._json({"ok": ok}, 200 if ok else 409)
            elif url.path == "/stop":
                self._json({"stopped": recorder.stop()})
            else:
                self._json({"error": "not found"}, 404)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log(f"control on http://0.0.0.0:{port}/status")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=9963)
    parser.add_argument("--rate", type=float, default=100.0, help="pose samples per second")
    args = parser.parse_args()
    if sys.stdout is None:
        sys.stdout = sys.stderr = open(HERE / "pose_recorder.log", "a", buffering=1)
    recorder = Recorder(args.rate)
    serve(recorder, args.port)
    recorder.run()


if __name__ == "__main__":
    main()
