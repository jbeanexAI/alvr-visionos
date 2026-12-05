"""Runs pose_recorder.py against a fake SteamVR that replays a synthetic session, using the real pyopenvr types.

  python make_synthetic.py /tmp/synth --gap 0
  python fake_steamvr.py /tmp/synth 19963 /tmp/recordings
  ALVR_POSE_RECORDER=127.0.0.1:19963 uv run ../pose_capture.py guided --no-say

Playback starts when a recording starts. Three seconds after it stops, the fake sends VREvent_Quit to exercise the
recorder's quit acknowledgement and reconnect. pyopenvr's macOS library is x86_64-only, so on Apple silicon run this
with an x86_64 Python (for example `uv run --python cpython-3.12-macos-x86_64-none --with openvr --with numpy`).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import openvr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pose_recorder  # noqa: E402

data, port, recordings = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
rows = np.loadtxt(data / "recording.csv", delimiter=",", skiprows=1)
series = {int(i): rows[rows[:, 1] == i] for i in np.unique(rows[:, 1])}
devices = {d["index"]: d for d in json.loads((data / "recording.devices.json").read_text())}
marks = np.loadtxt(data / "recording.marks.csv", delimiter=",", skiprows=1, usecols=0)
lead = float(marks.min() - rows[:, 0].min())
classes = {"HMD": openvr.TrackedDeviceClass_HMD, "GenericTracker": openvr.TrackedDeviceClass_GenericTracker,
           "TrackingReference": openvr.TrackedDeviceClass_TrackingReference}
state = {"t0": None, "quit_at": None, "inits": 0}


def rotation(q):
    w, x, y, z = q / np.linalg.norm(q)
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


class FakeSystem:
    def pollNextEvent(self, event):
        if state["quit_at"] and time.time() > state["quit_at"]:
            state["quit_at"] = None
            event.eventType = openvr.VREvent_Quit
            return True
        return False

    def acknowledgeQuit_Exiting(self):
        print("fake: quit acknowledged", flush=True)

    def getTrackedDeviceClass(self, index):
        return classes[devices[index]["class"]]

    def getStringTrackedDeviceProperty(self, index, prop):
        d = devices[index]
        value = {openvr.Prop_SerialNumber_String: d["serial"], openvr.Prop_ModelNumber_String: d["model"],
                 openvr.Prop_TrackingSystemName_String: d["tracking_system"]}.get(prop)
        if value is None:
            raise openvr.OpenVRError("property not found")
        return value

    def getDeviceToAbsoluteTrackingPose(self, origin, predicted, poses):
        assert origin == openvr.TrackingUniverseStanding and predicted == 0
        offset = 0.0 if state["t0"] is None else time.time() - state["t0"] + lead
        for index, s in series.items():
            row = s[min(len(s) - 1, int(offset * 100))]
            pose = poses[index]
            r = rotation(row[7:11])
            for i in range(3):
                for j in range(3):
                    pose.mDeviceToAbsoluteTracking.m[i][j] = r[i][j]
                pose.mDeviceToAbsoluteTracking.m[i][3] = row[4 + i]
            pose.bPoseIsValid = True
            pose.bDeviceIsConnected = True
            pose.eTrackingResult = openvr.TrackingResult_Running_OK
        return poses


def fake_init(application_type, *args):
    assert application_type == openvr.VRApplication_Background
    state["inits"] += 1
    print(f"fake: init #{state['inits']}", flush=True)
    return FakeSystem()


original_start, original_stop = pose_recorder.Recorder.start, pose_recorder.Recorder.stop


def start(self, name):
    state["t0"] = time.time()
    return original_start(self, name)


def stop(self):
    state["quit_at"] = time.time() + 3
    return original_stop(self)


pose_recorder.openvr.init = fake_init
pose_recorder.openvr.shutdown = lambda: print("fake: shutdown", flush=True)
pose_recorder.Recorder.start, pose_recorder.Recorder.stop = start, stop
pose_recorder.RECORDINGS = recordings
sys.argv = ["pose_recorder.py", "--port", port]
pose_recorder.main()
