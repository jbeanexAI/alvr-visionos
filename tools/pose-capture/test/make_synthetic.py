"""Writes a synthetic pose_recorder session with a known tracker-space tilt, for validating pose_capture.py.

  python3 make_synthetic.py OUT_DIR [--pitch 4] [--roll -2] [--gap 2]
  uv run ../pose_capture.py analyze OUT_DIR

The headset's neck pivot sits 10 cm below and 8 cm behind it (12.8 cm), so the report should show the given tilts, a
knee-bend hip drift matching their combined angle, and a 12.8 cm head pivot.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

FS = 100
STEPS = [("still_start", 6), ("squats", 16), ("knee_bends", 13), ("nods", 10), ("tilts", 10), ("turns", 10),
         ("walk_forward", 12), ("walk_side", 12), ("still_end", 6)]
GAP = 2.0
R0 = np.array([0.0, 0.10, -0.08])  # neck pivot -> headset, head frame (x right, y up, z back)


def rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def quat(m):
    w = math.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    return np.array([w, (m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w), (m[1, 0] - m[0, 1]) / (4 * w)])


def bump(t, start, duration):
    """0 -> 1 smoothstep between start and start + duration."""
    x = np.clip((t - start) / duration, 0, 1)
    return x * x * (3 - 2 * x)


def foot_track(t, moves, base):
    """moves: list of (start_time, target) for one foot; returns positions (N, 3) with swing lift."""
    pos = np.tile(base, (len(t), 1)).astype(float)
    current = np.array(base, float)
    for start, target in moves:
        target = np.array(target, float)
        k = bump(t, start, 0.4)[:, None]
        active = (t >= start)
        pos[active] = (current + (target - current) * k)[active]
        lift = np.where((t >= start) & (t <= start + 0.4), np.sin(np.pi * (t - start) / 0.4) * 0.08, 0)
        pos[active, 1] += lift[active]
        current = target
    return pos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--pitch", type=float, default=4.0, help="tracker space tilt about X (deg)")
    parser.add_argument("--roll", type=float, default=-2.0, help="tracker space tilt about Z (deg)")
    parser.add_argument("--yaw", type=float, default=0.0, help="tracker space turn about Y (deg, counterclockwise from above)")
    parser.add_argument("--gap", type=float, default=GAP, help="seconds between steps (spoken prompts)")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    error_rotation = ry(math.radians(args.yaw)) @ rx(math.radians(args.pitch)) @ rz(math.radians(args.roll))
    error_translation = np.array([0.03, 0.01, -0.02])

    t0 = 1_800_000_000.0
    marks, rows = [], []
    clock = t0 + 1.0
    body = np.array([0.0, 0.0, 0.0])
    left, right = np.array([-0.12, 0.08, 0.0]), np.array([0.12, 0.08, 0.0])
    for step, duration in STEPS:
        marks.append((clock, f"{step}:start"))
        t = np.arange(0, duration, 1 / FS)
        n = len(t)
        eye = np.full(n, 1.65)
        waist_h = np.full(n, 0.95)
        hips_back = np.zeros(n)
        lean = np.zeros(n)
        yaw = np.zeros(n)
        pitch = np.zeros(n)
        roll = np.zeros(n)
        lf = np.tile(left, (n, 1))
        rf = np.tile(right, (n, 1))
        cyc = lambda period: (1 - np.cos(2 * np.pi * t / period)) / 2
        if step == "squats":
            s = cyc(duration / 3)
            eye -= 0.40 * s
            waist_h -= 0.42 * s
            hips_back = 0.15 * s
            lean = 0.05 * s
        elif step == "knee_bends":
            s = cyc(duration / 3)
            eye -= 0.15 * s
            waist_h -= 0.15 * s
        elif step == "nods":
            pitch = np.radians(20) * np.sin(2 * np.pi * t / (duration / 3))
        elif step == "tilts":
            roll = np.radians(15) * np.sin(2 * np.pi * t / (duration / 3))
        elif step == "turns":
            yaw = np.radians(40) * np.sin(2 * np.pi * t / (duration / 3))
        elif step == "walk_forward":
            lf = foot_track(t, [(1.0, left + [0, 0, -0.5]), (3.0, left + [0, 0, -1.0]), (7.0, left)], left)
            rf = foot_track(t, [(2.0, right + [0, 0, -1.0]), (6.0, right + [0, 0, -0.5]), (8.0, right)], right)
        elif step == "walk_side":
            lf = foot_track(t, [(1.0, left + [-0.35, 0, 0]), (3.0, left + [-0.70, 0, 0]), (7.0, left + [-0.35, 0, 0]),
                                (9.0, left)], left)
            rf = foot_track(t, [(2.0, right + [-0.35, 0, 0]), (4.0, right + [-0.70, 0, 0]), (6.0, right + [-0.35, 0, 0]),
                                (8.0, right)], right)

        center = (lf + rf) / 2
        center[:, 1] = 0
        kernel = np.ones(40) / 40
        center = np.column_stack([np.convolve(np.pad(center[:, k], (20, 19), mode="edge"), kernel, mode="valid")
                                  for k in range(3)])
        for i in range(n):
            ts = clock + t[i]
            head_r = ry(yaw[i]) @ rx(pitch[i]) @ rz(-roll[i])
            neck = center[i] + np.array([0, eye[i] - 0.10, -lean[i]])
            hmd = neck + head_r @ R0
            waist = center[i] + np.array([0, waist_h[i], hips_back[i]])
            q_hmd = quat(head_r)
            rows.append((ts, 0, hmd + rng.normal(0, 0.0003, 3), q_hmd))
            for index, p in ((3, lf[i]), (4, rf[i]), (5, waist)):
                measured = error_rotation @ p + error_translation + rng.normal(0, 0.0007, 3)
                rows.append((ts, index, measured, quat(error_rotation)))
            for index, p in ((1, np.array([2.0, 2.2, -2.0])), (2, np.array([-2.0, 2.2, 2.0]))):
                rows.append((ts, index, p, np.array([1.0, 0, 0, 0])))
        marks.append((clock + duration, f"{step}:end"))
        clock += duration + args.gap

    with open(out / "recording.csv", "w") as f:
        f.write("t,index,valid,result,x,y,z,qw,qx,qy,qz,vx,vy,vz,wx,wy,wz\n")
        for ts, index, p, q in rows:
            f.write(f"{ts:.6f},{index},1,200,{p[0]:.5f},{p[1]:.5f},{p[2]:.5f},{q[0]:.6f},{q[1]:.6f},{q[2]:.6f},{q[3]:.6f},0,0,0,0,0,0\n")
    with open(out / "recording.marks.csv", "w") as f:
        f.write("t,label\n")
        for ts, label in marks:
            f.write(f"{ts:.6f},{label}\n")
    devices = [
        {"index": 0, "class": "HMD", "serial": "ALVR-SYNTH", "model": "Apple Vision Pro (synthetic)", "manufacturer": "",
         "tracking_system": "ALVR server", "controller_type": ""},
        {"index": 1, "class": "TrackingReference", "serial": "LHB-1", "model": "Valve SR Imp", "manufacturer": "",
         "tracking_system": "lighthouse", "controller_type": ""},
        {"index": 2, "class": "TrackingReference", "serial": "LHB-2", "model": "Valve SR Imp", "manufacturer": "",
         "tracking_system": "lighthouse", "controller_type": ""},
    ] + [{"index": i, "class": "GenericTracker", "serial": f"LHR-{i}", "model": "VIVE Tracker 3.0", "manufacturer": "",
          "tracking_system": "lighthouse", "controller_type": "vive_tracker"} for i in (3, 4, 5)]
    (out / "recording.devices.json").write_text(json.dumps(devices, indent=1))
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
