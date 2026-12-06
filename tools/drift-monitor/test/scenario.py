"""A simulated person wearing the Vision Pro and holding Index controllers, for the drift monitor tests.

One ground truth produces what the monitor sees: SteamVR rows (the HMD in ALVR's frame, Lighthouse controllers after
any drift and Space Calibrator correction), base station poses, and the headset's /hands stream lines. The hands hold
still poses for a few seconds and move between them; the head sways a little. Hand tracking has white noise plus a
slowly wandering bias, in position and orientation. Times are seconds since the scenario's start, on the PC clock.

Events (all optional):
  plant_drift(t, yaw_deg, translation_cm)   Lighthouse space moves relative to headset space (base stations don't)
  relevel(t, pitch_deg, roll_deg)           a SteamVR re-solve: Lighthouse space and the base stations tilt
  grip_shift(t, hand, translation_cm, yaw)  a controller slips in its strap
  lose_hand(t0, t1, hand, low_confidence)   hand tracking lost, or only partly tracked
  turn(t0, t1, deg_per_s)                   the person turns
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import drift_estimator as de  # noqa: E402

HAND_RATE = 30.0


def rotation(yaw=0.0, pitch=0.0, roll=0.0) -> np.ndarray:
    a, b, c = (math.radians(v) for v in (yaw, pitch, roll))
    rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return de.rotation_y(a) @ rx @ rz


def pose(position=(0.0, 0.0, 0.0), yaw=0.0, pitch=0.0, roll=0.0) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = rotation(yaw, pitch, roll)
    m[:3, 3] = position
    return m


def small_rotation(vector: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(vector)
    if angle < 1e-12:
        return np.eye(3)
    k = vector / angle
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * kx + (1 - math.cos(angle)) * kx @ kx


class Scenario:
    def __init__(self, seed: int = 1, duration: float = 1200.0, person=(0.8, 0.0, -0.5), facing: float = 25.0,
                 head_offset=(0.0, -0.015, -0.035), hmd_lag: float = 0.03, clock_offset: float = 0.0,
                 hand_noise_m: float = 0.004, hand_bias_m: float = 0.003, hand_noise_deg: float = 2.0,
                 hand_bias_deg: float = 1.5, lighthouse_noise_m: float = 0.0004, hold=(3.0, 6.0), move: float = 0.8,
                 start: float = 1_765_000_000.0):
        self.rng = np.random.default_rng(seed)
        self.start = start
        self.person = np.array(person, float)
        self.facing = facing
        self.head_offset = np.array(head_offset, float)
        self.hmd_lag, self.clock_offset = hmd_lag, clock_offset
        self.hand_noise_m, self.hand_bias_m = hand_noise_m, hand_bias_m
        self.hand_noise = math.radians(hand_noise_deg)
        self.hand_bias = math.radians(hand_bias_deg)
        self.lighthouse_noise_m = lighthouse_noise_m
        # Palm to controller origin, roughly where an Index controller sits on a strapped hand.
        self.baselines = {0: pose((0.015, -0.03, 0.06), yaw=-15, pitch=-35, roll=20),
                          1: pose((-0.015, -0.03, 0.06), yaw=15, pitch=-35, roll=-20)}
        self.wrist_from_palm = pose((0.0, 0.0, 0.07))
        self.headset_drift = np.eye(4)
        self.lighthouse_drift = np.eye(4)
        self.correction = np.eye(4)
        self.events: list[tuple[float, str, object]] = []
        self.lost: list[tuple[float, float, int, bool]] = []
        self.turns: list[tuple[float, float, float]] = []
        self.base_true = [pose((x, 2.2, z), yaw=y, pitch=-30) for x, z, y in
                          ((-2.0, -2.0, 45), (2.0, -2.0, -45), (2.0, 2.0, -135), (-2.0, 2.0, 135))]
        self.bias = {h: (np.zeros(3), np.zeros(3)) for h in (0, 1)}
        self.bias_t = {h: None for h in (0, 1)}
        self.sequence = 0
        self._schedule(duration, hold, move)

    # ------------------------------------------------------------ events

    def plant_drift(self, t: float, yaw_deg: float, translation_cm):
        delta = np.eye(4)
        delta[:3, :3] = de.rotation_y(math.radians(yaw_deg))
        delta[:3, 3] = np.array(translation_cm, float) / 100
        self.events.append((t, "headset_drift", delta))

    def relevel(self, t: float, pitch_deg: float, roll_deg: float):
        delta = pose(yaw=0, pitch=pitch_deg, roll=roll_deg)
        self.events.append((t, "lighthouse_drift", delta))

    def grip_shift(self, t: float, hand: int, translation_cm, yaw_deg: float = 0.0):
        self.events.append((t, "grip", (hand, pose(np.array(translation_cm, float) / 100, yaw=yaw_deg))))

    def lose_hand(self, t0: float, t1: float, hand: int, low_confidence: bool = False):
        self.lost.append((t0, t1, hand, low_confidence))

    def turn(self, t0: float, t1: float, deg_per_s: float):
        self.turns.append((t0, t1, deg_per_s))

    def advance(self, t: float) -> list[str]:
        """Applies events due by t; returns their kinds."""
        due = [e for e in self.events if e[0] <= t]
        self.events = [e for e in self.events if e[0] > t]
        for _, kind, data in due:
            if kind == "headset_drift":
                self.headset_drift = data @ self.headset_drift
            elif kind == "lighthouse_drift":
                self.lighthouse_drift = data @ self.lighthouse_drift
            elif kind == "grip":
                hand, offset = data
                self.baselines[hand] = offset @ self.baselines[hand]
        return [kind for _, kind, _ in due]

    @property
    def drift(self) -> np.ndarray:
        """Where SteamVR reports a Lighthouse device relative to where it is, after Space Calibrator's corrections."""
        return self.correction @ self.headset_drift @ self.lighthouse_drift

    # ------------------------------------------------------------ ground truth

    def _schedule(self, duration: float, hold, move: float):
        self.holds = []
        t = -1.0
        while t < duration:
            length = self.rng.uniform(*hold)
            poses = []
            for side in (-1, 1):
                position = (side * self.rng.uniform(0.15, 0.35), self.rng.uniform(0.95, 1.35), self.rng.uniform(-0.5, -0.25))
                poses.append(de.matrix_to_pose(pose(position, yaw=-side * 20 + self.rng.uniform(-30, 30),
                                                    pitch=self.rng.uniform(-30, 30), roll=side * 70 + self.rng.uniform(-40, 40))))
            self.holds.append((t, t + length, poses))
            t += length + move
        self.move = move
        self.hold_starts = np.array([h[0] for h in self.holds])

    def _yaw(self, t: float) -> float:
        turned = sum(rate * (min(t, t1) - t0) for t0, t1, rate in self.turns if t > t0)
        return self.facing + turned + 0.4 * math.sin(2 * math.pi * 0.13 * t)

    def body(self, t: float) -> np.ndarray:
        return pose(self.person, yaw=self._yaw(t) - 0.4 * math.sin(2 * math.pi * 0.13 * t))

    def head(self, t: float) -> np.ndarray:
        """The device anchor (ARKit's head pose) in the world."""
        sway = (0.002 * math.sin(2 * math.pi * 0.23 * t), 0.0015 * math.sin(2 * math.pi * 0.31 * t + 1),
                0.002 * math.sin(2 * math.pi * 0.17 * t + 2))
        position = self.person + np.array([0.0, 1.62, 0.0]) + sway
        return pose(position, yaw=self._yaw(t), pitch=-25 + 0.3 * math.sin(2 * math.pi * 0.19 * t))

    def hand(self, t: float, index: int) -> np.ndarray:
        """The palm in the world."""
        k = int(np.searchsorted(self.hold_starts, t, side="right")) - 1
        start, end, poses = self.holds[max(k, 0)]
        local = poses[index]
        if t > end and k + 1 < len(self.holds):
            alpha = min(1.0, (t - end) / self.move)
            alpha = alpha * alpha * (3 - 2 * alpha)
            local = de.interpolate_poses(local, self.holds[k + 1][2][index], alpha)
        tremor = 0.0008 * np.array([math.sin(2 * math.pi * 1.7 * t + index), math.sin(2 * math.pi * 2.3 * t + 2 * index),
                                    math.sin(2 * math.pi * 1.1 * t + 3)])
        m = self.body(t) @ de.pose_to_matrix(local)
        m[:3, 3] += tremor
        return m

    def controller(self, t: float, index: int) -> np.ndarray:
        return self.hand(t, index) @ self.baselines[index]

    # ------------------------------------------------------------ what the monitor sees

    def openvr_row(self, t: float) -> np.ndarray:
        row = np.zeros(de.PoseHistory.WIDTH)
        hmd = self.head(t - self.hmd_lag)
        hmd[:3, 3] += hmd[:3, :3] @ self.head_offset
        row[de.PoseHistory.HMD] = de.matrix_to_pose(hmd)
        row[de.PoseHistory.HMD_OK] = 1
        for index, columns, ok in ((0, de.PoseHistory.LEFT, de.PoseHistory.LEFT_OK),
                                   (1, de.PoseHistory.RIGHT, de.PoseHistory.RIGHT_OK)):
            m = self.drift @ self.controller(t, index)
            m[:3, 3] += self.rng.normal(0, self.lighthouse_noise_m, 3)
            row[columns] = de.matrix_to_pose(m)
            row[ok] = 1
        return row

    def base_stations(self) -> list[np.ndarray]:
        return [self.lighthouse_drift @ b for b in self.base_true]

    def _measured_hand(self, t: float, index: int) -> np.ndarray:
        position_bias, angle_bias = self.bias[index]
        last = self.bias_t[index]
        dt = 0.0 if last is None else max(0.0, t - last)
        decay = math.exp(-dt / 1.5)
        spread = math.sqrt(max(0.0, 1 - decay * decay))
        position_bias = position_bias * decay + self.rng.normal(0, self.hand_bias_m, 3) * spread
        angle_bias = angle_bias * decay + self.rng.normal(0, self.hand_bias, 3) * spread
        if last is None:
            position_bias = self.rng.normal(0, self.hand_bias_m, 3)
            angle_bias = self.rng.normal(0, self.hand_bias, 3)
        self.bias[index], self.bias_t[index] = (position_bias, angle_bias), t
        m = self.hand(t, index)
        m[:3, :3] = m[:3, :3] @ small_rotation(angle_bias + self.rng.normal(0, self.hand_noise, 3))
        m[:3, 3] += position_bias + self.rng.normal(0, self.hand_noise_m, 3)
        return m

    def hands_line(self, t: float, latency: float = 0.004) -> tuple[dict, float]:
        """The /hands line the headset sends at PC time t, and the PC time it arrives."""
        self.sequence += 1
        sample_t = t - 0.02
        head_inverse = de.inverse(self.head(sample_t))
        line = {"v": 1, "seq": self.sequence, "sent": self.start + t + self.clock_offset,
                "head_offset": self.head_offset.tolist()}
        for index, name in enumerate(de.HANDS):
            hand = {"t": self.start + sample_t + self.clock_offset, "tracked": True, "head_tracked": True,
                    "confidence": {"tracked_joints": 27, "joints": 27, "key_joints": True, "fidelity": "high"}}
            lost = [entry for entry in self.lost if entry[0] <= t < entry[1] and entry[2] == index]
            if lost and not lost[0][3]:
                hand["tracked"] = False
                del hand["confidence"]
            else:
                if lost:
                    hand["confidence"].update(tracked_joints=11, key_joints=False)
                palm = head_inverse @ self._measured_hand(sample_t, index)
                hand["palm"] = de.matrix_to_pose(palm).tolist()
                hand["wrist"] = de.matrix_to_pose(palm @ self.wrist_from_palm).tolist()
                hand["forearm_wrist"] = de.matrix_to_pose(palm @ self.wrist_from_palm @ pose((0, 0, 0.03))).tolist()
            line[name] = hand
        return line, self.start + t + latency

    def true_drift_at(self, point: np.ndarray) -> tuple[np.ndarray, float]:
        """What the monitor should report: the drift vector (cm) at a reported controller position, point - D^-1(point),
        and the drift's yaw (deg)."""
        undo = de.inverse(self.drift)
        return (point - (undo[:3, :3] @ point + undo[:3, 3])) * 100, de.yaw_pitch_roll(self.drift[:3, :3])[0]
