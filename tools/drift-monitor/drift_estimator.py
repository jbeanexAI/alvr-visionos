"""Math for the controller drift monitor (drift_monitor.py): poses, time pairing, quality gates, the hand-to-controller
baseline and the world-space drift fit. No OpenVR or networking, so tests can drive it with synthetic data.

Poses are 4x4 matrices or [x, y, z, qw, qx, qy, qz] (meters), quaternions are (w, x, y, z), and the world is SteamVR's
standing universe (+Y up). Yaw turns about +Y, positive counterclockwise seen from above.

A drift D is how far Lighthouse space has moved from headset space: a controller the hands place at x is reported at
D(x). The fit finds the correction C = D^-1, which is what Space Calibrator pre-multiplies into its calibration.
"""

from __future__ import annotations

import json
import math
import threading
from collections import deque
from dataclasses import dataclass, fields

import numpy as np

HANDS = ("left", "right")
# Window rejections that only mean "not enough clean data yet"; they don't break a run of agreeing windows. Reasons
# read "key: detail".
DATA_REASONS = ("too few",)


@dataclass
class Params:
    # Hand stream joint the controller is rigidly offset from: "palm" (OpenXR palm point, wrist orientation) or "wrist".
    reference: str = "palm"
    min_joint_fraction: float = 0.6
    # Stillness over +-still_span s around each sample. ALVR's HMD pose and the hand's timestamp can be tens of ms
    # apart, and a 6 deg/s head turn for 50 ms moves a hand 0.5 m away by ~2.6 mm.
    still_span: float = 0.25
    head_max_speed: float = 0.04
    head_max_turn: float = 6.0
    hand_max_speed: float = 0.05
    hand_max_turn: float = 20.0
    # Relative to the head, between hand-tracking samples up to 0.1 s apart: catches tracking glitches. Plain jitter
    # moves the palm ~1 cm between 30 Hz samples and is left to the robust fit.
    hand_max_jump_cm: float = 1.5
    max_openvr_gap: float = 0.05
    # Samples are ignored this long after a base station pose change, and after a calibration change or correction.
    base_quiet_seconds: float = 10.0
    settle_seconds: float = 5.0
    learn_samples: int = 600
    learn_bins: int = 30
    learn_timeout: float = 180.0
    learn_delay: float = 5.0
    window_seconds: float = 180.0
    interval_seconds: float = 120.0
    min_samples: int = 200
    min_hand_samples: int = 60
    # Distinct (hand, second) bins, a stand-in for independent samples: hand tracking errors last ~a second.
    min_bins: int = 20
    max_residual_cm: float = 1.5
    # Real drift moves both hands' controllers the same way in the world; a controller slipping in its strap moves the
    # same way in its own frame. agree_cm limits the left vs right mean residual; grip_cm and grip_deg each hand's mean
    # residual and rotation in its controller's frame (the rotation also holds the baseline's ~1 deg error);
    # agree_deg yaw from positions vs orientations; lr_yaw_deg left vs right yaw. With both hands nearly still, a
    # slip straight forward on one hand looks like a yaw to positions, so it relies on agree_deg and grip_cm.
    agree_cm: float = 0.8
    grip_cm: float = 0.6
    grip_deg: float = 3.0
    agree_deg: float = 1.5
    lr_yaw_deg: float = 2.0
    max_se_cm: float = 0.3
    max_se_deg: float = 0.3
    # Per-sample noise floors that weight positions against hand-tracking orientations in the yaw fit. Orientations
    # also carry the baseline's rotation error (~0.5-1 deg, seen differently in every hand pose), which more samples
    # don't average away, so they only matter when the hands are close together.
    position_sigma_cm: float = 1.0
    orientation_sigma_deg: float = 10.0
    threshold_cm: float = 1.5
    threshold_deg: float = 1.0
    # A correction needs this many passing windows in a row that agree within confirm_cm / confirm_deg.
    confirm_windows: int = 2
    confirm_cm: float = 0.8
    confirm_deg: float = 0.6
    gain: float = 1.0
    max_correction_cm: float = 5.0
    max_correction_deg: float = 3.0
    correction_interval: float = 120.0
    blend_seconds: float = 2.0
    alert_repeat_seconds: float = 600.0

    def set(self, name: str, value: str):
        for f in fields(self):
            if f.name == name:
                setattr(self, name, type(getattr(self, name))(value))
                return
        raise KeyError(name)


# ---------------------------------------------------------------- rotations and poses

def quat_to_matrix(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def matrix_to_quat(m) -> np.ndarray:
    m = np.asarray(m, float)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 0.5 / math.sqrt(trace + 1.0)
        q = [0.25 / s, (m[2, 1] - m[1, 2]) * s, (m[0, 2] - m[2, 0]) * s, (m[1, 0] - m[0, 1]) * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q) / np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def pose_to_matrix(pose) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = quat_to_matrix(pose[3:7])
    m[:3, 3] = pose[:3]
    return m


def matrix_to_pose(m) -> np.ndarray:
    return np.concatenate([m[:3, 3], matrix_to_quat(m[:3, :3])])


def inverse(m) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = m[:3, :3].T
    out[:3, 3] = -m[:3, :3].T @ m[:3, 3]
    return out


def rotation_y(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def yaw_pitch_roll(r) -> tuple[float, float, float]:
    """Degrees, for r = Ry(yaw) Rx(pitch) Rz(roll)."""
    pitch = math.asin(max(-1.0, min(1.0, -r[1, 2])))
    return (math.degrees(math.atan2(r[0, 2], r[2, 2])), math.degrees(pitch),
            math.degrees(math.atan2(r[1, 0], r[1, 1])))


def wrap(angle):
    return (np.asarray(angle) + math.pi) % (2 * math.pi) - math.pi


def average_rotation(rotations: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted mean rotation (the principal eigenvector of the summed quaternion outer products)."""
    quats = np.array([matrix_to_quat(r) for r in rotations])
    accumulated = (quats * weights[:, None]).T @ quats
    return quat_to_matrix(np.linalg.eigh(accumulated)[1][:, -1])


def tukey(x: np.ndarray, c: float = 4.685) -> np.ndarray:
    u = np.clip(np.abs(x) / c, 0.0, 1.0)
    return (1 - u * u) ** 2


def interpolate_poses(p0: np.ndarray, p1: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Rows of [x, y, z, qw, qx, qy, qz]: positions lerped, quaternions nlerped along the shorter arc."""
    alpha = np.asarray(alpha)[..., None]
    q0, q1 = p0[..., 3:7], p1[..., 3:7]
    q1 = np.where(np.sum(q0 * q1, axis=-1, keepdims=True) < 0, -q1, q1)
    q = q0 + (q1 - q0) * alpha
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    return np.concatenate([p0[..., :3] + (p1[..., :3] - p0[..., :3]) * alpha, q], axis=-1)


# ---------------------------------------------------------------- headset samples and time

@dataclass
class HandSample:
    hand: int
    t: float
    sent: float
    received: float
    tracked: bool
    head_tracked: bool
    key_joints: bool
    joint_fraction: float
    pose: np.ndarray | None
    head_offset: np.ndarray
    fidelity: str | None = None


def parse_hands_line(line: dict, received: float, reference: str) -> list[HandSample]:
    """The hand samples in one JSON line of the headset's /hands stream (see HandPoseServer.swift)."""
    offset = np.array(line.get("head_offset") or [0.0, 0.0, 0.0], float)
    samples = []
    for index, name in enumerate(HANDS):
        hand = line.get(name)
        if not hand or "t" not in hand:
            continue
        confidence = hand.get("confidence") or {}
        joints = confidence.get("joints") or 0
        pose = hand.get(reference)
        samples.append(HandSample(
            hand=index, t=float(hand["t"]), sent=float(line.get("sent", hand["t"])), received=received,
            tracked=bool(hand.get("tracked")), head_tracked=bool(hand.get("head_tracked")),
            key_joints=bool(confidence.get("key_joints")),
            joint_fraction=(confidence.get("tracked_joints", 0) / joints) if joints else 0.0,
            pose=pose_to_matrix(np.array(pose, float)) if pose else None, head_offset=offset,
            fidelity=confidence.get("fidelity")))
    return samples


class ClockMapper:
    """Maps headset Unix time to PC time. The smallest (received - sent) over the last `span` seconds is the network
    latency floor plus the clock difference. Both clocks should be NTP-synced, but Windows resyncs rarely and its time
    service may not even run, so the measured difference is used, good to a few ms."""

    def __init__(self, span: float = 20.0, min_lines: int = 10):
        self.span, self.min_lines = span, min_lines
        self.samples: deque[tuple[float, float]] = deque()
        self.lock = threading.Lock()

    def add(self, sent: float, received: float):
        with self.lock:
            self.samples.append((received, received - sent))
            while self.samples and received - self.samples[0][0] > self.span:
                self.samples.popleft()

    @property
    def offset(self) -> float | None:
        with self.lock:
            if len(self.samples) < self.min_lines:
                return None
            return min(delay for _, delay in self.samples)


# ---------------------------------------------------------------- OpenVR samples

class PoseHistory:
    """Chronological ring buffer of OpenVR samples: HMD and both controllers in the standing universe, each a pose
    and an ok flag (connected, valid, tracking result Running_OK)."""
    HMD, LEFT, RIGHT = slice(0, 7), slice(8, 15), slice(16, 23)
    HMD_OK, LEFT_OK, RIGHT_OK = 7, 15, 23
    WIDTH = 24

    def __init__(self, seconds: float = 300.0, rate: float = 100.0):
        self.capacity = int(seconds * rate)
        self.times = np.zeros(self.capacity)
        self.rows = np.zeros((self.capacity, self.WIDTH))
        self.count = 0
        self.next = 0
        self.lock = threading.Lock()

    def append(self, t: float, row: np.ndarray):
        with self.lock:
            self.times[self.next] = t
            self.rows[self.next] = row
            self.next = (self.next + 1) % self.capacity
            self.count = min(self.count + 1, self.capacity)

    @property
    def latest(self) -> float | None:
        with self.lock:
            return self.times[(self.next - 1) % self.capacity] if self.count else None

    def window(self, start: float, end: float) -> tuple[np.ndarray, np.ndarray]:
        with self.lock:
            if self.count < self.capacity:
                times, rows = self.times[:self.count], self.rows[:self.count]
            else:
                times = np.concatenate([self.times[self.next:], self.times[:self.next]])
                rows = np.concatenate([self.rows[self.next:], self.rows[:self.next]])
            first, last = np.searchsorted(times, [start, end])
            return times[first:last + 1].copy(), rows[first:last + 1].copy()


def _speeds(times: np.ndarray, poses: np.ndarray, baseline: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Linear (m/s) and angular (deg/s) speed at each sample, over ~`baseline` s so Lighthouse jitter doesn't count."""
    n = len(times)
    linear, angular = np.zeros(n), np.zeros(n)
    if n < 3:
        return linear, angular
    step = max(1, int(round(baseline / max(np.median(np.diff(times)), 1e-3))))
    if n <= step:
        step = n - 1
    dt = np.maximum(times[step:] - times[:-step], 1e-6)
    lin = np.linalg.norm(poses[step:, :3] - poses[:-step, :3], axis=1) / dt
    dots = np.clip(np.abs(np.sum(poses[step:, 3:7] * poses[:-step, 3:7], axis=1)), 0.0, 1.0)
    ang = np.degrees(2 * np.arccos(dots)) / dt
    middle = step // 2
    linear[middle:middle + len(lin)] = lin
    angular[middle:middle + len(ang)] = ang
    linear[:middle], angular[:middle] = lin[0], ang[0]
    linear[middle + len(lin):], angular[middle + len(ang):] = lin[-1], ang[-1]
    return linear, angular


@dataclass
class Pair:
    hand: int
    t: float
    head: np.ndarray
    hand_in_head: np.ndarray
    controller: np.ndarray


class Pairer:
    """Pairs each hand sample with the OpenVR poses at its time and applies the per-sample gates. Returns
    (sample, pair or None, reasons) per sample."""

    def __init__(self, params: Params):
        self.params = params
        self.previous: dict[int, HandSample] = {}

    def pair(self, samples: list[HandSample], times: np.ndarray, rows: np.ndarray, clock_offset: float):
        p = self.params
        results = []
        speeds = {}
        if len(times) >= 3:
            for name, columns in (("head", PoseHistory.HMD), (0, PoseHistory.LEFT), (1, PoseHistory.RIGHT)):
                speeds[name] = _speeds(times, rows[:, columns])
        for sample in samples:
            reasons = []
            previous = self.previous.get(sample.hand)
            usable = sample.tracked and sample.head_tracked and sample.pose is not None
            if usable:
                self.previous[sample.hand] = sample
            else:
                results.append((sample, None, ["hand_not_tracked"]))
                continue
            if not sample.key_joints or sample.joint_fraction < p.min_joint_fraction:
                reasons.append("low_joint_confidence")
            if previous is not None and 0 < sample.t - previous.t <= 0.1:
                if np.linalg.norm(sample.pose[:3, 3] - previous.pose[:3, 3]) * 100 > p.hand_max_jump_cm:
                    reasons.append("hand_jitter")

            tp = sample.t + clock_offset
            k = int(np.searchsorted(times, tp))
            if k == 0 or k >= len(times) or times[0] > tp - p.still_span or times[-1] < tp + p.still_span:
                results.append((sample, None, reasons + ["no_openvr_data"]))
                continue
            if times[k] - times[k - 1] > p.max_openvr_gap:
                results.append((sample, None, reasons + ["openvr_gap"]))
                continue
            alpha = (tp - times[k - 1]) / (times[k] - times[k - 1])
            ok_column = PoseHistory.LEFT_OK if sample.hand == 0 else PoseHistory.RIGHT_OK
            columns = PoseHistory.LEFT if sample.hand == 0 else PoseHistory.RIGHT
            near = slice(int(np.searchsorted(times, tp - p.still_span)), int(np.searchsorted(times, tp + p.still_span)) + 1)
            if not rows[k - 1, PoseHistory.HMD_OK] or not rows[k, PoseHistory.HMD_OK]:
                reasons.append("hmd_not_ok")
            if not np.all(rows[near, ok_column]):
                reasons.append("controller_not_ok")
            head_linear, head_angular = speeds["head"]
            if head_linear[near].max() > p.head_max_speed or head_angular[near].max() > p.head_max_turn:
                reasons.append("head_moving")
            hand_linear, hand_angular = speeds[sample.hand]
            if hand_linear[near].max() > p.hand_max_speed or hand_angular[near].max() > p.hand_max_turn:
                reasons.append("hand_moving")
            if reasons:
                results.append((sample, None, reasons))
                continue
            head = pose_to_matrix(interpolate_poses(rows[k - 1, PoseHistory.HMD], rows[k, PoseHistory.HMD], alpha))
            controller = pose_to_matrix(interpolate_poses(rows[k - 1, columns], rows[k, columns], alpha))
            hand_in_head = sample.pose.copy()
            # ALVR reports the HMD at head_offset from the device anchor the hand poses are relative to.
            hand_in_head[:3, 3] -= sample.head_offset
            results.append((sample, Pair(sample.hand, tp, head, hand_in_head, controller), []))
        return results


# ---------------------------------------------------------------- baseline

def learn_baseline(pairs: list[Pair]) -> dict:
    """Rigid offset from the hand reference pose to the controller, for one hand: controller = hand * offset, both
    in the head frame."""
    offsets = np.stack([inverse(p.hand_in_head) @ inverse(p.head) @ p.controller for p in pairs])
    translations = offsets[:, :3, 3]
    weights = np.ones(len(pairs))
    center = np.median(translations, axis=0)
    rotation = average_rotation(offsets[:, :3, :3], weights)
    for _ in range(10):
        distance = np.linalg.norm(translations - center, axis=1)
        scale = max(np.median(distance) / 1.538, 0.002)
        angles = np.array([math.acos(max(-1.0, min(1.0, (np.trace(rotation.T @ r) - 1) / 2))) for r in offsets[:, :3, :3]])
        angle_scale = max(1.4826 * np.median(angles), math.radians(0.5))
        weights = tukey(distance / scale) * tukey(angles / angle_scale)
        if weights.sum() < 1e-9:
            weights = np.ones(len(pairs))
        center = weights @ translations / weights.sum()
        rotation = average_rotation(offsets[:, :3, :3], weights)
    distance = np.linalg.norm(translations - center, axis=1)
    angles = np.array([math.acos(max(-1.0, min(1.0, (np.trace(rotation.T @ r) - 1) / 2))) for r in offsets[:, :3, :3]])
    return {
        "translation": [round(float(v), 6) for v in center],
        "rotation": [round(float(v), 6) for v in matrix_to_quat(rotation)],
        "samples": len(pairs),
        "spread_cm": round(float(np.median(distance)) * 1.125 * 100, 3),
        "spread_deg": round(math.degrees(float(np.median(angles))) * 1.4826, 3),
    }


def baseline_matrix(entry: dict) -> np.ndarray:
    return pose_to_matrix(np.array(entry["translation"] + entry["rotation"], float))


# ---------------------------------------------------------------- drift fit

@dataclass
class Estimate:
    t: float
    samples: tuple[int, int]
    bins: int
    reasons: list
    fitted: bool = False
    # Correction C: x' = Ry(correction_yaw) x + correction_translation, mapping Lighthouse poses onto the hands'.
    correction_yaw: float = 0.0
    correction_translation: np.ndarray | None = None
    centroid: np.ndarray | None = None
    drift_vector_cm: np.ndarray | None = None
    drift_cm: float = 0.0
    yaw_deg: float = 0.0
    # Tilt isn't corrected, only reported: from positions (3D fit), and from orientations, which also carry the
    # baseline's rotation error.
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    pitch_ori_deg: float = 0.0
    roll_ori_deg: float = 0.0
    yaw_pos_deg: float = 0.0
    yaw_ori_deg: float = 0.0
    residual_cm: float = 0.0
    se_cm: float = 0.0
    se_deg: float = 0.0
    lr_cm: float = 0.0
    lr_yaw_deg: float = 0.0
    grip_cm: tuple = (0.0, 0.0)
    grip_deg: tuple = (0.0, 0.0)

    @property
    def passed(self) -> bool:
        return self.fitted and not self.reasons

    @property
    def data_limited(self) -> bool:
        return bool(self.reasons) and all(r.startswith(DATA_REASONS) for r in self.reasons)

    def over_threshold(self, params: Params) -> bool:
        return self.drift_cm >= params.threshold_cm or abs(self.yaw_deg) >= params.threshold_deg

    def summary(self) -> dict:
        out = {"t": round(self.t, 3), "passed": self.passed, "reasons": self.reasons,
               "samples": {"left": self.samples[0], "right": self.samples[1]}, "bins": self.bins}
        if self.fitted:
            out.update({
                "drift_cm": round(self.drift_cm, 3),
                "drift_vector_cm": [round(float(v), 3) for v in self.drift_vector_cm],
                "yaw_deg": round(self.yaw_deg, 3), "pitch_deg": round(self.pitch_deg, 3),
                "roll_deg": round(self.roll_deg, 3), "pitch_ori_deg": round(self.pitch_ori_deg, 3),
                "roll_ori_deg": round(self.roll_ori_deg, 3), "yaw_pos_deg": round(self.yaw_pos_deg, 3),
                "yaw_ori_deg": round(self.yaw_ori_deg, 3), "residual_cm": round(self.residual_cm, 3),
                "se_cm": round(self.se_cm, 3), "se_deg": round(self.se_deg, 3), "lr_cm": round(self.lr_cm, 3),
                "lr_yaw_deg": round(self.lr_yaw_deg, 3), "grip_cm": [round(v, 3) for v in self.grip_cm],
                "grip_deg": [round(v, 3) for v in self.grip_deg],
                "centroid": [round(float(v), 3) for v in self.centroid],
            })
        return out


def _circular_mean(angles: np.ndarray, weights: np.ndarray) -> float:
    return math.atan2(float(weights @ np.sin(angles)), float(weights @ np.cos(angles)))


def fit_drift(pairs: list[Pair], baselines: dict[int, np.ndarray], params: Params, now: float) -> Estimate:
    """Yaw + translation that maps the Lighthouse controllers onto where the hands put them, by robust weighted least
    squares over both hands. Positions carry the fit; each sample's controller-vs-hand yaw joins in with the much
    lower weight of hand-tracking orientations, which pins the yaw when the hands are close together."""
    p = params
    hands = np.array([pair.hand for pair in pairs], int)
    counts = (int(np.sum(hands == 0)), int(np.sum(hands == 1)))
    bins = len({(pair.hand, int(pair.t)) for pair in pairs})
    reasons = []
    if len(pairs) < p.min_samples:
        reasons.append(f"too few samples: {len(pairs)} < {p.min_samples}")
    for index, name in enumerate(HANDS):
        if counts[index] < p.min_hand_samples:
            reasons.append(f"too few {name}-hand samples: {counts[index]} < {p.min_hand_samples}")
    if bins < p.min_bins:
        reasons.append(f"too few seconds with samples: {bins} < {p.min_bins}")
    estimate = Estimate(t=now, samples=counts, bins=bins, reasons=reasons)
    if reasons or len(pairs) < 3:
        return estimate

    predicted = np.stack([pair.head @ pair.hand_in_head @ baselines[pair.hand] for pair in pairs])
    actual = np.stack([pair.controller for pair in pairs])
    P, A = predicted[:, :3, 3], actual[:, :3, 3]
    errors = predicted[:, :3, :3] @ np.transpose(actual[:, :3, :3], (0, 2, 1))
    phi = np.arctan2(errors[:, 0, 2], errors[:, 2, 2])
    sigma_p = p.position_sigma_cm / 100
    sigma_o = math.radians(p.orientation_sigma_deg)

    wp, wo = np.ones(len(pairs)), np.ones(len(pairs))
    theta, translation = 0.0, np.zeros(3)
    scale_p, scale_o = sigma_p, sigma_o
    for _ in range(30):
        a0, p0 = wp @ A / wp.sum(), wp @ P / wp.sum()
        Ac, Pc = A - a0, P - p0
        cc = float(np.sum(wp * (Pc[:, 0] * Ac[:, 0] + Pc[:, 2] * Ac[:, 2])))
        ss = float(np.sum(wp * (Pc[:, 0] * Ac[:, 2] - Pc[:, 2] * Ac[:, 0])))
        theta_pos = math.atan2(ss, cc)
        precision_pos = math.hypot(cc, ss) / max(scale_p, sigma_p) ** 2
        theta_ori = _circular_mean(phi, wo)
        precision_ori = wo.sum() / max(scale_o, sigma_o) ** 2
        new_theta = theta_pos + float(wrap(theta_ori - theta_pos)) * precision_ori / (precision_pos + precision_ori)
        rotation = rotation_y(new_theta)
        new_translation = p0 - rotation @ a0
        residuals = A @ rotation.T + new_translation - P
        distances = np.linalg.norm(residuals, axis=1)
        scale_p = max(float(np.median(distances)) / 1.538, 0.001)
        # Orientation outliers are judged against the orientations' own consensus: judged against the combined yaw,
        # which positions dominate, they'd be pulled toward it and hide a disagreement between the two.
        yaw_errors = wrap(phi - theta_ori)
        scale_o = max(1.4826 * float(np.median(np.abs(yaw_errors - np.median(yaw_errors)))), math.radians(0.1))
        wp, wo = tukey(distances / scale_p), tukey(yaw_errors / scale_o)
        if wp.sum() < 3:
            wp = np.ones(len(pairs))
        if wo.sum() < 3:
            wo = np.ones(len(pairs))
        done = abs(new_theta - theta) < 1e-7 and np.linalg.norm(new_translation - translation) < 1e-7
        theta, translation = new_theta, new_translation
        if done:
            break

    rotation = rotation_y(theta)
    centroid = wp @ A / wp.sum()
    shift = rotation @ centroid + translation - centroid
    estimate.fitted = True
    estimate.correction_yaw, estimate.correction_translation, estimate.centroid = theta, translation, centroid
    estimate.drift_vector_cm = -shift * 100
    estimate.drift_cm = float(np.linalg.norm(shift)) * 100
    estimate.yaw_deg = -math.degrees(theta)
    estimate.yaw_pos_deg = -math.degrees(theta_pos)
    estimate.yaw_ori_deg = -math.degrees(theta_ori)

    a0, p0 = wp @ A / wp.sum(), wp @ P / wp.sum()
    u, _, vt = np.linalg.svd(((P - p0) * wp[:, None]).T @ (A - a0))
    kabsch = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
    _, estimate.pitch_deg, estimate.roll_deg = yaw_pitch_roll(kabsch.T)
    _, estimate.pitch_ori_deg, estimate.roll_ori_deg = yaw_pitch_roll(average_rotation(errors, wo).T)

    residuals = A @ rotation.T + translation - P
    distances = np.linalg.norm(residuals, axis=1)
    estimate.residual_cm = float(np.median(distances)) * 1.125 * 100
    # Residuals and rotation errors left after the correction, in each predicted controller's own frame.
    local_residuals = np.einsum("nji,nj->ni", predicted[:, :3, :3], residuals)
    local_rotations = np.transpose(predicted[:, :3, :3], (0, 2, 1)) @ rotation @ actual[:, :3, :3]
    hand_residuals, hand_yaws, grip_cm, grip_deg = [], [], [], []
    for index in range(2):
        mask = hands == index
        weights = wp[mask] if wp[mask].sum() > 0 else np.ones(mask.sum())
        hand_residuals.append(weights @ residuals[mask] / weights.sum())
        grip_cm.append(float(np.linalg.norm(weights @ local_residuals[mask] / weights.sum())) * 100)
        weights = wo[mask] if wo[mask].sum() > 0 else np.ones(mask.sum())
        hand_yaws.append(_circular_mean(phi[mask], weights))
        mean = average_rotation(local_rotations[mask], weights)
        grip_deg.append(math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(mean) - 1) / 2)))))
    estimate.lr_cm = float(np.linalg.norm(hand_residuals[0] - hand_residuals[1])) * 100
    estimate.lr_yaw_deg = abs(math.degrees(float(wrap(hand_yaws[0] - hand_yaws[1]))))
    estimate.grip_cm, estimate.grip_deg = tuple(grip_cm), tuple(grip_deg)

    independent = bins / len(pairs)
    scale_p = max(float(np.median(distances)) / 1.538, 0.001)
    estimate.se_cm = scale_p * math.sqrt(3 / bins) * 100
    a0 = wp @ A / wp.sum()
    Ac = A - a0
    spread = float(np.sum(wp * (Ac[:, 0] ** 2 + Ac[:, 2] ** 2)))
    se_pos = 1 / math.sqrt(max(spread / scale_p ** 2 * independent, 1e-12))
    se_ori = 1 / math.sqrt(max(wo.sum() / scale_o ** 2 * independent, 1e-12))
    estimate.se_deg = math.degrees(1 / math.sqrt(1 / se_pos ** 2 + 1 / se_ori ** 2))

    split = abs(estimate.yaw_pos_deg - estimate.yaw_ori_deg)
    split_limit = max(p.agree_deg, 3 * math.degrees(math.hypot(se_pos, se_ori)))
    if estimate.residual_cm > p.max_residual_cm:
        reasons.append(f"residual spread: {estimate.residual_cm:.2f} cm > {p.max_residual_cm} cm")
    if estimate.lr_cm > p.agree_cm:
        reasons.append(f"left and right hands disagree: {estimate.lr_cm:.2f} cm")
    for index, name in enumerate(HANDS):
        if estimate.grip_cm[index] > p.grip_cm:
            reasons.append(f"controller moved in the {name} hand: {estimate.grip_cm[index]:.2f} cm")
        if estimate.grip_deg[index] > p.grip_deg:
            reasons.append(f"controller turned in the {name} hand: {estimate.grip_deg[index]:.1f} deg")
    if estimate.lr_yaw_deg > p.lr_yaw_deg:
        reasons.append(f"left and right controller yaw disagree: {estimate.lr_yaw_deg:.2f} deg")
    if split > split_limit:
        reasons.append(f"yaw from positions and orientations disagree: {estimate.yaw_pos_deg:.2f} vs "
                       f"{estimate.yaw_ori_deg:.2f} deg")
    if estimate.se_cm > p.max_se_cm or estimate.se_deg > p.max_se_deg:
        reasons.append(f"uncertain: +-{estimate.se_cm:.2f} cm, +-{estimate.se_deg:.2f} deg")
    return estimate


def agree(estimates: list[Estimate], params: Params) -> bool:
    vectors = np.array([e.drift_vector_cm for e in estimates])
    yaws = np.array([e.yaw_deg for e in estimates])
    return (np.linalg.norm(vectors - vectors.mean(axis=0), axis=1).max() <= params.confirm_cm
            and np.abs(yaws - yaws.mean()).max() <= params.confirm_deg)


def correction(estimate: Estimate, params: Params) -> tuple[list, list, float, float]:
    """The correction to send: the fitted C scaled by the gain and capped, as (rotation [qw, qx, qy, qz],
    translation [x, y, z], centroid shift in cm, yaw in degrees). The caps hold for the shift at the controllers and
    for the translation as sent, which also carries the yaw's lever arm from the universe origin and is what Space
    Calibrator checks; a correction past them is scaled down as a whole and finished in later rounds."""
    centroid = estimate.centroid
    full_shift = (rotation_y(estimate.correction_yaw) @ centroid + estimate.correction_translation - centroid)
    full_theta = estimate.correction_yaw
    # Just inside the caps, so rounding the sent values can't push them over.
    max_translation = params.max_correction_cm / 100 - 1e-5
    max_theta = math.radians(params.max_correction_deg) - 1e-6

    def scaled(s: float):
        theta = full_theta * s
        shift = full_shift * s
        return theta, shift, centroid + shift - rotation_y(theta) @ centroid

    scale = params.gain
    if np.linalg.norm(full_shift) * scale > max_translation:
        scale = max_translation / np.linalg.norm(full_shift)
    if abs(full_theta) * scale > max_theta:
        scale = max_theta / abs(full_theta)
    if np.linalg.norm(scaled(scale)[2]) > max_translation:
        low, high = 0.0, scale
        for _ in range(50):
            middle = (low + high) / 2
            low, high = (middle, high) if np.linalg.norm(scaled(middle)[2]) <= max_translation else (low, middle)
        scale = low
    theta, shift, translation = scaled(scale)
    rotation = [math.cos(theta / 2), 0.0, math.sin(theta / 2), 0.0]
    return ([round(v, 9) for v in rotation], [round(float(v), 6) for v in translation],
            float(np.linalg.norm(shift)) * 100, math.degrees(theta))


def apply_correction(rotation, translation, pose: np.ndarray) -> np.ndarray:
    delta = np.eye(4)
    delta[:3, :3] = quat_to_matrix(rotation)
    delta[:3, 3] = translation
    return delta @ pose


def dumps(obj) -> str:
    return json.dumps(obj, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
