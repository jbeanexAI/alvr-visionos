# /// script
# requires-python = ">=3.10"
# dependencies = ["mediapipe==0.10.35", "numpy", "zeroconf>=0.130", "sounddevice"]
# ///
"""Desktop face tracker for the ALVR visionOS client.

With "Analyze Face on Desktop" on, the headset streams its Persona camera frames (GET /stream.mjpg, port 9960).
This estimates Apple's 52 ARKit blendshapes from each frame with MediaPipe Face Landmarker and sends them, with eye
gaze, to VRCFaceTracking's ALVR module (UDP 127.0.0.1:41463). Turn ALVR's own "Eye and face tracking" output off so
the two don't fight over the module.

  python desktop_face.py [--headset IP] [--show]

The neutral face is calibrated from the first ~2 s of tracking and saved to calibration.json; hold a relaxed face
when the tracker starts. After that, each shape's rest and peak are learned while tracking and saved to
autorange.json, so expressions reach full strength without hand-set gains. Frames are turned so the face is upright
however the head is tilted (tuning["upright"]); frames where the face is turned far from the camera hold the last
expression instead (tuning["hold"]), and which eye is closing comes from the eyelid gaps (tuning["wink"]). F and V,
which the Persona's soft lower face never shows, are heard on the headset mic instead (tuning["voice"]). Console
keys: c = recalibrate, q = quit.
GET /state.json and POST /recalibrate on the status port (9962) do the same remotely.
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import re
import socket
import statistics
import struct
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

HERE = Path(__file__).resolve().parent
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
HEADSET_PORT = 9960
VRCFT_ADDRESS = ("127.0.0.1", 0xA1F7)
BLANK = np.zeros((64, 64, 3), np.uint8)

# Order of the "FacePico" block in VRCFT-ALVR (PicoFaceTracking.cs). The module reads 72 floats: these 52 plus 20
# visemes, which are sent as zeros.
PICO_ORDER = [
    "eyeLookDownLeft", "noseSneerLeft", "eyeLookInLeft", "browInnerUp", "browDownRight", "mouthClose",
    "mouthLowerDownRight", "jawOpen", "mouthUpperUpRight", "mouthShrugUpper", "mouthFunnel", "eyeLookInRight",
    "eyeLookDownRight", "noseSneerRight", "mouthRollUpper", "jawRight", "browDownLeft", "mouthShrugLower",
    "mouthRollLower", "mouthSmileLeft", "mouthPressLeft", "mouthSmileRight", "mouthPressRight", "mouthDimpleRight",
    "mouthLeft", "jawForward", "eyeSquintLeft", "mouthFrownLeft", "eyeBlinkLeft", "cheekSquintLeft",
    "browOuterUpLeft", "eyeLookUpLeft", "jawLeft", "mouthStretchLeft", "mouthPucker", "eyeLookUpRight",
    "browOuterUpRight", "cheekSquintRight", "eyeBlinkRight", "mouthUpperUpLeft", "mouthFrownRight", "eyeSquintRight",
    "mouthStretchRight", "cheekPuff", "eyeLookOutLeft", "eyeLookOutRight", "eyeWideRight", "eyeWideLeft",
    "mouthRight", "mouthDimpleLeft", "mouthLowerDownLeft", "tongueOut",
]
PICO_VISEME_COUNT = 20
# Each eye's outer corner, inner corner, and upper/lower lid landmark pairs in MediaPipe's face mesh.
EYELIDS = {
    "Left": (263, 362, ((387, 373), (386, 374), (385, 380))),
    "Right": (33, 133, ((160, 144), (159, 145), (158, 153))),
}
# Learned like the blendshapes but not sent: 1 - (lid gap / eye width) / 0.3, about 0 open and 1 shut.
EYE_CLOSURES = ["eyeClosureLeft", "eyeClosureRight"]

DEFAULT_TUNING = {
    # Output = clamp((raw - neutral) / (1 - neutral) * gain). MediaPipe rarely drives blinks past ~0.8.
    "gain": {"eyeBlinkLeft": 1.25, "eyeBlinkRight": 1.25},
    # One Euro filter per group: min_cutoff (Hz) sets steady-state smoothing, beta how fast it opens up on motion,
    # d_cutoff (Hz, default 1) how quickly the speed estimate behind beta follows.
    "smoothing": {
        "eyelids": {"min_cutoff": 4.0, "beta": 0.5},
        "gaze": {"min_cutoff": 2.0, "beta": 0.3},
        "brows": {"min_cutoff": 1.5, "beta": 0.1},
        # MediaPipe's mouth values on a Persona jitter only ~0.003 per frame, while speech moves the jaw at 3-7 Hz:
        # 2.5 Hz smoothing kept 58% of that movement a frame late, this keeps ~89% with no added delay.
        "mouth": {"min_cutoff": 10.0, "beta": 2.0, "d_cutoff": 5.0},
    },
    # Gaze angle at a blendshape value of 1.0.
    "gaze_max_deg": {"horizontal": 30.0, "vertical": 25.0},
    # Per-avatar gaze gains for avatars whose eyes move too little, in avatar_gaze.json next to this script
    # ({"avtr_...": {"horizontal": 1.5, "up": 2.5, "down": 1.3, "lock_deg": 60}}, set with POST /avatar-gaze; see
    # AvatarGaze for the hard-look curve). Other avatars get the angles above unchanged. Results are capped at max_deg.
    "avatar_gaze": {"enabled": True, "max_deg": 60.0},
    "calibration_seconds": 2.0,
    # Learned per-person ranges (AutoRange). "gain" above only applies to shapes without a learned range yet.
    "auto": {
        "enabled": True,
        "sample_hz": 10.0,
        "rest_seconds": 120.0,
        "rest_percentile": 45.0,
        # A relaxed Persona's chin raise reads well above zero (0.1-0.45, drifting over a session) but drops to 0 while
        # smiling or talking, so the usual percentile lands below the idle face and a neutral face shows a frown.
        "rest_percentile_by_shape": {"mouthShrugLower": 70.0},
        # The learned rest never rises more than this above the calibrated neutral, so a held expression (eyes shut
        # while sleeping, a long smile) doesn't become the new rest and fade out. Resting eyelids alone drift ~0.2
        # (fatigue, looking down), and shut eyes read ~0.8.
        "max_rest_rise": 0.3,
        "peak_seconds": 600.0,
        # The peak is the sample at this top fraction, so single-frame glitches don't set it.
        "peak_top_fraction": 0.002,
        # A saved peak relaxes toward newer, lower ones with this time constant.
        "peak_decay_seconds": 1800.0,
        # Shapes that never move more than this above rest keep the fixed gains, so noise isn't stretched.
        "min_range": 0.12,
        "save_seconds": 30.0,
    },
    # target <- weight * source, applied after scaling: MediaPipe reads a Persona's frown mostly as a chin raise.
    "blend": {"mouthFrownLeft": {"mouthShrugLower": 0.8}, "mouthFrownRight": {"mouthShrugLower": 0.8}},
    # A source passes through (x - deadzone) / (1 - deadzone) before blending. A relaxed chin raise wanders around its
    # rest, more as the head pitches up or down, and a hard frown reads ~0.8.
    "blend_deadzone": {"mouthShrugLower": 0.3},
    # Speech opens the jaw only ~0.2-0.45 of a wide-open mouth, which barely parts many avatars' lips. After scaling,
    # x -> ((x - deadzone) / (1 - deadzone)) ** gamma lifts small openings (0.2 -> 0.36, 0.45 -> 0.61) and keeps 0
    # and 1; the deadzone keeps a resting mouth shut.
    "curve": {"jawOpen": {"deadzone": 0.02, "gamma": 0.6}},
    # The Persona camera stays level with gravity, so tilting the head rotates the face in the image (and looking
    # steeply down turns it upside down), and MediaPipe misfits a face rotated much past ~30 degrees. Each frame is
    # turned by the face's roll from the last frame, once that's past min_deg, so MediaPipe sees it upright. After
    # reacquire_after frames without a face, the turn tries one reacquire_deg roll per frame.
    "upright": {"enabled": True, "min_deg": 8.0, "reacquire_after": 6,
                "reacquire_deg": [0.0, 90.0, -90.0, 180.0, 45.0, -45.0, 135.0, -135.0]},
    # Frames MediaPipe still misfits hold the last expression, relax to neutral after freeze_seconds, and are kept out
    # of calibration: a face still tilted after the upright turn (a roll faster than it can follow) or turned far
    # from the camera. The hold lasts settle_seconds past the last unreadable frame: after a misfit, MediaPipe's
    # tracking misreads ~4 more frames.
    "hold": {"max_tilt_deg": 30.0, "max_yaw_deg": 45.0, "max_pitch_deg": 45.0, "freeze_seconds": 3.0,
             "settle_seconds": 0.3},
    # MediaPipe's blink pair bleeds a wink into the open eye (a Persona's clean right wink reads 0.3 / 0.5), while
    # the eyelid gaps separate it (0.15 / 0.05 lid ratio). The blink level stays the pair's mean; gain times the
    # learned eyelid closure difference decides which eye closes. Full effect within full_yaw_deg, gone fade_deg
    # later: the far eye's lid gap is unreliable on a turned head.
    "wink": {"enabled": True, "gain": 2.0, "full_yaw_deg": 15.0, "fade_deg": 10.0},
    # F and V heard on the headset mic (see VoiceFrication), since the Persona's lower face is too soft for the camera
    # to show lip on teeth. Thresholds fit a voice recorded through ALVR's mic: held F scores ~0.35 flatness and ~0.3 of
    # its 1-12 kHz energy above 8 kHz; S keeps ~0.9 in 4-8 kHz and SH ~0.9 in 2-3.5 kHz. A detection tucks the lower
    # lip to lower_lip and lifts the upper one to upper_lip, then fades over release_ms; a jaw open past max_jaw (a
    # vowel, which the camera shows later than the mic hears) is left alone. Speech F/V last ~80-200 ms, so hiss past
    # max_ms (a breath, a laugh, a fan) is let go.
    "voice": {"enabled": True, "device": "Line 1 (Virtual Audio Cable)", "hostapi": "Windows WASAPI",
              "min_db": -70.0, "fric_db": -80.0, "flatness": 0.22, "top_share": 0.10, "s_share_max": 0.60,
              "sh_share_max": 0.45, "min_frames": 3, "max_ms": 400.0, "release_ms": 80.0,
              "lower_lip": 0.75, "upper_lip": 0.25, "max_jaw": 0.6},
}


def shape_group(name: str) -> str:
    if name.startswith("eyeLook"):
        return "gaze"
    if name.startswith(("eyeBlink", "eyeSquint", "eyeWide", "eyeClosure")):
        return "eyelids"
    if name.startswith("brow"):
        return "brows"
    return "mouth"


class OneEuro:
    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: float, t: float) -> float:
        if self.t is None or t <= self.t:
            self.x, self.dx, self.t = x, 0.0, t
            return x
        dt = t - self.t
        dx = (x - self.x) / dt
        self.dx += self._alpha(self.d_cutoff, dt) * (dx - self.dx)
        cutoff = self.min_cutoff + self.beta * abs(self.dx)
        self.x += self._alpha(cutoff, dt) * (x - self.x)
        self.t = t
        return self.x


# ---------------------------------------------------------------- headset stream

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
        ServiceBrowser(zc, "_alvrface._tcp.local.", Listener())
        deadline = time.time() + timeout
        while not found and time.time() < deadline:
            time.sleep(0.1)
    finally:
        zc.close()
    return found[0] if found else None


class FrameReader(threading.Thread):
    """Reads the MJPEG stream and keeps only the newest frame, so a slow consumer never adds latency."""

    def __init__(self, headset: str | None, fps: int, max_width: int, quality: float):
        super().__init__(daemon=True)
        self.headset, self.fps, self.max_width, self.quality = headset, fps, max_width, quality
        self.cond = threading.Condition()
        self.frame: tuple[bytes, int, float | None, float] | None = None
        self.connected_to: str | None = None
        self.received = 0
        self.stop = False

    def latest(self, after_index: int, timeout: float):
        with self.cond:
            self.cond.wait_for(lambda: self.frame is not None and self.frame[1] != after_index, timeout)
            return self.frame if self.frame and self.frame[1] != after_index else None

    def run(self):
        backoff = 1.0
        while not self.stop:
            target = self.headset or os.environ.get("ALVR_FACE_HEADSET") or discover_headset()
            if not target:
                print("Waiting for the headset (Bonjour _alvrface._tcp); is 'Analyze Face on Desktop' on?", flush=True)
                time.sleep(backoff)
                backoff = min(backoff * 2, 10.0)
                continue
            host, _, port = target.partition(":")
            try:
                self._read_stream(host, int(port or HEADSET_PORT))
                backoff = 1.0
            except (OSError, http.client.HTTPException, ValueError) as error:
                print(f"Stream from {target} ended: {error}", flush=True)
            self.connected_to = None
            time.sleep(backoff)
            backoff = min(backoff * 2, 10.0)

    def _read_stream(self, host: str, port: int):
        connection = http.client.HTTPConnection(host, port, timeout=5)
        connection.request("GET", f"/stream.mjpg?fps={self.fps}&maxw={self.max_width}&quality={self.quality}")
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}: {response.read(200)!r}")
        self.connected_to = f"{host}:{port}"
        print(f"Streaming from {self.connected_to}", flush=True)
        stream = response.fp
        while not self.stop:
            line = stream.readline()
            if not line:
                raise ValueError("stream closed")
            if not line.startswith(b"--alvrfaceframe"):
                continue
            headers = {}
            while True:
                header = stream.readline().strip()
                if not header:
                    break
                name, _, value = header.decode("latin-1").partition(":")
                headers[name.strip().lower()] = value.strip()
            data = stream.read(int(headers["content-length"]))
            stream.readline()
            capture_time = float(headers["x-unix-time"]) if "x-unix-time" in headers else None
            with self.cond:
                self.frame = (data, int(headers.get("x-frame-index", self.received)), capture_time, time.time())
                self.received += 1
                self.cond.notify_all()


# ---------------------------------------------------------------- tracking

class Calibration:
    def __init__(self, path: Path, seconds: float):
        self.path, self.seconds = path, seconds
        self.neutral: dict[str, float] = {}
        self.samples: dict[str, list[float]] = {}
        self.collect_until: float | None = None
        if path.exists():
            self.neutral = json.loads(path.read_text()).get("neutral", {})
            print(f"Loaded neutral calibration from {path.name}", flush=True)

    @property
    def collecting(self) -> bool:
        return self.collect_until is not None

    def start(self):
        self.samples = {}
        self.collect_until = time.time() + self.seconds
        print(f"Calibrating: hold a relaxed, neutral face for {self.seconds:.0f} s", flush=True)

    def add(self, raw: dict[str, float]) -> bool:
        """Collects one frame; returns True when this frame finished the calibration."""
        for name, value in raw.items():
            self.samples.setdefault(name, []).append(value)
        if time.time() < self.collect_until:
            return False
        self.neutral = {name: statistics.median(values) for name, values in self.samples.items()}
        self.collect_until = None
        self.path.write_text(json.dumps({"neutral": self.neutral, "saved": time.time()}, indent=1))
        print("Calibration saved", flush=True)
        return True

    def apply(self, name: str, value: float, gain: float) -> float:
        base = min(self.neutral.get(name, 0.0), 0.95)
        return min(max((value - base) / (1.0 - base) * gain, 0.0), 1.0)


class AutoRange:
    """Learns each shape's resting value and reachable peak while tracking, so every shape spans 0..1 without hand-set
    gains. The face is mostly at rest, so a low percentile of recent frames is the rest (gaze uses the median, as its
    center); the peak is a near-maximum that is saved between sessions and only relaxes slowly, so expressions made
    rarely stay calibrated."""

    def __init__(self, names: list[str], config: dict, saved: dict, neutral: dict[str, float]):
        self.names, self.config = names, config
        self.neutral = dict(neutral)
        self.period = 1.0 / config["sample_hz"]
        self.capacity = int(config["peak_seconds"] * config["sample_hz"])
        self.rest_count = int(config["rest_seconds"] * config["sample_hz"])
        self.history = np.zeros((self.capacity, len(names)), np.float32)
        self.filled = self.next_row = 0
        self.last_sample = self.last_update = 0.0
        self.rest: dict[str, float] = dict(saved.get("rest", {}))
        self.peak: dict[str, float] = dict(saved.get("peak", {}))

    def add(self, raw: dict[str, float], now: float):
        if now - self.last_sample < self.period:
            return
        self.last_sample = now
        self.history[self.next_row] = [raw.get(name, 0.0) for name in self.names]
        self.next_row = (self.next_row + 1) % self.capacity
        self.filled = min(self.filled + 1, self.capacity)
        if now - self.last_update >= 1.0:
            self.update(now - self.last_update if self.last_update else 0.0)
            self.last_update = now

    def recent(self, count: int) -> np.ndarray:
        count = min(count, self.filled)
        return self.history[(self.next_row - count + np.arange(count)) % self.capacity]

    def update(self, elapsed: float):
        if self.filled < 100:
            return
        recent = self.recent(self.rest_count)
        rests = np.percentile(recent, self.config["rest_percentile"], axis=0)
        for name, percentile in self.config.get("rest_percentile_by_shape", {}).items():
            if name in self.names:
                i = self.names.index(name)
                rests[i] = np.percentile(recent[:, i], percentile)
        centers = np.median(recent, axis=0)
        window = self.recent(self.capacity)
        k = max(3, int(len(window) * self.config["peak_top_fraction"]))
        peaks = np.partition(window, len(window) - k, axis=0)[len(window) - k]
        relax = 1.0 - math.exp(-elapsed / self.config["peak_decay_seconds"])
        for i, name in enumerate(self.names):
            rest = float(centers[i] if shape_group(name) == "gaze" else rests[i])
            if name in self.neutral:
                rest = min(rest, self.neutral[name] + self.config["max_rest_rise"])
            self.rest[name] = rest
            old, new = self.peak.get(name), float(peaks[i])
            self.peak[name] = new if old is None or new >= old else old + (new - old) * relax

    def apply(self, name: str, value: float, gain: float, fallback: float) -> float:
        rest = self.rest.get(name)
        if rest is None:
            return fallback
        span = self.peak.get(name, 0.0) - rest
        if shape_group(name) == "gaze" or span < self.config["min_range"]:
            base = min(rest, 0.95)
            return min(max((value - base) / (1.0 - base) * gain, 0.0), 1.0)
        return min(max((value - rest) / span, 0.0), 1.0)

    def reset_rest(self, neutral: dict[str, float]):
        """After a manual recalibration, start from the new neutral and drop the frames that would pull it back."""
        self.neutral = dict(neutral)
        self.rest.update(neutral)
        self.filled = self.next_row = 0

    def snapshot(self) -> dict:
        # Copies: the status server serializes this on its own thread while update() may still be adding keys.
        return {"rest": dict(self.rest), "peak": dict(self.peak)}


def head_pose(result, width: int, height: int) -> dict[str, float]:
    """tilt: direction from the eyes to the mouth in the image (0 upright, +-90 sideways, 180 upside down).
    pitch and yaw: the head's rotation relative to the camera, from the facial transformation matrix."""
    lm = result.face_landmarks[0]
    eyes = ((lm[33].x + lm[263].x) / 2 * width, (lm[33].y + lm[263].y) / 2 * height)
    mouth = ((lm[13].x + lm[14].x) / 2 * width, (lm[13].y + lm[14].y) / 2 * height)
    pose = {"tilt": math.degrees(math.atan2(mouth[0] - eyes[0], mouth[1] - eyes[1])), "pitch": 0.0, "yaw": 0.0}
    if result.facial_transformation_matrixes:
        rotation = np.asarray(result.facial_transformation_matrixes[0])[:3, :3]
        rotation = rotation / np.linalg.norm(rotation[:, 0])
        pose["pitch"] = math.degrees(math.atan2(-rotation[1, 2], rotation[2, 2]))
        pose["yaw"] = math.degrees(math.asin(min(max(rotation[0, 2], -1.0), 1.0)))
    return pose


def rotate_image(image: np.ndarray, degrees: float) -> np.ndarray:
    """Counterclockwise as seen (cv2's convention), centered on a square as wide as the image's diagonal, so every
    angle keeps every pixel and the face's position doesn't jump when the turn starts or stops."""
    height, width = image.shape[:2]
    side = int(math.ceil(math.hypot(width, height)))
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), degrees, 1.0)
    matrix[0, 2] += (side - width) / 2
    matrix[1, 2] += (side - height) / 2
    return cv2.warpAffine(image, matrix, (side, side), flags=cv2.INTER_LINEAR)


def wrap_degrees(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def eye_closures(landmarks, width: int, height: int) -> dict[str, float]:
    """Per-eye closure from the eyelid gap relative to the eye's width (that ratio is ~0.29 open, ~0.02 shut)."""
    def point(index: int) -> np.ndarray:
        return np.array((landmarks[index].x * width, landmarks[index].y * height))

    closures = {}
    for side, (outer, inner, lids) in EYELIDS.items():
        gap = np.mean([np.linalg.norm(point(upper) - point(lower)) for upper, lower in lids])
        closures["eyeClosure" + side] = float(1.0 - gap / np.linalg.norm(point(outer) - point(inner)) / 0.3)
    return closures


class AvatarGaze:
    """The local player's current VRChat avatar, followed from VRChat's newest log (VRChat writes "Saving Avatar Data"
    and "Loading Avatar Data:avtr_..." only for the local player's avatar), and the gaze gains saved for it."""

    PATTERN = re.compile(rb"(?:Saving|Loading) Avatar Data:(avtr_[0-9a-f-]{36})")
    # lock_deg > 0 bends the horizontal response into a curve that keeps "horizontal" as its slope near the center
    # and reaches lock_deg at a hard look to the side (an eye-look reading of lock_at).
    NEUTRAL = {"horizontal": 1.0, "up": 1.0, "down": 1.0, "lock_deg": 0.0, "lock_at": 0.9}
    LIMITS = {"horizontal": (0.2, 4.0), "up": (0.2, 4.0), "down": (0.2, 4.0), "lock_deg": (0.0, 90.0),
              "lock_at": (0.3, 1.0)}

    def __init__(self, log_dir: Path, profiles_path: Path):
        self.log_dir, self.profiles_path = log_dir, profiles_path
        self.profiles: dict[str, dict[str, float]] = (
            json.loads(profiles_path.read_text()) if profiles_path.exists() else {})
        self.avatar: str | None = None
        self.path: Path | None = None
        self.offset = 0
        threading.Thread(target=self._run, daemon=True).start()

    def gains(self) -> dict[str, float]:
        return {**self.NEUTRAL, **self.profiles.get(self.avatar or "", {})}

    def set_gains(self, avatar: str, gains: dict[str, float]):
        self.profiles[avatar] = {**self.NEUTRAL, **self.profiles.get(avatar, {}), **gains}
        self.profiles_path.write_text(json.dumps(self.profiles, indent=1))

    def _run(self):
        while True:
            try:
                self._poll()
            except OSError:
                pass
            time.sleep(2.0)

    def _poll(self):
        logs = sorted(self.log_dir.glob("output_log_*.txt"), key=lambda p: p.stat().st_mtime)
        if not logs:
            return
        newest = logs[-1]
        size = newest.stat().st_size
        if newest != self.path or size < self.offset:
            # A new log (VRChat restarted): the avatar it loads is written near the start.
            self.path, self.offset = newest, 0
        if size == self.offset:
            return
        with open(newest, "rb") as f:
            f.seek(self.offset)
            data = f.read(size - self.offset)
        # Only up to the last full line, so an ID being written isn't cut in half.
        complete = data[:data.rfind(b"\n") + 1]
        self.offset += len(complete)
        found = self.PATTERN.findall(complete)
        if found:
            self.avatar = found[-1].decode()


def gaze_quaternion(yaw_right: float, pitch_up: float) -> list[float]:
    """Head-relative eye rotation (x, y, z, w) in OpenXR axes; VRCFT-ALVR turns it back into (yaw, pitch)."""
    sy, cy = math.sin(-yaw_right / 2), math.cos(-yaw_right / 2)
    sx, cx = math.sin(pitch_up / 2), math.cos(pitch_up / 2)
    return [cy * sx, sy * cx, -sy * sx, cy * cx]


class VoiceFrication:
    """F/V detector on the headset mic, as ALVR plays it into the Virtual Audio Cable (shared WASAPI, so VRChat keeps
    listening): a quiet, flat hiss spread up to 12 kHz, unlike S (4-8 kHz) or SH (2-3.5 kHz). maintain() keeps the mic
    open; take() returns the strongest detection since the last call, 0-1, so an F between two camera frames still
    shows."""

    RATE, WIN, HOP = 48000, 1200, 480  # 25 ms frames every 10 ms

    def __init__(self, settings: dict):
        self.settings = settings
        self.window = np.hanning(self.WIN).astype(np.float32)
        freqs = np.fft.rfftfreq(self.WIN, 1 / self.RATE)
        self.mid = (freqs >= 1000) & (freqs < 12000)
        self.top = (freqs >= 8000) & (freqs < 12000)
        self.s_band = (freqs >= 4000) & (freqs < 8000)
        self.sh_band = (freqs >= 2000) & (freqs < 3500)
        self.samples = np.zeros(self.WIN, np.float32)
        self.run = 0
        self.envelope = self.peak = 0.0
        self.detections = 0
        self.stream = None
        self.next_try = 0.0
        self.error: str | None = None
        self.lock = threading.Lock()

    @property
    def listening(self) -> bool:
        return self.stream is not None and self.stream.active

    def maintain(self):
        """Opens the mic, or reopens it every 30 s while it's gone (a device that goes away stops the callbacks without
        raising). Call from the main thread: with mediapipe loaded, PortAudio's WASAPI streams fail to start from any
        other thread."""
        if self.listening or time.time() < self.next_try:
            return
        self.next_try = time.time() + 30
        try:
            import sounddevice as sd
            if self.stream is not None:
                self.stream.close()
                self.stream = None
            device = next(i for i, d in enumerate(sd.query_devices())
                          if d["max_input_channels"] > 0 and d["name"] == self.settings["device"]
                          and sd.query_hostapis(d["hostapi"])["name"] == self.settings["hostapi"])
            stream = sd.InputStream(device=device, channels=2, samplerate=self.RATE, dtype="float32",
                                    blocksize=self.HOP, callback=lambda data, *_: self.feed(data[:, 0]))
            stream.start()
            self.stream, self.error = stream, None
            print(f"Listening for F/V on {self.settings['device']}", flush=True)
            return
        except StopIteration:
            error = f"no {self.settings['hostapi']} input named {self.settings['device']}"
        except Exception as e:  # sounddevice missing, or the device can't be opened
            error = repr(e)
        if error != self.error:
            print(f"F/V detection off: {error}; retrying every 30 s", flush=True)
        self.error = error

    def feed(self, mono: np.ndarray):
        self.samples = np.concatenate([self.samples[len(mono):], mono])[-self.WIN:]
        min_frames = self.settings["min_frames"]
        max_frames = self.settings["max_ms"] / 1000 * self.RATE / len(mono)
        self.run = self.run + 1 if self.frication(self.samples) else 0
        if min_frames <= self.run <= max_frames:
            if self.run == min_frames:
                self.detections += 1
            self.envelope = 1.0
        else:
            self.envelope *= math.exp(-len(mono) / self.RATE / (self.settings["release_ms"] / 1000))
        with self.lock:
            self.peak = max(self.peak, self.envelope)

    def frication(self, frame: np.ndarray) -> bool:
        s = self.settings
        if 10 * math.log10(float(np.mean(frame ** 2)) + 1e-12) < s["min_db"]:
            return False
        spec = np.abs(np.fft.rfft(frame * self.window)) ** 2 + 1e-12
        mid = spec[self.mid]
        total = float(mid.sum())
        if 10 * math.log10(total / self.WIN + 1e-20) < s["fric_db"]:
            return False
        flatness = math.exp(float(np.mean(np.log(mid)))) / float(np.mean(mid))
        return (flatness >= s["flatness"] and spec[self.top].sum() / total >= s["top_share"]
                and spec[self.s_band].sum() / total <= s["s_share_max"]
                and spec[self.sh_band].sum() / total <= s["sh_share_max"])

    def take(self) -> float:
        with self.lock:
            peak, self.peak = self.peak, self.envelope
        return peak

    def state(self) -> dict:
        return {"listening": self.listening, "error": self.error, "level": round(self.envelope, 2),
                "detections": self.detections}


class Tracker:
    def __init__(self, args, tuning: dict):
        model = Path(args.model)
        if not model.exists():
            print(f"Downloading {MODEL_URL}", flush=True)
            urllib.request.urlretrieve(MODEL_URL, model)
        options = vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        self.unmirror = not args.keep_mirrored
        self.tuning = tuning
        self.calibration = Calibration(Path(args.calibration), tuning["calibration_seconds"])
        self.auto_path = Path(args.autorange)
        self.auto = None
        if tuning["auto"]["enabled"]:
            saved = json.loads(self.auto_path.read_text()) if self.auto_path.exists() else {}
            self.auto = AutoRange(PICO_ORDER + EYE_CLOSURES, tuning["auto"], saved, self.calibration.neutral)
        self.last_auto_save = time.time()
        self.avatar_gaze: AvatarGaze | None = None
        self.voice: VoiceFrication | None = None
        self.filters = {name: OneEuro(**tuning["smoothing"][shape_group(name)]) for name in PICO_ORDER}
        self.output = {name: 0.0 for name in PICO_ORDER}
        self.raw: dict[str, float] = {}
        self.pose: dict[str, float] = {}
        self.held: str | None = None
        self.held_since: float | None = None
        self.settle_until = 0.0
        # The face's tilt in the camera image (head_pose's convention), the last one that came out upright, and frames
        # in a row without a readable face.
        self.roll = self.upright_roll = 0.0
        self.missed = 0
        self.reset_tracking = False
        self.frame = None
        self.landmarks = None
        self.face_since: float | None = None
        self.last_face = 0.0
        self.start = time.monotonic()
        self.last_timestamp_ms = -1

    def process(self, jpeg: bytes) -> bool:
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return False
        if self.unmirror:
            frame = cv2.flip(frame, 1)
        turn = self.upright_turn()
        if self.tuning["upright"]["enabled"]:
            frame = rotate_image(frame, turn)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.frame = frame
        # VIDEO mode rejects timestamps that don't strictly increase.
        timestamp_ms = max(int((time.monotonic() - self.start) * 1000), self.last_timestamp_ms + 1)
        if self.reset_tracking:
            # A frame without a face drops MediaPipe's tracking, so the next one starts from face detection instead of
            # refitting the last landmarks.
            self.landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=BLANK), timestamp_ms)
            timestamp_ms += 1
            self.reset_tracking = False
        self.last_timestamp_ms = timestamp_ms
        result = self.landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms)
        now = time.time()
        if not result.face_blendshapes:
            self.missed += 1
            self.landmarks = None
            self.face_since = None
            self.held = self.held_since = None
            if now - self.last_face > 0.3:
                for name in self.output:
                    self.output[name] *= 0.8
            return False

        self.landmarks = result.face_landmarks[0]
        self.raw = {c.category_name: float(c.score) for c in result.face_blendshapes[0] if c.category_name != "_neutral"}
        self.raw.update(eye_closures(self.landmarks, rgb.shape[1], rgb.shape[0]))
        self.last_face = now
        if self.face_since is None:
            self.face_since = now
        self.pose = head_pose(result, rgb.shape[1], rgb.shape[0])
        # Turning the image by `turn` adds `turn` to the face's tilt in it.
        self.roll = wrap_degrees(self.pose["tilt"] - turn)
        self.pose["roll"] = round(self.roll, 1)
        self.held = self.unreadable(self.pose)
        if self.tuning["upright"]["enabled"] and self.held:
            # Still tilted after the turn (a roll faster than it followed) or seemingly turned away: usually a misfit
            # of a face that flipped over, whose tilt is wrong too. The next frame tries that tilt from a fresh
            # detection, and after reacquire_after frames the reacquire guesses take over.
            self.missed += 1
            self.reset_tracking = True
        else:
            self.missed = 0
            self.upright_roll = self.roll
        if self.held:
            self.settle_until = now + self.tuning["hold"]["settle_seconds"]
        elif now < self.settle_until:
            self.held = "settling"
        if self.held:
            self.held_since = self.held_since or now
            if now - self.held_since > self.tuning["hold"]["freeze_seconds"]:
                for name in self.output:
                    self.output[name] *= 0.8
            return True
        self.held_since = None
        if not self.calibration.neutral and not self.calibration.collecting and now - self.face_since > 1.0:
            self.calibration.start()
        if self.calibration.collecting:
            if self.calibration.add(self.raw) and self.auto:
                self.auto.reset_rest(self.calibration.neutral)
        elif self.auto:
            self.auto.add(self.raw, now)
            if now - self.last_auto_save >= self.tuning["auto"]["save_seconds"]:
                self.auto_path.write_text(json.dumps({**self.auto.snapshot(), "saved": now}, indent=1))
                self.last_auto_save = now

        self.output_shapes(now)
        return True

    def upright_turn(self) -> float:
        """Degrees to turn the next frame (counterclockwise as seen) so the face in it is upright."""
        upright = self.tuning["upright"]
        if not upright["enabled"]:
            return 0.0
        if self.missed > upright["reacquire_after"]:
            # Upside down from the last upright face first: looking steeply down flips the image all at once.
            guesses = [self.upright_roll + 180.0] + upright["reacquire_deg"]
            self.reset_tracking = True
            return -guesses[(self.missed - upright["reacquire_after"] - 1) % len(guesses)]
        return -self.roll if abs(self.roll) >= upright["min_deg"] else 0.0

    def unreadable(self, pose: dict[str, float]) -> str | None:
        limits = self.tuning["hold"]
        if abs(pose["tilt"]) > limits["max_tilt_deg"]:
            return "tilted"
        if abs(pose["yaw"]) > limits["max_yaw_deg"] or abs(pose["pitch"]) > limits["max_pitch_deg"]:
            return "turned"
        return None

    def output_shapes(self, now: float):
        scaled = self.scaled_shapes()
        for name in PICO_ORDER:
            self.output[name] = self.filters[name](scaled[name], now)
        if self.voice:
            # After smoothing, so a 100 ms F isn't smeared away.
            heard = self.voice.take()
            voice = self.tuning["voice"]
            if heard > 0.0 and self.output["jawOpen"] <= voice["max_jaw"]:
                self.output["mouthRollLower"] = max(self.output["mouthRollLower"], voice["lower_lip"] * heard)
                for name in ("mouthUpperUpLeft", "mouthUpperUpRight"):
                    self.output[name] = max(self.output[name], voice["upper_lip"] * heard)

    def scaled_shapes(self) -> dict[str, float]:
        gains, scaled = self.tuning["gain"], {}
        for name in PICO_ORDER + EYE_CLOSURES:
            raw, gain = self.raw.get(name, 0.0), gains.get(name, 1.0)
            value = self.calibration.apply(name, raw, gain)
            scaled[name] = self.auto.apply(name, raw, gain, value) if self.auto else value
        deadzones = self.tuning.get("blend_deadzone", {})
        for target, sources in self.tuning["blend"].items():
            blended = [w * max(scaled[s] - deadzones.get(s, 0.0), 0.0) / (1.0 - deadzones.get(s, 0.0))
                       for s, w in sources.items()]
            scaled[target] = max([scaled[target]] + blended)
        for name, curve in self.tuning["curve"].items():
            opening = max(scaled[name] - curve["deadzone"], 0.0) / (1.0 - curve["deadzone"])
            scaled[name] = opening ** curve["gamma"]
        wink = self.tuning["wink"]
        if wink["enabled"] and EYE_CLOSURES[0] in self.raw:
            fade = (wink["full_yaw_deg"] + wink["fade_deg"] - abs(self.pose.get("yaw", 0.0))) / wink["fade_deg"]
            fade = min(max(fade, 0.0), 1.0)
            left, right = scaled["eyeBlinkLeft"], scaled["eyeBlinkRight"]
            mean = (left + right) / 2
            half = wink["gain"] * (scaled["eyeClosureLeft"] - scaled["eyeClosureRight"]) / 2
            scaled["eyeBlinkLeft"] = left + fade * (min(max(mean + half, 0.0), 1.0) - left)
            scaled["eyeBlinkRight"] = right + fade * (min(max(mean - half, 0.0), 1.0) - right)
        return scaled

    def gaze(self) -> tuple[list[float], list[float]]:
        o, limits = self.output, self.tuning["gaze_max_deg"]
        horizontal, vertical = math.radians(limits["horizontal"]), math.radians(limits["vertical"])
        gains = self.avatar_gaze.gains() if self.avatar_gaze else AvatarGaze.NEUTRAL
        cap = math.radians(self.tuning["avatar_gaze"]["max_deg"])

        def side(look: float) -> float:
            """Yaw for an eye-look reading (In - Out, -1..1): linear, or a cubic a*t + b*t^3 in t = look / lock_at
            whose slope at the center matches the linear gain and which reaches lock_deg at t = 1."""
            linear = look * horizontal * gains["horizontal"]
            slope = horizontal * gains["horizontal"] * gains["lock_at"]
            lock = math.radians(gains["lock_deg"])
            if lock <= slope:
                return linear
            t = abs(look) / gains["lock_at"]
            return math.copysign(slope * t + (lock - slope) * t ** 3, look)

        def gained(look_side: float, pitch: float) -> list[float]:
            pitch *= gains["up"] if pitch > 0 else gains["down"]
            return gaze_quaternion(min(max(side(look_side), -cap), cap), min(max(pitch, -cap), cap))

        left = gained(o["eyeLookInLeft"] - o["eyeLookOutLeft"], (o["eyeLookUpLeft"] - o["eyeLookDownLeft"]) * vertical)
        right = gained(o["eyeLookOutRight"] - o["eyeLookInRight"],
                       (o["eyeLookUpRight"] - o["eyeLookDownRight"]) * vertical)
        return left, right

    def packet(self) -> bytes:
        left, right = self.gaze()
        face = [self.output[name] for name in PICO_ORDER] + [0.0] * PICO_VISEME_COUNT
        return struct.pack(f"<8s8f8s{len(face)}f", b"EyesQuat", *left, *right, b"FacePico", *face)


# ---------------------------------------------------------------- status server and console

class Status:
    def __init__(self):
        self.lock = threading.Lock()
        self.state: dict = {}
        self.recalibrate_requested = False
        self.avatar_gaze: AvatarGaze | None = None


def serve_status(status: Status, port: int):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, kind: str):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.split("?")[0] == "/state.json":
                with status.lock:
                    body = json.dumps(status.state).encode()
                self._send(200, body, "application/json")
            else:
                self._send(404, b"not found\n", "text/plain")

        def do_POST(self):
            route, _, query = self.path.partition("?")
            if route == "/recalibrate":
                status.recalibrate_requested = True
                self._send(200, b"recalibration requested\n", "text/plain")
            elif route == "/avatar-gaze" and status.avatar_gaze:
                # ?horizontal=1.5&up=2.5&down=1.3&lock_deg=60[&avatar=avtr_...]; the current avatar by default.
                params = urllib.parse.parse_qs(query)
                avatar = params.get("avatar", [status.avatar_gaze.avatar])[0]
                try:
                    gains = {k: min(max(float(params[k][0]), low), high)
                             for k, (low, high) in AvatarGaze.LIMITS.items() if k in params}
                except ValueError:
                    gains = None
                if not avatar or gains is None:
                    self._send(400, b"no current avatar yet, or a gain isn't a number\n", "text/plain")
                    return
                status.avatar_gaze.set_gains(avatar, gains)
                body = json.dumps({"avatar": avatar, "gains": status.avatar_gaze.profiles[avatar]}).encode()
                self._send(200, body, "application/json")
            else:
                self._send(404, b"not found\n", "text/plain")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Status on http://0.0.0.0:{port}/state.json", flush=True)


def read_key() -> str | None:
    # Without an interactive console (started from a service or with redirected input) there are no keys to read.
    try:
        if os.name == "nt":
            import msvcrt
            return msvcrt.getwch().lower() if msvcrt.kbhit() else None
        import select
        if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.readline().strip().lower()[:1] or None
    except (OSError, ValueError):
        pass
    return None


def draw_preview(tracker: Tracker, fps: float):
    frame = tracker.frame.copy()
    h, w = frame.shape[:2]
    if tracker.landmarks:
        for point in tracker.landmarks[::3]:
            cv2.circle(frame, (int(point.x * w), int(point.y * h)), 1, (0, 255, 0), -1)
    o = tracker.output
    lines = [f"{fps:4.1f} fps  {'CALIBRATING' if tracker.calibration.collecting else ''}",
             f"blink L {o['eyeBlinkLeft']:.2f} R {o['eyeBlinkRight']:.2f}",
             f"jaw {o['jawOpen']:.2f}  smile L {o['mouthSmileLeft']:.2f} R {o['mouthSmileRight']:.2f}",
             f"pucker {o['mouthPucker']:.2f}  funnel {o['mouthFunnel']:.2f}"]
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (10, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imshow("ALVR desktop face", frame)
    return cv2.waitKey(1) & 0xFF


def load_tuning(path: Path) -> dict:
    tuning = json.loads(json.dumps(DEFAULT_TUNING))
    if path.exists():
        override = json.loads(path.read_text())
        for key, value in override.items():
            if isinstance(value, dict) and isinstance(tuning.get(key), dict):
                tuning[key].update(value)
            else:
                tuning[key] = value
    return tuning


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--headset", help="headset IP or IP:port (default: Bonjour discovery)")
    parser.add_argument("--vrcft", default=f"{VRCFT_ADDRESS[0]}:{VRCFT_ADDRESS[1]}", help="VRCFT-ALVR module address")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--maxw", type=int, default=640, help="frame width requested from the headset")
    parser.add_argument("--quality", type=float, default=0.8, help="JPEG quality requested from the headset")
    parser.add_argument("--keep-mirrored", action="store_true", help="don't un-mirror the headset's selfie-view frames")
    parser.add_argument("--model", default=str(HERE / "face_landmarker.task"))
    parser.add_argument("--calibration", default=str(HERE / "calibration.json"))
    parser.add_argument("--autorange", default=str(HERE / "autorange.json"), help="learned rests and peaks")
    parser.add_argument("--tuning", default=str(HERE / "tuning.json"), help="optional overrides for DEFAULT_TUNING")
    parser.add_argument("--recalibrate", action="store_true", help="ignore the saved calibration")
    parser.add_argument("--status-port", type=int, default=9962, help="0 disables the status server")
    parser.add_argument("--show", action="store_true", help="show a preview window")
    args = parser.parse_args()

    if args.recalibrate:
        Path(args.calibration).unlink(missing_ok=True)
    tracker = Tracker(args, load_tuning(Path(args.tuning)))
    host, _, port = args.vrcft.partition(":")
    vrcft = (host, int(port))
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    status = Status()
    vrchat_logs = Path(os.environ.get("USERPROFILE", str(Path.home()))) / "AppData" / "LocalLow" / "VRChat" / "VRChat"
    if tracker.tuning["avatar_gaze"]["enabled"] and vrchat_logs.is_dir():
        tracker.avatar_gaze = status.avatar_gaze = AvatarGaze(vrchat_logs, HERE / "avatar_gaze.json")
    if tracker.tuning["voice"]["enabled"]:
        tracker.voice = VoiceFrication(tracker.tuning["voice"])
    if args.status_port:
        serve_status(status, args.status_port)
    reader = FrameReader(args.headset, args.fps, args.maxw, args.quality)
    reader.start()
    print("Keys: c = recalibrate, q = quit", flush=True)

    last_index, processed, faces, held, ages = -1, 0, 0, 0, []
    window_start = time.time()
    fps = 0.0
    try:
        while True:
            if tracker.voice:
                tracker.voice.maintain()
            key = read_key()
            if key == "q":
                break
            if key == "c" or status.recalibrate_requested:
                status.recalibrate_requested = False
                tracker.calibration.start()

            item = reader.latest(last_index, timeout=0.5)
            if item is None:
                continue
            jpeg, last_index, capture_time, received_at = item
            had_face = tracker.process(jpeg)
            sender.sendto(tracker.packet(), vrcft)
            processed += 1
            faces += had_face
            held += bool(tracker.held)
            if capture_time:
                ages.append((time.time() - capture_time) * 1000)

            with status.lock:
                status.state = {
                    "frame_index": last_index, "capture_time": capture_time, "processed_at": time.time(),
                    "face": had_face, "held": tracker.held,
                    "pose": {name: round(value, 1) for name, value in tracker.pose.items()},
                    "calibrating": tracker.calibration.collecting,
                    "raw": tracker.raw, "output": tracker.output, "neutral": tracker.calibration.neutral,
                    "auto": tracker.auto.snapshot() if tracker.auto else None,
                    "gaze": dict(zip(("left", "right"), tracker.gaze())), "stream": reader.connected_to,
                    "avatar": ({"id": tracker.avatar_gaze.avatar, "gains": tracker.avatar_gaze.gains()}
                               if tracker.avatar_gaze else None),
                    "voice": tracker.voice.state() if tracker.voice else None,
                }
            if args.show and draw_preview(tracker, fps) == ord("q"):
                break

            elapsed = time.time() - window_start
            if elapsed >= 2.0:
                fps = processed / elapsed
                o = tracker.output
                age = "n/a"
                if ages:
                    median_age = statistics.median(ages)
                    # The headset stamps frames with its own clock, so a skewed PC clock makes this meaningless.
                    age = (f"{median_age:.0f} ms" if -50 < median_age < 2000
                           else f"n/a (headset and PC clocks differ by {median_age / 1000:+.1f} s)")
                print(f"{fps:4.1f} fps | face {faces / max(processed, 1):4.0%} | held {held / max(processed, 1):4.0%} | "
                      f"capture-to-send {age} | "
                      f"blink L {o['eyeBlinkLeft']:.2f} R {o['eyeBlinkRight']:.2f} | jaw {o['jawOpen']:.2f} | "
                      f"smile L {o['mouthSmileLeft']:.2f} R {o['mouthSmileRight']:.2f}", flush=True)
                processed, faces, held, ages, window_start = 0, 0, 0, [], time.time()
    except KeyboardInterrupt:
        pass
    finally:
        reader.stop = True
        for name in tracker.output:
            tracker.output[name] = 0.0
        sender.sendto(tracker.packet(), vrcft)


if __name__ == "__main__":
    main()
