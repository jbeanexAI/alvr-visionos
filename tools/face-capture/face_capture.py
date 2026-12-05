# /// script
# requires-python = ">=3.10"
# dependencies = ["pillow>=10", "zeroconf>=0.130"]
# ///
"""Capture Persona face-tracking data from the ALVR visionOS client's face capture server.

  uv run face_capture.py status
  uv run face_capture.py watch                 live values in the terminal
  uv run face_capture.py snap LABEL            one capture (headset frame + state + PC screenshot)
  uv run face_capture.py guided [--only eyes]  spoken expression sequence, then an HTML report
  uv run face_capture.py report SESSION_DIR    rebuild a session's report
  uv run face_capture.py recalibrate           resample the neutral-face calibration (headset and desktop tracker)
  uv run face_capture.py pc-agent start|stop|status

The headset is found over Bonjour (_alvrface._tcp); pass --headset IP to skip discovery. Each capture also records
the desktop tracker's values (tools/desktop-face, status port 9962) and a screenshot from face-shot-agent.ps1 when
those are configured.

Environment:
  ALVR_FACE_HEADSET           headset IP[:port], instead of Bonjour
  ALVR_FACE_PC                PC running face-shot-agent.ps1 and desktop_face.py
  ALVR_FACE_DESKTOP           desktop tracker IP[:port] (default: ALVR_FACE_PC:9962)
  ALVR_FACE_PC_TOKEN_FILE     file holding the screenshot agent's token (default: pc-agent-token next to this file)
  ALVR_FACE_PC_AGENT_START    shell command that starts the screenshot agent on the PC
  ALVR_FACE_SESSIONS          where sessions are saved (default: ~/alvr-face-sessions). Sessions contain Persona
                              images, so keep them out of the repository.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
SESSIONS = Path(os.environ.get("ALVR_FACE_SESSIONS", Path.home() / "alvr-face-sessions"))
HEADSET_PORT = 9960
PC_HOST = os.environ.get("ALVR_FACE_PC")
PC_PORT = 9961
DESKTOP_PORT = 9962
PC_TOKEN_FILE = Path(os.environ.get("ALVR_FACE_PC_TOKEN_FILE", HERE / "pc-agent-token"))
PC_AGENT_START = os.environ.get("ALVR_FACE_PC_AGENT_START")

KEY_SHAPES = [
    "eyesClosedL", "eyesClosedR", "lidTightenerL", "lidTightenerR",
    "eyesLookLeftL", "eyesLookRightL", "eyesLookUpL", "eyesLookDownL",
    "jawDrop", "lipCornerPullerL", "lipCornerPullerR", "lipCornerDepressorL", "lipCornerDepressorR",
    "lipPuckerL", "lipFunnelerLT", "lipStretcherL", "chinRaiserT",
    "innerBrowRaiserL", "innerBrowRaiserR", "outerBrowRaiserL", "outerBrowRaiserR",
    "browLowererL", "browLowererR",
]

KEY_METRICS = [
    "lEyeOpenedRaw", "rEyeOpenedRaw", "lEyeOpened", "rEyeOpened", "lEyeClosedRaw", "rEyeClosedRaw",
    "lEyeClosedOrLookingDown", "rEyeClosedOrLookingDown",
    "mouthHeightOverFaceH", "outerLipHeightOverFaceH", "mouthWidthOverFaceW",
    "mouthWidthLOverFaceW", "mouthWidthROverFaceW",
]

# (id, group, spoken prompt, expected FB values, kind). "L"/"R" mean the user's own left/right.
STEPS = [
    ("neutral", "eyes", "Relax your face and look straight ahead.", {"eyesClosedL": 0, "eyesClosedR": 0, "jawDrop": 0}, "hold"),
    ("eyes_closed", "eyes", "Gently close both eyes.", {"eyesClosedL": 1, "eyesClosedR": 1}, "hold"),
    ("wink_left", "eyes", "Close only your left eye.", {"eyesClosedL": 1, "eyesClosedR": 0}, "hold"),
    ("wink_right", "eyes", "Close only your right eye.", {"eyesClosedL": 0, "eyesClosedR": 1}, "hold"),
    ("squint", "eyes", "Squint both eyes.", {"eyesClosedL": 0.3, "eyesClosedR": 0.3}, "hold"),
    ("wide_eyes", "eyes", "Open your eyes as wide as you can.", {"eyesClosedL": 0, "eyesClosedR": 0}, "hold"),
    ("look_left", "eyes", "Without moving your head, look to your left.", {"eyesClosedL": 0, "eyesClosedR": 0}, "hold"),
    ("look_right", "eyes", "Without moving your head, look to your right.", {"eyesClosedL": 0, "eyesClosedR": 0}, "hold"),
    ("look_up", "eyes", "Without moving your head, look up.", {"eyesClosedL": 0, "eyesClosedR": 0}, "hold"),
    ("look_down", "eyes", "Without moving your head, look down.", {}, "hold"),
    ("jaw_half", "mouth", "Open your mouth halfway.", {"jawDrop": 0.5}, "hold"),
    ("jaw_full", "mouth", "Open your mouth as wide as you can.", {"jawDrop": 1}, "hold"),
    ("smile", "mouth", "Smile with your mouth closed.", {"lipCornerPullerL": 1, "lipCornerPullerR": 1, "jawDrop": 0}, "hold"),
    ("big_smile", "mouth", "Give a big open smile.", {"lipCornerPullerL": 1, "lipCornerPullerR": 1}, "hold"),
    ("smile_left", "mouth", "Smile with only the left corner of your mouth.", {"lipCornerPullerL": 1, "lipCornerPullerR": 0}, "hold"),
    ("smile_right", "mouth", "Smile with only the right corner of your mouth.", {"lipCornerPullerL": 0, "lipCornerPullerR": 1}, "hold"),
    ("frown", "mouth", "Pull the corners of your mouth down into a frown.", {"lipCornerDepressorL": 1, "lipCornerDepressorR": 1}, "hold"),
    ("pucker", "mouth", "Pucker your lips like a kiss.", {"lipPuckerL": 1, "jawDrop": 0}, "hold"),
    ("funnel", "mouth", "Make an O shape with your lips, like saying ooo.", {"lipFunnelerLT": 1}, "hold"),
    ("lips_pressed", "mouth", "Press your lips together tightly.", {"jawDrop": 0}, "hold"),
    ("jaw_left", "mouth", "Shift your jaw to the left.", {}, "hold"),
    ("jaw_right", "mouth", "Shift your jaw to the right.", {}, "hold"),
    ("cheek_puff", "mouth", "Puff out your cheeks.", {}, "hold"),
    ("tongue_out", "mouth", "Stick your tongue out.", {}, "hold"),
    ("brows_up", "brows", "Raise your eyebrows.", {"innerBrowRaiserL": 1, "innerBrowRaiserR": 1, "outerBrowRaiserL": 1, "outerBrowRaiserR": 1}, "hold"),
    ("brows_down", "brows", "Scowl, pulling your eyebrows down.", {"browLowererL": 1, "browLowererR": 1}, "hold"),
    ("talk", "mouth", "Count out loud from one to ten.", {}, "dynamic"),
    ("neutral_end", "eyes", "Relax your face again and look straight ahead.", {"eyesClosedL": 0, "eyesClosedR": 0, "jawDrop": 0}, "hold"),
]

# Expected desktop tracker outputs (ARKit names) per step. "Left" is the user's own left: looking left turns the left
# eye outward and the right eye inward.
DESKTOP_EXPECTED = {
    "neutral": {"eyeBlinkLeft": 0, "eyeBlinkRight": 0, "jawOpen": 0, "mouthSmileLeft": 0, "mouthSmileRight": 0},
    "eyes_closed": {"eyeBlinkLeft": 1, "eyeBlinkRight": 1},
    "wink_left": {"eyeBlinkLeft": 1, "eyeBlinkRight": 0},
    "wink_right": {"eyeBlinkLeft": 0, "eyeBlinkRight": 1},
    "squint": {"eyeSquintLeft": 0.6, "eyeSquintRight": 0.6},
    "wide_eyes": {"eyeWideLeft": 1, "eyeWideRight": 1, "eyeBlinkLeft": 0, "eyeBlinkRight": 0},
    "look_left": {"eyeLookOutLeft": 0.7, "eyeLookInRight": 0.7},
    "look_right": {"eyeLookInLeft": 0.7, "eyeLookOutRight": 0.7},
    "look_up": {"eyeLookUpLeft": 0.7, "eyeLookUpRight": 0.7},
    "look_down": {"eyeLookDownLeft": 0.7, "eyeLookDownRight": 0.7},
    "jaw_half": {"jawOpen": 0.5},
    "jaw_full": {"jawOpen": 1},
    "smile": {"mouthSmileLeft": 1, "mouthSmileRight": 1, "jawOpen": 0},
    "big_smile": {"mouthSmileLeft": 1, "mouthSmileRight": 1},
    "smile_left": {"mouthSmileLeft": 1, "mouthSmileRight": 0},
    "smile_right": {"mouthSmileLeft": 0, "mouthSmileRight": 1},
    "frown": {"mouthFrownLeft": 1, "mouthFrownRight": 1},
    "pucker": {"mouthPucker": 1, "jawOpen": 0},
    "funnel": {"mouthFunnel": 1},
    "lips_pressed": {"mouthPressLeft": 1, "mouthPressRight": 1, "jawOpen": 0},
    "jaw_left": {"jawLeft": 1},
    "jaw_right": {"jawRight": 1},
    "cheek_puff": {"cheekPuff": 1},
    "brows_up": {"browInnerUp": 1, "browOuterUpLeft": 1, "browOuterUpRight": 1},
    "brows_down": {"browDownLeft": 1, "browDownRight": 1},
    "neutral_end": {"eyeBlinkLeft": 0, "eyeBlinkRight": 0, "jawOpen": 0},
}

DESKTOP_KEY_SHAPES = [
    "eyeBlinkLeft", "eyeBlinkRight", "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
    "eyeLookOutLeft", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookDownLeft",
    "jawOpen", "jawLeft", "jawRight", "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthPucker", "mouthFunnel", "mouthPressLeft", "mouthPressRight", "cheekPuff",
    "browInnerUp", "browOuterUpLeft", "browOuterUpRight", "browDownLeft", "browDownRight",
]


# ---------------------------------------------------------------- headset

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
                for address in info.parsed_addresses():
                    if ":" not in address:
                        found.append(f"{address}:{info.port}")

        def update_service(self, zc, type_, name):
            pass

        def remove_service(self, zc, type_, name):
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


class Headset:
    def __init__(self, host: str | None):
        if host:
            self.base = f"http://{host if ':' in host else f'{host}:{HEADSET_PORT}'}"
        else:
            found = os.environ.get("ALVR_FACE_HEADSET") or discover_headset()
            if not found:
                sys.exit("Bonjour found no face capture server. Is the Face Capture Server on? "
                         "Pass --headset IP (the ALVR dashboard shows it) to skip discovery.")
            self.base = f"http://{found if ':' in found else f'{found}:{HEADSET_PORT}'}"

    def _get(self, path: str, method: str = "GET", timeout: float = 5.0) -> bytes:
        request = urllib.request.Request(self.base + path, method=method)
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()

    def status(self) -> dict:
        return json.loads(self._get("/status"))

    def state(self) -> dict:
        return json.loads(self._get("/state.json"))

    def capture(self, png: bool) -> tuple[dict, bytes, str]:
        fmt = "png" if png else "jpg"
        payload = json.loads(self._get(f"/capture?format={fmt}&quality=0.95", timeout=10.0))
        return payload["state"], base64.b64decode(payload["image"]["base64"]), fmt

    def recalibrate(self) -> None:
        self._get("/recalibrate", method="POST")


# ---------------------------------------------------------------- PC screenshot agent

class DesktopTracker:
    def __init__(self, address: str | None):
        if address and ":" not in address:
            address = f"{address}:{DESKTOP_PORT}"
        self.base = f"http://{address}" if address else None

    def state(self) -> dict | None:
        if not self.base:
            return None
        try:
            with urllib.request.urlopen(self.base + "/state.json", timeout=1.5) as response:
                return json.loads(response.read())
        except (urllib.error.URLError, OSError, ValueError):
            return None

    def recalibrate(self) -> bool:
        if not self.base:
            return False
        try:
            urllib.request.urlopen(urllib.request.Request(self.base + "/recalibrate", method="POST"), timeout=2).read()
            return True
        except (urllib.error.URLError, OSError):
            return False


class PcAgent:
    def __init__(self, host: str | None, window: str | None, enabled: bool):
        self.host = host
        self.window = window
        self.enabled = enabled and bool(host) and PC_TOKEN_FILE.exists()
        self.token = PC_TOKEN_FILE.read_text().strip() if PC_TOKEN_FILE.exists() else ""

    def _url(self, path: str, **params: str) -> str:
        query = urllib.parse.urlencode({"token": self.token, **params})
        return f"http://{self.host}:{PC_PORT}{path}?{query}"

    def ping(self) -> bool:
        try:
            with urllib.request.urlopen(self._url("/ping"), timeout=2) as response:
                return response.read().strip() == b"ok"
        except (urllib.error.URLError, OSError):
            return False

    def start(self) -> bool:
        if self.ping():
            return True
        if not PC_AGENT_START:
            return False
        subprocess.run(PC_AGENT_START, shell=True, capture_output=True, timeout=60)
        for _ in range(20):
            if self.ping():
                return True
            time.sleep(0.5)
        return False

    def stop(self) -> None:
        try:
            urllib.request.urlopen(self._url("/quit"), timeout=3).read()
        except (urllib.error.URLError, OSError):
            pass

    def shot(self, scale: float = 0.5) -> tuple[bytes, dict] | None:
        if not self.enabled:
            return None
        params = {"scale": str(scale), "q": "85"}
        if self.window:
            params["window"] = self.window
        try:
            with urllib.request.urlopen(self._url("/shot", **params), timeout=10) as response:
                return response.read(), {"unix_time": float(response.headers.get("X-Shot-Unix-Time", "0")),
                                         "source": response.headers.get("X-Shot-Source", "")}
        except (urllib.error.URLError, OSError) as error:
            print(f"  PC screenshot failed: {error}", file=sys.stderr)
            return None


# ---------------------------------------------------------------- capture

def say(text: str, enabled: bool) -> None:
    print(f"\n>>> {text}")
    if enabled:
        subprocess.run(["say", "-r", "185", text], check=False)


def save_capture(folder: Path, index: int, state: dict, image: bytes, fmt: str) -> None:
    (folder / f"f{index}.{fmt}").write_bytes(image)
    (folder / f"f{index}.json").write_text(json.dumps(state, indent=1))


def collect_frames(headset: Headset, folder: Path, count: int, png: bool, duration: float | None = None,
                   pc: PcAgent | None = None, desktop: DesktopTracker | None = None) -> list[dict]:
    """Saves `count` distinct analyzed frames (or as many as arrive within `duration`), each with the desktop
    tracker's state at the same moment when one is configured."""
    folder.mkdir(parents=True, exist_ok=True)
    shot_thread = None
    if pc and pc.enabled:
        def take_shot():
            result = pc.shot()
            if result:
                data, meta = result
                (folder / "pc.jpg").write_bytes(data)
                (folder / "pc.json").write_text(json.dumps(meta))
        shot_thread = threading.Thread(target=take_shot)
        shot_thread.start()

    states: list[dict] = []
    last_frame = None
    start = time.time()
    limit = duration if duration else max(6.0, count * 1.0)
    while time.time() - start < limit and (duration or len(states) < count):
        try:
            state, image, fmt = headset.capture(png)
        except (urllib.error.URLError, OSError, ValueError) as error:
            print(f"  capture failed: {error}", file=sys.stderr)
            time.sleep(0.3)
            continue
        if state.get("frame_index") == last_frame:
            time.sleep(0.03)
            continue
        last_frame = state.get("frame_index")
        desktop_state = desktop.state() if desktop else None
        if desktop_state:
            (folder / f"f{len(states)}.desktop.json").write_text(json.dumps(desktop_state, indent=1))
        save_capture(folder, len(states), state, image, fmt)
        states.append(state)
        if not duration:
            time.sleep(0.2)
    if shot_thread:
        shot_thread.join()
    return states


def new_session(name: str) -> Path:
    folder = SESSIONS / f"{datetime.now():%Y%m%d-%H%M%S}-{name}"
    folder.mkdir(parents=True)
    return folder


def check_headset(headset: Headset) -> dict:
    status = headset.status()
    age = status.get("latest_age_s")
    print(f"headset {headset.base}: app {status.get('app_version')}, {status.get('os_version')}, "
          f"analysis {status.get('analysis_fps', 0):.1f} fps, latest frame age {age if age is None else round(age, 2)} s")
    if age is None or age > 2.0:
        print("  No fresh analyzed frames: Persona face tracking must be on, with the RealityKit renderer, and streaming.",
              file=sys.stderr)
    return status


def check_desktop(desktop: DesktopTracker) -> None:
    if not desktop.base:
        return
    state = desktop.state()
    if state is None:
        print(f"desktop tracker {desktop.base}: not reachable; continuing without desktop values", file=sys.stderr)
        return
    age = time.time() - state.get("processed_at", 0)
    print(f"desktop tracker {desktop.base}: streaming from {state.get('stream')}, face {state.get('face')}, "
          f"last frame {age:.1f} s ago" + (" (calibrating)" if state.get("calibrating") else ""))


def cmd_guided(args) -> None:
    headset = Headset(args.headset)
    status = check_headset(headset)
    desktop = DesktopTracker(args.desktop)
    check_desktop(desktop)
    pc = PcAgent(args.pc, args.pc_window, not args.no_pc)
    if pc.enabled and not pc.start():
        print("PC screenshot agent did not start; continuing without PC screenshots.", file=sys.stderr)
        pc.enabled = False

    steps = [s for s in STEPS if not args.only or s[1] in args.only.split(",")]
    session = new_session("guided")
    manifest = {"started": datetime.now().isoformat(), "headset": headset.base, "headset_status": status,
                "pc_window": args.pc_window if pc.enabled else None, "steps": []}

    say("Starting face capture. Hold each expression until you hear the next one.", not args.no_say)
    if args.recalibrate:
        say("Relax your face and look straight ahead. Recalibrating.", not args.no_say)
        time.sleep(1.5)
        headset.recalibrate()
        desktop.recalibrate()
        time.sleep(3.0)

    for number, (step_id, group, prompt, expected, kind) in enumerate(steps):
        say(prompt, not args.no_say)
        time.sleep(args.settle)
        folder = session / f"{number:02d}_{step_id}"
        if kind == "dynamic":
            states = collect_frames(headset, folder, 0, args.png, duration=6.0, pc=pc, desktop=desktop)
        else:
            states = collect_frames(headset, folder, args.frames, args.png, pc=pc, desktop=desktop)
        print(f"  {step_id}: {len(states)} frames" + (", PC screenshot" if (folder / 'pc.jpg').exists() else ""))
        manifest["steps"].append({"id": step_id, "group": group, "prompt": prompt, "expected": expected,
                                  "desktop_expected": DESKTOP_EXPECTED.get(step_id, {}),
                                  "kind": kind, "folder": folder.name, "frames": len(states)})

    say("Done. Building the report.", not args.no_say)
    manifest["finished"] = datetime.now().isoformat()
    (session / "manifest.json").write_text(json.dumps(manifest, indent=1))
    report = build_report(session)
    print(f"\nSession: {session}\nReport:  {report}")
    if not args.no_open:
        subprocess.run(["open", str(report)], check=False)


def cmd_snap(args) -> None:
    headset = Headset(args.headset)
    check_headset(headset)
    desktop = DesktopTracker(args.desktop)
    check_desktop(desktop)
    pc = PcAgent(args.pc, args.pc_window, not args.no_pc)
    if pc.enabled and not pc.start():
        pc.enabled = False
    session = new_session("snap")
    folder = session / f"00_{args.label}"
    states = collect_frames(headset, folder, args.frames, args.png, pc=pc, desktop=desktop)
    manifest = {"started": datetime.now().isoformat(), "headset": headset.base,
                "steps": [{"id": args.label, "group": "snap", "prompt": args.label, "expected": {}, "kind": "hold",
                           "folder": folder.name, "frames": len(states)}]}
    (session / "manifest.json").write_text(json.dumps(manifest, indent=1))
    report = build_report(session)
    print(f"Saved {len(states)} frames to {folder}\nReport: {report}")


def cmd_watch(args) -> None:
    headset = Headset(args.headset)
    check_headset(headset)
    desktop = DesktopTracker(args.desktop)
    check_desktop(desktop)
    print("Ctrl-C to stop.")
    try:
        while True:
            try:
                state = headset.state()
            except (urllib.error.URLError, OSError, ValueError) as error:
                print(f"\r{error}".ljust(150), end="", flush=True)
                time.sleep(1)
                continue
            b = state.get("blendshapes", {})
            m = state.get("metrics", {})
            line = (f"\rf{state.get('frame_index')} {'FACE' if state.get('face') else 'no face'} | "
                    f"eyesClosed L {b.get('eyesClosedL', 0):.2f} R {b.get('eyesClosedR', 0):.2f} "
                    f"(raw open L {m.get('lEyeOpenedRaw', 0):.3f} R {m.get('rEyeOpenedRaw', 0):.3f}) | "
                    f"jaw {b.get('jawDrop', 0):.2f} gap {m.get('mouthHeightOverFaceH', 0):.3f} | "
                    f"smile L {b.get('lipCornerPullerL', 0):.2f} R {b.get('lipCornerPullerR', 0):.2f} | "
                    f"pucker {b.get('lipPuckerL', 0):.2f} funnel {b.get('lipFunnelerLT', 0):.2f}")
            desktop_state = desktop.state() if desktop.base else None
            if desktop_state:
                o = desktop_state.get("output", {})
                line += (f" || desktop blink L {o.get('eyeBlinkLeft', 0):.2f} R {o.get('eyeBlinkRight', 0):.2f} "
                         f"jaw {o.get('jawOpen', 0):.2f} smile L {o.get('mouthSmileLeft', 0):.2f} "
                         f"R {o.get('mouthSmileRight', 0):.2f}")
            print(line.ljust(150), end="", flush=True)
            time.sleep(0.15)
    except KeyboardInterrupt:
        print()


# ---------------------------------------------------------------- report

REGION_COLORS = {
    "faceContour": (255, 255, 255), "leftEye": (0, 220, 255), "rightEye": (255, 0, 200),
    "leftEyebrow": (0, 220, 255), "rightEyebrow": (255, 0, 200), "nose": (255, 200, 0), "noseCrest": (255, 200, 0),
    "medianLine": (120, 120, 120), "outerLips": (255, 80, 80), "innerLips": (80, 255, 80),
    "leftPupil": (0, 220, 255), "rightPupil": (255, 0, 200),
}
CLOSED_REGIONS = {"leftEye", "rightEye", "outerLips", "innerLips"}


def landmark_overlay(image_path: Path, state: dict, width: int = 420) -> Image.Image:
    image = Image.open(image_path).convert("RGB")
    face = state.get("face")
    if not face:
        image.thumbnail((width, width))
        return image
    w, h = image.size
    bx, by, bw, bh = face["bbox"]

    def to_px(point):
        return ((bx + point[0] * bw) * w, (1 - (by + point[1] * bh)) * h)

    draw = ImageDraw.Draw(image)
    stroke = max(1, w // 600)
    for name, color in REGION_COLORS.items():
        region = face.get("landmarks", {}).get(name)
        if not region:
            continue
        points = [to_px(p) for p in region["normalized"]]
        if len(points) == 1:
            x, y = points[0]
            draw.ellipse([x - 3 * stroke, y - 3 * stroke, x + 3 * stroke, y + 3 * stroke], outline=color, width=stroke)
        else:
            draw.line(points + ([points[0]] if name in CLOSED_REGIONS else []), fill=color, width=stroke)
    left, top = bx * w, (1 - by - bh) * h
    pad_x, pad_y = bw * w * 0.35, bh * h * 0.35
    crop = image.crop((max(0, left - pad_x), max(0, top - pad_y), min(w, left + bw * w + pad_x), min(h, top + bh * h + pad_y)))
    crop.thumbnail((width, width))
    return crop


def summarize(states: list[dict], key: str, section: str) -> tuple[float, float] | None:
    values = [s.get(section, {}).get(key) for s in states]
    values = [v for v in values if isinstance(v, (int, float))]
    if not values:
        return None
    return statistics.fmean(values), (statistics.pstdev(values) if len(values) > 1 else 0.0)


def cell(value: float | None, expected: float | None = None) -> str:
    if value is None:
        return "<td class=na>–</td>"
    shade = int(255 - min(max(value, 0.0), 1.0) * 170)
    style = f"background:rgb({shade},{shade},255);color:#000"
    bad = expected is not None and abs(value - expected) > 0.35
    return f"<td style='{style}' class='{'bad' if bad else ''}' title='expected {expected}'>{value:.2f}</td>"


def numbered_files(folder: Path, suffix: str) -> list[Path]:
    """f0.json, f1.json, ... (suffix ".json") or f0.desktop.json, ... (suffix ".desktop.json"), in frame order."""
    pattern = re.compile(rf"^f(\d+){re.escape(suffix)}$")
    matches = [(int(m.group(1)), p) for p in folder.iterdir() if (m := pattern.match(p.name))]
    return [p for _, p in sorted(matches)]


def build_report(session: Path) -> Path:
    manifest = json.loads((session / "manifest.json").read_text())
    summary = {"session": session.name, "steps": []}
    cards = []
    rows = []
    desktop_rows = []
    asym_rows = []
    for step in manifest["steps"]:
        folder = session / step["folder"]
        states = [json.loads(p.read_text()) for p in numbered_files(folder, ".json")]
        if not states:
            continue
        desktop_states = [json.loads(p.read_text()) for p in numbered_files(folder, ".desktop.json")]
        blend = {k: summarize(states, k, "blendshapes") for k in sorted({k for s in states for k in s.get("blendshapes", {})})}
        metrics = {k: summarize(states, k, "metrics") for k in sorted({k for s in states for k in s.get("metrics", {})})}
        desktop = {k: summarize(desktop_states, k, "output")
                   for k in sorted({k for s in desktop_states for k in s.get("output", {})})}
        face_rate = sum(1 for s in states if s.get("face")) / len(states)
        desktop_face_rate = (sum(1 for s in desktop_states if s.get("face")) / len(desktop_states)) if desktop_states else None
        summary["steps"].append({"id": step["id"], "frames": len(states), "face_rate": face_rate,
                                 "expected": step["expected"],
                                 "blendshapes": {k: v for k, v in blend.items() if v},
                                 "metrics": {k: v for k, v in metrics.items() if v},
                                 "desktop_face_rate": desktop_face_rate,
                                 "desktop_output": {k: v for k, v in desktop.items() if v},
                                 "calibration": states[-1].get("calibration", {})})

        expected = step["expected"]
        rows.append("<tr><th>" + html.escape(step["id"]) + f"</th><td>{face_rate:.0%}</td>" +
                    "".join(cell((blend.get(k) or (None,))[0], expected.get(k)) for k in KEY_SHAPES) + "</tr>")
        if desktop_states:
            desktop_expected = step.get("desktop_expected") or DESKTOP_EXPECTED.get(step["id"], {})
            desktop_rows.append("<tr><th>" + html.escape(step["id"]) + f"</th><td>{desktop_face_rate:.0%}</td>" +
                                "".join(cell((desktop.get(k) or (None,))[0], desktop_expected.get(k))
                                        for k in DESKTOP_KEY_SHAPES) + "</tr>")

        def mean(section: dict, key: str):
            return section[key][0] if section.get(key) else None

        diff_closed = (mean(blend, "eyesClosedL") or 0) - (mean(blend, "eyesClosedR") or 0)
        diff_raw = (mean(metrics, "lEyeOpenedRaw") or 0) - (mean(metrics, "rEyeOpenedRaw") or 0)
        diff_desktop = ((mean(desktop, "eyeBlinkLeft") or 0) - (mean(desktop, "eyeBlinkRight") or 0)) if desktop else None
        asym_rows.append(
            f"<tr><th>{html.escape(step['id'])}</th><td>{diff_closed:+.2f}</td>"
            + (f"<td>{diff_desktop:+.2f}</td>" if diff_desktop is not None else "<td class=na>–</td>")
            + f"<td>{diff_raw:+.3f}</td>" +
            "".join(f"<td>{mean(metrics, k):.3f}</td>" if mean(metrics, k) is not None else "<td class=na>–</td>"
                    for k in ["lEyeOpenedRaw", "rEyeOpenedRaw", "lEyeOpened", "rEyeOpened", "lEyeClosedRaw", "rEyeClosedRaw",
                              "mouthHeightOverFaceH", "outerLipHeightOverFaceH"]) + "</tr>")

        middle = states[len(states) // 2]
        image_files = sorted(folder.glob(f"f{len(states) // 2}.*"))
        image_file = next((p for p in image_files if p.suffix in (".jpg", ".png")), None)
        overlay_html = ""
        if image_file:
            overlay = landmark_overlay(image_file, middle)
            overlay_path = folder / "overlay.jpg"
            overlay.save(overlay_path, quality=90)
            overlay_html = f"<a href='{step['folder']}/{image_file.name}'><img src='{step['folder']}/overlay.jpg'></a>"
        pc_html = ""
        if (folder / "pc.jpg").exists():
            pc_html = f"<a href='{step['folder']}/pc.jpg'><img class=pc src='{step['folder']}/pc.jpg'></a>"
        desktop_expected = step.get("desktop_expected") or DESKTOP_EXPECTED.get(step["id"], {})
        values = "".join(
            f"<tr><td>{html.escape(k)}</td><td>{v[0]:.3f}</td><td>±{v[1]:.3f}</td><td>{expected.get(k, '')}</td></tr>"
            for k, v in list(blend.items()) + list(metrics.items()) if v)
        values += "".join(
            f"<tr><td>desktop {html.escape(k)}</td><td>{v[0]:.3f}</td><td>±{v[1]:.3f}</td>"
            f"<td>{desktop_expected.get(k, '')}</td></tr>"
            for k, v in desktop.items() if v)
        cards.append(f"<div class=card><h3>{html.escape(step['id'])}</h3><p>{html.escape(step['prompt'])} "
                     f"({len(states)} frames, face found in {face_rate:.0%})</p><div class=row>{overlay_html}{pc_html}</div>"
                     f"<details><summary>all values</summary><table class=vals><tr><th>name</th><th>mean</th><th>std</th>"
                     f"<th>expected</th></tr>{values}</table></details></div>")

    (session / "summary.json").write_text(json.dumps(summary, indent=1))
    head = "<tr><th>step</th><th>face</th>" + "".join(f"<th class=v><div>{k}</div></th>" for k in KEY_SHAPES) + "</tr>"
    desktop_head = ("<tr><th>step</th><th>face</th>" + "".join(f"<th class=v><div>{k}</div></th>" for k in DESKTOP_KEY_SHAPES)
                    + "</tr>")
    desktop_section = (f"<h2>Desktop tracker (what VRChat receives): expected vs measured</h2>"
                       f"<table>{desktop_head}{''.join(desktop_rows)}</table>") if desktop_rows else ""
    asym_head = ("<tr><th>step</th><th>headset closed L−R</th><th>desktop blink L−R</th><th>raw open L−R</th>"
                 "<th>lEyeOpenedRaw</th><th>rEyeOpenedRaw</th>"
                 "<th>lEyeOpened</th><th>rEyeOpened</th><th>lEyeClosedRaw</th><th>rEyeClosedRaw</th>"
                 "<th>inner lip gap</th><th>outer lip height</th></tr>")
    page = f"""<!doctype html><meta charset=utf-8><title>Face capture {html.escape(session.name)}</title>
<style>
body {{ font: 13px -apple-system, sans-serif; margin: 20px; background: #111; color: #ddd; }}
table {{ border-collapse: collapse; margin-bottom: 24px; }}
td, th {{ border: 1px solid #333; padding: 3px 6px; text-align: right; }}
th {{ background: #222; }}
th.v {{ height: 120px; vertical-align: bottom; }}
th.v div {{ writing-mode: vertical-rl; transform: rotate(180deg); }}
td {{ color: #ddd; }}
td.na {{ color: #666; background: #1a1a1a; }}
td.bad {{ outline: 3px solid #f33; outline-offset: -3px; }}
.card {{ display: inline-block; vertical-align: top; width: 900px; margin: 0 16px 16px 0; padding: 8px; background: #1b1b1b; }}
.card img {{ margin-right: 8px; max-height: 360px; }}
.card img.pc {{ max-width: 460px; }}
</style>
<h1>Face capture {html.escape(session.name)}</h1>
<p>Headset {html.escape(manifest.get('headset', ''))}. Values are means over the captured frames. Red outline: more than 0.35 from the expected value.
Overlay colors: cyan = Vision <code>leftEye</code>/<code>leftEyebrow</code>, magenta = Vision <code>rightEye</code>/<code>rightEyebrow</code>,
green = inner lips, red = outer lips. The Persona frame is mirrored like a selfie view.</p>
{desktop_section}
<h2>Headset (on-device) tracker: expected vs measured</h2><table>{head}{''.join(rows)}</table>
<h2>Eye asymmetry and mouth openness</h2><table>{asym_head}{''.join(asym_rows)}</table>
<h2>Steps</h2>{''.join(cards)}
"""
    report = session / "report.html"
    report.write_text(page)
    return report


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--headset", help="headset IP or IP:port (default: Bonjour discovery)")
    parser.add_argument("--pc", default=PC_HOST, help="PC running the screenshot agent (default: $ALVR_FACE_PC)")
    parser.add_argument("--desktop", default=os.environ.get("ALVR_FACE_DESKTOP") or PC_HOST,
                        help="desktop tracker IP[:port] (default: $ALVR_FACE_DESKTOP, else the --pc host)")
    parser.add_argument("--pc-window", default="VRChat", help="window title substring to capture on the PC ('' = all monitors)")
    parser.add_argument("--no-pc", action="store_true", help="skip PC screenshots")
    parser.add_argument("--png", action="store_true", help="save lossless PNG frames instead of JPEG")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status")
    sub.add_parser("watch")
    sub.add_parser("recalibrate")
    snap = sub.add_parser("snap")
    snap.add_argument("label")
    snap.add_argument("--frames", type=int, default=3)
    guided = sub.add_parser("guided")
    guided.add_argument("--only", help="comma-separated groups: eyes,mouth,brows")
    guided.add_argument("--frames", type=int, default=5, help="frames per held expression")
    guided.add_argument("--settle", type=float, default=2.5, help="seconds to wait after each prompt")
    guided.add_argument("--recalibrate", action="store_true", help="resample the neutral calibration before the sequence")
    guided.add_argument("--no-say", action="store_true", help="print prompts instead of speaking them")
    guided.add_argument("--no-open", action="store_true", help="don't open the report when done")
    report = sub.add_parser("report")
    report.add_argument("session")
    agent = sub.add_parser("pc-agent")
    agent.add_argument("action", choices=["start", "stop", "status"])
    args = parser.parse_args()
    if args.pc_window == "":
        args.pc_window = None

    if args.command == "status":
        headset = Headset(args.headset)
        check_headset(headset)
        print(json.dumps(headset.status(), indent=1))
    elif args.command == "watch":
        cmd_watch(args)
    elif args.command == "recalibrate":
        Headset(args.headset).recalibrate()
        desktop_ok = DesktopTracker(args.desktop).recalibrate()
        print("Recalibration requested" + (" on the headset and the desktop tracker" if desktop_ok else "")
              + "; hold a neutral face for about two seconds.")
    elif args.command == "snap":
        cmd_snap(args)
    elif args.command == "guided":
        cmd_guided(args)
    elif args.command == "report":
        print(build_report(Path(args.session).resolve()))
    elif args.command == "pc-agent":
        pc = PcAgent(args.pc, args.pc_window, True)
        if args.action == "start":
            print("running" if pc.start() else "failed to start")
        elif args.action == "stop":
            pc.stop()
            print("stopped")
        else:
            print("running" if pc.ping() else "not running")


if __name__ == "__main__":
    main()
