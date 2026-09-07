"""
pi/server.py
============
Server running on the Raspberry Pi.
Acts as the execution node (hardware executor): it listens for HTTP commands from
the PC (pc/tools.py, pc/server.py, pc/console.py) and drives the hardware
(speech, motors, screen expressions).

How to start:
    python pi/start.py            # server + sensor push + voice loop
    uvicorn pi.server:app --host 0.0.0.0 --port 8000   # server only

Speech (/speak): the voice recipe (neural voice, pacing, sox effects, espeak-ng
fallback) is the active TTS_PROFILE from voice/profiles.py; the request may carry
the language ("en" / "zh") so a Chinese reply is read by a Chinese-capable voice,
and when it does not, the language is inferred from the text. When the request
carries a voice_key and a pre-rendered clip for it exists in the voice library
(pi/voices or PET_VOICE_LIBRARY, built with scripts/build_voice_library.py) whose
recorded text, tone and profile match, the clip is played instead of synthesizing;
any mismatch falls back to live synthesis.

Audio dependency installation (on Raspberry Pi OS):
    sudo apt update
    sudo apt install -y python3-venv python3-dev build-essential \
        portaudio19-dev libportaudio2 alsa-utils \
        espeak-ng mpg123 sox libsox-fmt-all

    # From the repository root, inside the Pi virtual environment:
    python -m pip install -r pi/requirements.txt

    espeak-ng provides offline TTS. edge-tts + mpg123 provides higher-quality
    online TTS. sox is used for audio effects, and PortAudio is required by
    sounddevice for microphone capture.
"""

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
import re
import subprocess
import tempfile
import threading
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(REPOSITORY_ROOT, ".env"))

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Literal

from comm.auth import verify_secret, SECRET_HEADER
from comm.expressions import ExpressionName
from pi import expression_display
from pi.motion_serial import (
    MotionCommandRejected,
    MotionTransportError,
    SerialMotionBridge,
)
from voice.dialogue import normalize_language, text_language
from voice.profiles import active_profile, edge_params, espeak_command, sox_command

# ── Logging Configuration ───────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [Pi] %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

_motion_bridge = SerialMotionBridge.from_env()
_TURN_90_SECONDS = max(
    0.1, min(float(os.getenv("MOTION_TURN_90_SECONDS", "1.0")), 7.5)
)
_TURN_SPEED = 0.8


@asynccontextmanager
async def lifespan(_app: FastAPI):
    legacy_override = os.getenv("MOTION_BOUNDARY_SECONDS", "").strip()
    length_override = os.getenv(
        "MOTION_BOUNDARY_LENGTH_SECONDS", legacy_override
    ).strip()
    width_override = os.getenv(
        "MOTION_BOUNDARY_WIDTH_SECONDS", legacy_override or length_override
    ).strip()
    if length_override or width_override:
        try:
            length_seconds = float(length_override or width_override)
            width_seconds = float(width_override or length_override)
            if (
                not 1.0 <= length_seconds <= 3600.0
                or not 1.0 <= width_seconds <= 3600.0
            ):
                raise ValueError("must be between 1 and 3600")
            await asyncio.to_thread(
                _motion_bridge.set_boundary, length_seconds, width_seconds
            )
            logger.info(
                "[Motion] Applied .env boundary override: length=%.3fs width=%.3fs",
                length_seconds,
                width_seconds,
            )
        except (ValueError, MotionTransportError) as exc:
            # Motion remains usable even if the optional override is invalid or
            # the ESP32 is temporarily unavailable during Pi server startup.
            logger.warning("[Motion] Boundary override was not applied: %s", exc)
    try:
        yield
    finally:
        _motion_bridge.close()


# ── FastAPI Application ────────────────────────────────────────────────────
app = FastAPI(title="Pi Hardware Server", version="1.0.0", lifespan=lifespan)


# ── Auth Middleware ─────────────────────────────────────────────────────────
@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    """All POST requests must carry the X-Pet-Secret header. GET / health check is allowed."""
    if request.method == "POST":
        secret = request.headers.get(SECRET_HEADER)
        if not verify_secret(secret):
            return JSONResponse(
                status_code=401,
                content={"code": 401, "msg": "Unauthorized: invalid or missing X-Pet-Secret"},
            )
    return await call_next(request)


# ── Request Models (enum validation + parameter bounds) ─────────────────────

# B8: rate must be empty or a signed percentage like +10% / -20% (mirrors
# pc/console_state.py's _RATE_RE, which is the same contract on the PC side).
_RATE_RE = re.compile(r"^[+-]\d{1,3}%$")
# voice_key names a file in the voice library, so it is restricted to a safe charset.
_VOICE_KEY_RE = re.compile(r"^[a-z0-9_]{1,32}$")


class SpeakRequest(BaseModel):
    text: str
    tone: Literal["normal", "friendly", "warning"] = "normal"
    voice: str = ""  # B8: edge-tts voice name override, e.g. "en-US-GuyNeural"
    rate: str = ""   # B8: edge-tts/espeak-ng speed override, e.g. "+10%" / "-20%"
    voice_key: str = ""  # optional pre-rendered clip key (play_voice message); unknown keys are ignored
    language: str = ""   # "en" / "zh"; empty (or unrecognised) → inferred from the text

    def __init__(self, **data):
        if "text" in data:
            data["text"] = str(data["text"]).strip()[:500]  # Truncate to prevent injection
        if "voice_key" in data:
            key = str(data["voice_key"] or "").strip().lower()   # None → no key
            data["voice_key"] = key if _VOICE_KEY_RE.match(key) else ""
        if "voice" in data:
            data["voice"] = str(data["voice"] or "").strip()[:60]  # Truncate; None → default voice
        if "language" in data:
            # Loose tags ("zh-CN", "english") are accepted; anything else is
            # dropped so handle_speak falls back to the language of the text.
            data["language"] = normalize_language(data["language"])
        if "rate" in data:
            rate = str(data["rate"]).strip()
            if rate and not _RATE_RE.match(rate):
                # Older/other PC versions may send odd values; be lenient and drop them
                # silently instead of failing the whole request (unlike the strict PC-side
                # settings validator, which rejects bad input outright).
                rate = ""
            data["rate"] = rate
        super().__init__(**data)

class MoveRequest(BaseModel):
    direction: Literal["forward", "backward", "left", "right"]
    duration: float = 1.0
    speed: float = 0.5
    # 0 keeps legacy/manual time-based turns but marks heading unreliable.
    # PC motion tools send 1 (90°), 2 (180°), or 4 (360°).
    quarter_turns: Literal[0, 1, 2, 4] = 0

    def __init__(self, **data):
        if "duration" in data:
            data["duration"] = max(0.1, min(float(data["duration"]), 30.0))
        if "speed" in data:
            data["speed"] = max(0.0, min(float(data["speed"]), 1.0))
        super().__init__(**data)
        if self.direction in {"forward", "backward"} and self.quarter_turns:
            raise ValueError("quarter_turns must be 0 for forward/backward")

class StopRequest(BaseModel):
    emergency: bool = False

class MotionBoundaryRequest(BaseModel):
    length_seconds: float = 100.0
    width_seconds: float = 100.0

    def __init__(self, **data):
        # Accept the previous square-boundary request during rolling upgrades.
        legacy = data.pop("boundary_seconds", None)
        fallback = 100.0 if legacy is None else legacy
        length = float(data.get("length_seconds", fallback))
        width = float(data.get("width_seconds", fallback if legacy is not None else length))
        if not 1.0 <= length <= 3600.0 or not 1.0 <= width <= 3600.0:
            raise ValueError("length_seconds and width_seconds must be between 1 and 3600")
        data["length_seconds"] = length
        data["width_seconds"] = width
        super().__init__(**data)

class ExpressionRequest(BaseModel):
    type: ExpressionName

class WarnRequest(BaseModel):
    level: Literal["low", "medium", "high"] = "low"

class ComfortRequest(BaseModel):
    emotion: Literal["sad", "stressed"] = "sad"

# ── Route Definitions ───────────────────────────────────────────────────────

@app.get("/")
def health_check():
    """Root path: used for network liveness check (e.g., PC-side ping_pi)"""
    return {"status": "ok", "msg": "Pi Hardware Server is running"}


@app.get("/motion/status")
def motion_status():
    """Report live ESP32 heading, simulated position and edge distances."""
    try:
        hardware = _motion_bridge.query_status()
    except MotionTransportError as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "esp32_unavailable",
                "message": str(exc),
                "motion": _motion_bridge.status(),
            },
        ) from exc
    return {
        "status": "ok",
        "motion": _motion_bridge.status(),
        "hardware": hardware,
    }


@app.post("/motion/config")
def configure_motion_boundary(req: MotionBoundaryRequest):
    """Update both ESP32 simulated desk dimensions and persist them."""
    try:
        ack = _motion_bridge.set_boundary(req.length_seconds, req.width_seconds)
    except MotionCommandRejected as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": exc.code, "message": exc.raw},
        ) from exc
    except MotionTransportError as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "esp32_unavailable",
                "message": str(exc),
                "motion": _motion_bridge.status(),
            },
        ) from exc
    applied_length = req.length_seconds
    applied_width = req.width_seconds
    if len(ack.fields) >= 2:
        try:
            applied_length = float(ack.fields[0])
            applied_width = float(ack.fields[1])
        except ValueError:
            pass
    return {
        "status": "success",
        "action": "configure_motion_boundary",
        "length_seconds": applied_length,
        "width_seconds": applied_width,
        "esp32_ack": ack.raw,
    }

# ── TTS Implementation ─────────────────────────────────────────────────────

def _speak_espeak(text: str, tone: str = "normal", rate: str = "", language: str = "en") -> None:
    """Synthesize and play locally with espeak-ng (offline, most reliable).

    espeak-ng has no equivalent of edge-tts named voices, so `voice` is not
    accepted here (the caller ignores it for this path). `rate`, if given, is
    a signed percentage (already validated by SpeakRequest) applied on top of
    the active profile's base speed for the tone, e.g. "+10%" on 150 wpm → 165 wpm.
    `language` picks the profile's espeak voice ("en" → en-us, "zh" → cmn).
    """
    result = subprocess.run(
        espeak_command(active_profile(), text, tone, rate, language),
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"espeak-ng failed: {result.stderr.decode()}")


async def _speak_edge_async(
    text: str, tone: str = "normal", voice: str = "", rate: str = "", language: str = "en",
) -> None:
    """Cloud synthesis with edge-tts → sox adds cute robot sound effect → play"""
    import edge_tts  # Import only when needed

    # The neural voice and per-tone rate/volume/pitch come from the active
    # TTS_PROFILE (voice/profiles.py); an explicit request voice/rate (console B8)
    # overrides the profile, unless the voice cannot speak `language`.
    profile = active_profile()
    communicate = edge_tts.Communicate(text=text, **edge_params(profile, tone, voice, rate, language))

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        tmp_path = f.name
    wav_path = tmp_path.replace(".mp3", ".wav")
    robot_path = tmp_path.replace(".mp3", "_robot.wav")

    try:
        await communicate.save(tmp_path)

        # sox post-processing; the effect chain is part of the profile
        has_sox = subprocess.run(
            ["which", "sox"], capture_output=True
        ).returncode == 0

        if has_sox:
            # MP3 → WAV (for sox processing)
            subprocess.run(
                ["mpg123", "-q", "-w", wav_path, tmp_path],
                check=True, capture_output=True,
            )
            subprocess.run(
                sox_command(profile, wav_path, robot_path),
                check=True, capture_output=True,
            )
            # Play processed audio
            subprocess.run(
                ["aplay", robot_path],
                check=True, capture_output=True,
            )
        else:
            # No sox, play original audio directly
            subprocess.run(
                ["mpg123", "-q", tmp_path],
                check=True, capture_output=True,
            )
    finally:
        for p in (tmp_path, wav_path, robot_path):
            try:
                os.unlink(p)
            except OSError:
                pass


def _tts(text: str, tone: str = "normal", voice: str = "", rate: str = "", language: str = "en") -> dict:
    """
    TTS dispatch function (explicit dependency injection strategy):
    1. Try edge-tts first (better quality, needs network + mpg123)
    2. Fall back to espeak-ng (local offline, pre-installed on Pi)

    `language` ("en" / "zh") selects the voice both engines speak with.
    """
    # Option A: edge-tts
    try:
        import edge_tts  # noqa: F401
        result = subprocess.run(["which", "mpg123"], capture_output=True)
        if result.returncode == 0:
            # edge-tts is async; use asyncio.run() in sync route
            asyncio.run(_speak_edge_async(text, tone, voice, rate, language))
            logger.info("[TTS] Played successfully with edge-tts")
            return {"status": "success", "engine": "edge-tts"}
    except ImportError:
        logger.debug("[TTS] edge-tts not installed, falling back to espeak-ng")
    except Exception as e:
        logger.warning("[TTS] edge-tts failed (%s), falling back to espeak-ng", e)

    # Option B: espeak-ng (voice is ignored here; see _speak_espeak docstring)
    try:
        _speak_espeak(text, tone, rate, language)
        logger.info("[TTS] Played successfully with espeak-ng")
        return {"status": "success", "engine": "espeak-ng"}
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="TTS engine unavailable: please install espeak-ng on Pi (sudo apt-get install -y espeak-ng)",
        )
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=f"espeak-ng error: {e}")


# ── Voice library: pre-rendered clips (scripts/build_voice_library.py) ──────
# A clip is played only when the request's voice_key exists in manifest.json,
# the manifest text equals the text being spoken (so changed sit thresholds
# never play stale wording) and the clip was rendered with the active profile.
VOICE_LIBRARY_DIR = os.getenv(
    "PET_VOICE_LIBRARY",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "voices"),
)
_manifest_cache = {"mtime": None, "data": {}}


def _load_manifest() -> dict:
    path = os.path.join(VOICE_LIBRARY_DIR, "manifest.json")
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return {}
    if _manifest_cache["mtime"] != mtime:
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError) as exc:
            logger.warning("[Voice library] cannot read %s: %s", path, exc)
            data = {}
        _manifest_cache["mtime"] = mtime
        _manifest_cache["data"] = data if isinstance(data, dict) else {}
    return _manifest_cache["data"]


def library_clip(key: str, text: str, tone: str = "friendly") -> "str | None":
    """Path of the pre-rendered clip for ``key`` if its text, tone and profile all match."""
    if not key or not _VOICE_KEY_RE.match(key):
        return None
    manifest = _load_manifest()
    if manifest.get("profile") != active_profile().name or manifest.get("tone") != tone:
        return None
    entry = (manifest.get("clips") or {}).get(key)
    if not isinstance(entry, dict) or (entry.get("text") or "").strip() != text.strip():
        return None
    filename = os.path.basename(str(entry.get("file") or f"{key}.wav"))
    path = os.path.join(VOICE_LIBRARY_DIR, filename)
    return path if os.path.isfile(path) else None


def _play_clip(path: str) -> None:
    subprocess.run(["aplay", "-q", path], check=True, capture_output=True)


# Serialize playback: concurrent /speak requests (sensor reminder + chat reply)
# queue up instead of talking over each other
_speak_lock = threading.Lock()


@app.get('/speech/status')
def speech_status():
    """Let the microphone process suppress echo from PC-owned playback."""
    return {'playing': _speak_lock.locked()}

# FastAPI runs synchronous routes in a thread pool. Keep complete framebuffer
# writes serialized so concurrent expression requests cannot interleave frames.
_expression_lock = threading.Lock()


@app.post("/speak")
def handle_speak(req: SpeakRequest):
    # The PC sends the language it recognised; older builds do not, so fall back
    # to reading it off the text itself.
    language = req.language or text_language(req.text)
    logger.info(f"🔊 Speaking [{req.tone}/{language}]: {req.text}")
    with _speak_lock:
        # Pre-rendered clip first, but only when the request carries no voice/rate
        # override, so a console-selected voice is never silently ignored.
        clip = library_clip(req.voice_key, req.text, req.tone) if not (req.voice or req.rate) else None
        if clip:
            try:
                _play_clip(clip)
                return {"action": "speak", "status": "success", "engine": "voice-library"}
            except Exception as exc:  # noqa: BLE001 - fall back to live synthesis
                logger.warning("[Voice library] %s failed (%s); falling back to TTS", clip, exc)
        result = _tts(req.text, req.tone, req.voice, req.rate, language)
    return {"action": "speak", **result}

@app.post("/move")
def handle_move(req: MoveRequest):
    # Pi is authoritative for calibrated turns. A caller cannot claim a 90°
    # turn while supplying an unrelated duration or speed.
    duration = req.duration
    speed = req.speed
    if req.direction in {"left", "right"} and req.quarter_turns:
        duration = round(_TURN_90_SECONDS * req.quarter_turns, 3)
        speed = _TURN_SPEED
    logger.info(
        "🤖 Moving: direction=%s, duration=%ss, speed=%s, quarter_turns=%s",
        req.direction, duration, speed, req.quarter_turns,
    )
    try:
        ack = _motion_bridge.move(
            req.direction, duration, speed, req.quarter_turns,
        )
    except MotionCommandRejected as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "code": exc.code,
                "message": exc.raw,
                "motion": _motion_bridge.status(),
            },
        ) from exc
    except MotionTransportError as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "esp32_unavailable",
                "message": str(exc),
                "motion": _motion_bridge.status(),
            },
        ) from exc

    response = {
        "status": "success",
        "action": "move",
        "direction": req.direction,
        "duration": duration,
        "speed": speed,
        "quarter_turns": req.quarter_turns,
        "esp32_ack": ack.raw,
    }
    # MOVE ACK fields: direction, effective duration, speed, predicted remaining,
    # and the number of calibrated quarter turns.
    if len(ack.fields) >= 4:
        try:
            response["duration"] = float(ack.fields[1])
            response["remaining_after_move_seconds"] = float(ack.fields[3])
        except ValueError:
            pass
    if len(ack.fields) >= 5:
        try:
            response["quarter_turns"] = int(ack.fields[4])
        except ValueError:
            pass
    if response.get("remaining_after_move_seconds") == -1.0:
        response["remaining_after_move_seconds"] = None
    return response

@app.post("/stop")
def handle_stop(req: StopRequest):
    logger.info(f"⏹ Stopping: emergency={req.emergency}")
    try:
        ack = _motion_bridge.stop(req.emergency)
    except MotionCommandRejected as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": exc.code, "message": exc.raw},
        ) from exc
    except MotionTransportError as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "esp32_unavailable",
                "message": str(exc),
                "motion": _motion_bridge.status(),
            },
        ) from exc
    return {
        "status": "success",
        "action": "stop",
        "emergency": req.emergency,
        "esp32_ack": ack.raw,
    }


@app.post("/set_expression")
def handle_expression(req: ExpressionRequest):
    logger.info(f"😀 Setting expression: {req.type}")
    try:
        with _expression_lock:
            expression_display.display_expression(req.type)
    except expression_display.DisplayError as exc:
        logger.exception("Failed to display expression %s", req.type)
        raise HTTPException(
            status_code=503,
            detail=f"Expression display unavailable: {exc}",
        ) from exc
    return {
        "status": "success",
        "action": "set_expression",
        "type": req.type,
    }

@app.post("/warn")
def handle_warn(req: WarnRequest):
    logger.info(f"⚠️ Issuing warning: level={req.level}")
    # TODO: Play alert sound or flash red light
    return {"status": "success", "action": "warn"}

@app.post("/comfort")
def handle_comfort(req: ComfortRequest):
    logger.info(f"💙 Comforting user: emotion={req.emotion}")
    # TODO: Play gentle animation or healing sound effect
    return {"status": "success", "action": "comfort"}

if __name__ == "__main__":
    import uvicorn
    # Note: listen on 0.0.0.0 to allow LAN/Tailscale access, must not be 127.0.0.1
    # Port stays 8000, matching PI_ADDRESS on the PC side
    port = int(os.getenv("PORT", 8000))
    logger.info(f"Starting Pi Hardware Server on 0.0.0.0:{port}...")
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=True)
