"""
pi_server.py
============
Server running on Raspberry Pi.
Acts as an execution node (Hardware Executor), listening for HTTP commands from the PC
(via mcp/executor.py) to control real hardware (play sound, control motors, change screen expressions, etc.).

How to start:
    uvicorn pi_server:app --host 0.0.0.0 --port 8000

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
import logging
import os
import re
import subprocess
import tempfile
import threading
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Literal

from comm.auth import verify_secret, SECRET_HEADER
from comm.expressions import ExpressionName
from pi import expression_display
from voice import dialogue as voice_dialogue

# ── Logging Configuration ───────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [Pi] %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── FastAPI Application ────────────────────────────────────────────────────
app = FastAPI(title="Pi Hardware Server", version="1.0.0")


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


class SpeakRequest(BaseModel):
    text: str
    tone: Literal["normal", "friendly", "warning"] = "normal"
    voice: str = ""  # B8: edge-tts voice name override, e.g. "en-US-GuyNeural"
    rate: str = ""   # B8: edge-tts/espeak-ng speed override, e.g. "+10%" / "-20%"

    def __init__(self, **data):
        if "text" in data:
            data["text"] = str(data["text"]).strip()[:500]  # Truncate to prevent injection
        if "voice" in data:
            data["voice"] = str(data["voice"]).strip()[:60]  # Truncate; any name is passed through as-is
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

    def __init__(self, **data):
        if "duration" in data:
            data["duration"] = max(0.1, min(float(data["duration"]), 30.0))
        if "speed" in data:
            data["speed"] = max(0.0, min(float(data["speed"]), 1.0))
        super().__init__(**data)

class StopRequest(BaseModel):
    emergency: bool = False

class ExpressionRequest(BaseModel):
    type: ExpressionName

class WarnRequest(BaseModel):
    level: Literal["low", "medium", "high"] = "low"

class ComfortRequest(BaseModel):
    emotion: Literal["sad", "stressed"] = "sad"

class WakePrefixRequest(BaseModel):
    """Pushed by the PC console when the operator saves the bot-name field.
    The Pi's voice_loop reads voice.dialogue.WAKE_PREFIX on every wake-word
    check, so the new value takes effect on the next utterance without a
    process restart."""
    wake_prefix: str

# ── Route Definitions ───────────────────────────────────────────────────────

@app.get("/")
def health_check():
    """Root path: used for network liveness check (e.g., PC-side ping_pi)"""
    return {"status": "ok", "msg": "Pi Hardware Server is running"}

# ── TTS Implementation ─────────────────────────────────────────────────────

# tone → espeak-ng speed mapping (default speed 175 wpm)
_ESPEAK_RATE = {"normal": 150, "friendly": 130, "warning": 175}


def _speak_espeak(text: str, tone: str = "normal", rate: str = "") -> None:
    """Synthesize and play locally with espeak-ng (offline, most reliable).

    espeak-ng has no equivalent of edge-tts named voices, so `voice` is not
    accepted here (the caller ignores it for this path). `rate`, if given, is
    a signed percentage (already validated by SpeakRequest) applied on top of
    the tone's base speed, e.g. "+10%" on a 150wpm base → 165wpm.
    """
    base_speed = _ESPEAK_RATE.get(tone, 150)
    speed = base_speed
    if rate:
        pct = int(rate[:-1])  # strip trailing '%'; sign is preserved
        speed = max(1, round(base_speed * (1 + pct / 100)))
    # -v en-us → English voice
    # -s <rate> → speed (words per minute)
    # -a 180   → volume (0-200)
    result = subprocess.run(
        ["espeak-ng", "-v", "en-us", "-s", str(speed), "-a", "180", text],
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"espeak-ng failed: {result.stderr.decode()}")


async def _speak_edge_async(text: str, tone: str = "normal", voice: str = "", rate: str = "") -> None:
    """Cloud synthesis with edge-tts → sox adds cute robot sound effect → play"""
    import edge_tts  # Import only when needed

    # Simulate Rocky's voice from "Project Hail Mary": neutral + chord resonance + synthetic texture
    # Yunxi (male voice) as base, rely on sox pitch-shifting for neutralization + chorus for chord layering
    # B8: an explicit `voice` from the request overrides the env/default; empty keeps prior behavior.
    voice = voice or os.getenv("TTS_VOICE", "en-US-GuyNeural")
    # Slow and steady speech rate (Rocky speaks calmly)
    rate_map = {"normal": "-8%", "friendly": "-10%", "warning": "+2%"}
    vol_map  = {"normal": "+0%", "friendly": "+0%",  "warning": "+15%"}
    pitch_map = {"normal": "+0Hz", "friendly": "+0Hz", "warning": "+0Hz"}
    # B8: an explicit `rate` from the request overrides the tone-based default; empty keeps prior behavior.
    rate = rate or rate_map.get(tone, "+8%")

    communicate = edge_tts.Communicate(
        text=text,
        voice=voice,
        rate=rate,
        volume=vol_map.get(tone, "+0%"),
        pitch=pitch_map.get(tone, "+15Hz"),
    )

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        tmp_path = f.name
    wav_path = tmp_path.replace(".mp3", ".wav")
    robot_path = tmp_path.replace(".mp3", "_robot.wav")

    try:
        await communicate.save(tmp_path)

        # Use sox to add cute robot sound effect:
        #   pitch 250   → overall pitch shift (cuter)
        #   echo 0.8 0.7 6 0.4 → slight metallic echo (robot feel)
        #   treble +3   → boost high frequencies (crisper, bouncy)
        has_sox = subprocess.run(
            ["which", "sox"], capture_output=True
        ).returncode == 0

        if has_sox:
            # MP3 → WAV (for sox processing)
            subprocess.run(
                ["mpg123", "-q", "-w", wav_path, tmp_path],
                check=True, capture_output=True,
            )
            # Rocky sound chain: pitch shift neutralization → chorus (chord layering) → reverb (spatial resonance) → high-freq clarity
            subprocess.run(
                ["sox", wav_path, robot_path,
                 "pitch", "150",
                 "chorus", "0.5", "0.9", "50", "0.4", "0.25", "2", "-t",
                           "60", "0.32", "0.4", "1.3", "-s",
                 "reverb", "50",
                 "treble", "+2",
                 "gain", "-n", "-2"],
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


def _tts(text: str, tone: str = "normal", voice: str = "", rate: str = "") -> dict:
    """
    TTS dispatch function (explicit dependency injection strategy):
    1. Try edge-tts first (better English quality, needs network + mpg123)
    2. Fall back to espeak-ng (local offline, pre-installed on Pi)
    """
    # Option A: edge-tts
    try:
        import edge_tts  # noqa: F401
        result = subprocess.run(["which", "mpg123"], capture_output=True)
        if result.returncode == 0:
            # edge-tts is async; use asyncio.run() in sync route
            asyncio.run(_speak_edge_async(text, tone, voice, rate))
            logger.info("[TTS] Played successfully with edge-tts")
            return {"status": "success", "engine": "edge-tts"}
    except ImportError:
        logger.debug("[TTS] edge-tts not installed, falling back to espeak-ng")
    except Exception as e:
        logger.warning("[TTS] edge-tts failed (%s), falling back to espeak-ng", e)

    # Option B: espeak-ng (voice is ignored here; see _speak_espeak docstring)
    try:
        _speak_espeak(text, tone, rate)
        logger.info("[TTS] Played successfully with espeak-ng")
        return {"status": "success", "engine": "espeak-ng"}
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="TTS engine unavailable: please install espeak-ng on Pi (sudo apt-get install -y espeak-ng)",
        )
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=f"espeak-ng error: {e}")


# Serialize playback: concurrent /speak requests (sensor reminder + chat reply)
# queue up instead of talking over each other
_speak_lock = threading.Lock()

# FastAPI runs synchronous routes in a thread pool. Keep complete framebuffer
# writes serialized so concurrent expression requests cannot interleave frames.
_expression_lock = threading.Lock()


@app.post("/speak")
def handle_speak(req: SpeakRequest):
    logger.info(f"🔊 Speaking [{req.tone}]: {req.text}")
    with _speak_lock:
        result = _tts(req.text, req.tone, req.voice, req.rate)
    return {"action": "speak", **result}

@app.post("/move")
def handle_move(req: MoveRequest):
    logger.info(f"🤖 Moving: direction={req.direction}, duration={req.duration}s, speed={req.speed}")
    # TODO: Call Pi motor driver GPIO control code here
    return {"status": "success", "action": "move"}

@app.post("/stop")
def handle_stop(req: StopRequest):
    logger.info(f"⏹ Stopping: emergency={req.emergency}")
    # TODO: Call motor brake/stop logic here
    return {"status": "success", "action": "stop"}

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

@app.post("/app/setting/wake_prefix")
def handle_set_wake_prefix(req: WakePrefixRequest):
    """Receive the current bot-name from the PC console.

    The Pi's voice_loop reads ``voice.dialogue.WAKE_PREFIX`` on every
    wake-word check, so updating the module value here is enough — the
    next utterance picks it up without restarting voice_loop.
    """
    try:
        stored = voice_dialogue.set_wake_prefix(req.wake_prefix)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    logger.info(f"🏷  Wake prefix updated to {stored!r} (from PC)")
    return {
        "status": "success",
        "action": "set_wake_prefix",
        "wake_prefix": stored,
    }

if __name__ == "__main__":
    import uvicorn
    # Note: listen on 0.0.0.0 to allow LAN/Tailscale access, must not be 127.0.0.1
    # Port stays 8000, matching PI_ADDRESS on the PC side
    port = int(os.getenv("PORT", 8000))
    logger.info(f"Starting Pi Hardware Server on 0.0.0.0:{port}...")
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=True)
