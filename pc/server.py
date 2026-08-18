"""
pc/server.py
============
Desktop Pet LLM — FastAPI Server (LangGraph version)

Data flow:
    Pi (every 10s) ──POST /pi/upload──→ api_server ──fusion──→ LLM Agent
    PC (every 10s) ──POST /PC/upload──↗

Fused state format (for LLM):
{
    "device": "raspberry_pi_01",
    "timestamp": 1778571200.0,
    "emotion": {"emotion": "sad", "confidence": 0.91, "face_detected": true},
    "robot":   {"edge_danger": false, "obstacle_detected": false, "safe_distance_cm": 24.5},
    "usage":   {"current_app": "VSCode", "continuous_time": 150.0, "today_total": 2700.0},
    "voice":   {"user_speaking": false, "last_command": "move forward"}
}

How to start (from project root):
    python pc/server.py
    # or
    uvicorn pc.server:app --host 0.0.0.0 --port 8001 --reload
"""

from __future__ import annotations

import json
import logging
import sys
import os
import threading
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio

import requests
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, Literal

from pc.agent import run_agent, run_chat
from comm.auth import verify_secret, get_secret_headers, SECRET_HEADER

# ── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-20s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

# ── FastAPI ─────────────────────────────────────────────────────────────────
app = FastAPI(title="Desktop Pet LLM Server (LangGraph)", version="3.0.0")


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


# =====================================
# Pydantic Data Models (request validation)
# =====================================

class EmotionState(BaseModel):
    # DeepFace native 7 classes — agreed contract with the Vision team
    emotion: Literal["happy", "sad", "angry", "neutral", "fear", "disgust", "surprise"]
    confidence: float
    face_detected: bool


class SafetyState(BaseModel):
    edge_detected: bool
    obstacle_detected: bool
    safe_distance_cm: Optional[float] = None


class VoiceState(BaseModel):
    user_speaking: bool
    last_command: Optional[str] = None


class PCAppUsage(BaseModel):
    current_app: str
    continuous_time_minutes: float
    today_total_time_minutes: float


class PiData(BaseModel):
    """Data format for Pi POST requests"""
    device: str
    timestamp: float
    emotion: EmotionState
    safety: SafetyState
    voice: VoiceState
    app_usage: Optional[PCAppUsage] = None


class PCData(BaseModel):
    """Data format for PC POST requests"""
    device: str
    timestamp: float
    app_usage: PCAppUsage


# =====================================
# Global State Storage
# =====================================

_pi_state: dict | None = None      # Latest Pi data
_pc_state: dict | None = None      # Latest PC data
_last_signature: tuple | None = None   # Signature of the last decided state (dedup key)
_agent_lock = asyncio.Lock()       # One LLM run at a time (shared by sensor + voice paths)

# Voice chat related
_chat_history: list[dict] = []     # Chat history
_chat_lock = threading.Lock()      # Protect chat history (cross-thread)
_latest_state: dict | None = None  # Latest fused state (injected into chat context)

# Chat history persistence
_HISTORY_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "chat_history.json")


def _load_chat_history() -> list[dict]:
    """Load chat history from file (called at startup)."""
    try:
        if os.path.exists(_HISTORY_FILE):
            with open(_HISTORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                logger.info("[Server] Loaded chat history: %d messages", len(data))
                return data[-40:]  # Restore at most 20 rounds
    except Exception as e:
        logger.warning("[Server] Failed to load chat history: %s", e)
    return []


def _save_chat_history(history: list[dict]) -> None:
    """Save chat history to file (called after each chat)."""
    try:
        with open(_HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(history[-40:], f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.warning("[Server] Failed to save chat history: %s", e)


# =====================================
# Data Fusion Logic
# =====================================

def _build_fusion_state() -> dict | None:
    """
    Fuse Pi data and PC data into the unified format expected by the LLM.

    Conversion notes:
    - Pi's safety.edge_detected  → robot.edge_danger
    - PC's continuous_time_minutes → usage.continuous_time (converted to seconds)
    - PC's today_total_time_minutes → usage.today_total (converted to seconds)
    """
    if _pi_state is None:
        return None

    # Base: take Pi data directly
    emotion = _pi_state.get("emotion", {})
    safety = _pi_state.get("safe", _pi_state.get("safety", {}))
    voice = _pi_state.get("voice", {})

    # Convert safety → robot
    robot = {
        "edge_danger": safety.get("edge_detected", False),
        "obstacle_detected": safety.get("obstacle_detected", False),
        "safe_distance_cm": safety.get("safe_distance_cm"),
    }

    # Convert app_usage → usage (minutes → seconds)
    if _pc_state and "app_usage" in _pc_state:
        app = _pc_state["app_usage"]
    elif "app_usage" in _pi_state and _pi_state["app_usage"]:
        app = _pi_state["app_usage"]
    else:
        app = {}

    usage = {
        "current_app": app.get("current_app", "unknown"),
        "continuous_time": app.get("continuous_time_minutes", 0) * 60,
        "today_total": app.get("today_total_time_minutes", 0) * 60,
    }

    fusion = {
        "device": _pi_state.get("device", "raspberry_pi_01"),
        "timestamp": _pi_state.get("timestamp", 0),
        "emotion": {
            "emotion": emotion.get("emotion", "neutral"),
            "confidence": emotion.get("confidence", 0),
            "face_detected": emotion.get("face_detected", False),
        },
        "robot": robot,
        "usage": usage,
        "voice": {
            "user_speaking": voice.get("user_speaking", False),
            "last_command": voice.get("last_command"),
        },
    }

    return fusion


def _decision_signature(fusion: dict) -> tuple:
    """Decision-relevant fields only — the dedup key for triggering the LLM.

    Excludes per-upload jitter that would otherwise re-trigger a decision on
    every push: timestamp, emotion confidence, safe_distance_cm. Usage
    counters grow continuously, so they are bucketed to 300 s — the
    1800/3600/5400 thresholds are all multiples of 300, so a threshold
    crossing always changes the bucket and still triggers a decision.
    """
    emotion = fusion.get("emotion", {})
    robot = fusion.get("robot", {})
    usage = fusion.get("usage", {})
    voice = fusion.get("voice", {})
    return (
        emotion.get("emotion"),
        emotion.get("face_detected"),
        robot.get("edge_danger"),
        robot.get("obstacle_detected"),
        usage.get("current_app"),
        int((usage.get("continuous_time") or 0) // 300),
        int((usage.get("today_total") or 0) // 300),
        voice.get("user_speaking"),
    )


# ── Sensor-path voice playback ─────────────────────────────────────────────
_PI_BASE = os.getenv("PI_BASE_URL", "http://10.21.31.23:8000")
_VOICE_TOOLS = {"play_voice", "robot_speak"}
_VALID_TONES = {"normal", "friendly", "warning"}


def _play_action_on_pi(action: dict) -> None:
    """Send a voice tool's text to Pi /speak so sensor reminders are actually
    spoken. Sensor path only — the voice-chat path plays replies in
    pi/voice_loop.py, which has its own echo guard."""
    tool = action.get("tool")
    text = (action.get("result") or "").strip()
    if tool not in _VOICE_TOOLS or not text:
        return
    if text.startswith(("FAILED:", "unknown message:", "error:")):
        return
    tone = "friendly"
    if tool == "robot_speak":
        tone = action.get("args", {}).get("tone", "friendly")
        if tone not in _VALID_TONES:
            tone = "friendly"
    try:
        requests.post(
            f"{_PI_BASE}/speak",
            json={"text": text[:500], "tone": tone},
            headers=get_secret_headers(),
            timeout=35,
        )
        logger.info("[Server] Sensor reminder spoken on Pi: %s", text[:60])
    except requests.RequestException as e:
        logger.warning("[Server] Failed to play reminder on Pi: %s", e)


# ── Health Check ────────────────────────────────────────────────────────────
@app.get("/")
def health_check():
    return {
        "code": 200,
        "msg": "Desktop Pet LLM Server (LangGraph) is running",
        "pi_connected": _pi_state is not None,
        "pc_connected": _pc_state is not None,
    }


# ── Core Processing Logic ──────────────────────────────────────────────────
async def _handle_fusion() -> JSONResponse:
    """Called when fused state changes to trigger LLM Agent decision."""
    global _last_signature, _latest_state

    fusion = _build_fusion_state()
    if fusion is None:
        return JSONResponse(content={"code": 200, "msg": "Waiting for Pi data..."})

    # Update latest state (for voice chat context injection)
    _latest_state = fusion

    # State deduplication: only trigger LLM when decision-relevant fields change
    # (raw dict compare re-triggered on every upload because of timestamp jitter)
    signature = _decision_signature(fusion)
    if signature == _last_signature:
        logger.debug("[Server] Decision state unchanged, skipping decision")
        return JSONResponse(content={"code": 200, "msg": "no change"})

    # Lock: only one LLM call at a time; requests waiting for lock will have updated data
    async with _agent_lock:
        # Second dedup: may have been processed by previous request while waiting for lock
        if signature == _last_signature:
            logger.debug("[Server] Already processed while waiting for lock, skipping")
            return JSONResponse(content={"code": 200, "msg": "no change"})

        _last_signature = signature

        state_str = json.dumps(fusion, ensure_ascii=False, indent=2)
        logger.info("[Server] Fused state:\n%s", state_str)

        try:
            # Worker thread keeps the event loop responsive:
            # /voice, /transcribe and health checks keep working during decisions
            action = await asyncio.to_thread(run_agent, state_str)
            logger.info("[Server] Agent decision: %s", action)
        except Exception as e:
            logger.error("[Server] Agent execution failed: %s", e, exc_info=True)
            action = {"tool": "noop", "args": {}, "result": f"error: {e}"}

        # play_voice / robot_speak only return text — actually speak it on the
        # Pi. Still inside the lock, so the next decision waits for playback
        # and reminders can't talk over each other.
        await asyncio.to_thread(_play_action_on_pi, action)

    return JSONResponse(content={
        "code": 200,
        "msg": "Decision complete",
        "fusion_state": fusion,
        "action": action,
    })


# ── Endpoint 1: Receive Raspberry Pi Data ──────────────────────────────────
@app.post("/pi/upload")
async def upload_pi_data(data: PiData):
    """Receive status data pushed by Pi every 2 seconds (emotion + safety + voice)"""
    global _pi_state
    _pi_state = data.model_dump()

    logger.info("[Server] Received Pi data: emotion=%s, edge=%s",
                _pi_state.get("emotion", {}).get("emotion"),
                _pi_state.get("safety", {}).get("edge_detected"))

    return await _handle_fusion()


# ── Endpoint 2: Receive PC App Data ────────────────────────────────────────
@app.post("/pc/upload")
async def upload_pc_data(data: PCData):
    """Receive app usage data pushed by PC every 3 seconds"""
    global _pc_state
    _pc_state = data.model_dump()

    logger.info("[Server] Received PC data: app=%s, continuous=%.1fmin",
                _pc_state.get("app_usage", {}).get("current_app"),
                _pc_state.get("app_usage", {}).get("continuous_time_minutes", 0))

    return await _handle_fusion()


# ── Endpoint 3: Voice Chat ─────────────────────────────────────────────────
@app.post("/voice")
async def voice_command(request: Request):
    """
    Receive voice-recognized text and pass it to the Chat Agent with memory.
    Supports multi-turn conversation; the Agent can remember previous chat content and user state.

    Body: {"text": "hello"}
    """
    try:
        body = await request.json()
        text = body.get("text", "").strip()[:500]  # Truncate to prevent injection
    except Exception as e:
        return JSONResponse(status_code=400, content={"code": 400, "msg": "Invalid JSON"})

    if not text:
        return JSONResponse(status_code=400, content={"code": 400, "msg": "text must not be empty"})

    logger.info("[Server] Received voice input: %s", text)

    try:
        with _chat_lock:
            current_history = list(_chat_history)
            current_state = _latest_state

        # Same lock as the sensor path: one LLM at a time, so a sensor
        # reminder and a chat reply can't be decided (and spoken) in parallel
        async with _agent_lock:
            action, updated_history = await asyncio.to_thread(
                run_chat, text, current_history, current_state
            )

        with _chat_lock:
            _chat_history[:] = updated_history
            _save_chat_history(updated_history)

        logger.info("[Server] Chat reply: %s", action.get("result", ""))
    except Exception as e:
        logger.error("[Server] Chat execution failed: %s", e, exc_info=True)
        action = {"tool": "noop", "args": {}, "result": f"error: {e}"}

    # Decide which text to play to avoid duplication:
    # - If LLM called a voice tool (play_voice/robot_speak) → only play tool result
    # - If LLM didn't call a voice tool (pure chat/noop) → play LLM natural language reply
    tool = action.get("tool", "noop")
    tool_result = action.get("result", "")
    llm_reply = action.get("speak_text", "")
    voice_tools = {"play_voice", "robot_speak"}

    if tool in voice_tools:
        speak_text = tool_result
    else:
        speak_text = llm_reply

    logger.info("[Server] speak_text='%s' (tool=%s, tool_result='%s', llm_reply='%s')",
                speak_text, tool, tool_result[:50], llm_reply[:50])

    return JSONResponse(content={
        "code": 200,
        "msg": "Chat complete",
        "speak_text": speak_text,
        "action": action,
    })


# ── Endpoint 4: Speech Recognition (receive audio, return text) ─────────────
@app.post("/transcribe")
async def transcribe_audio(request: Request):
    """
    Receive audio recorded by Pi (base64 WAV), recognize with Whisper, return text.

    Body: {"audio": "<base64-encoded WAV data>", "sample_rate": 16000}
    Returns: {"text": "recognized text"}
    """
    import base64
    import tempfile

    try:
        body = await request.json()
        audio_b64 = body.get("audio", "")
    except Exception:
        return JSONResponse(status_code=400, content={"code": 400, "msg": "Invalid JSON"})

    if not audio_b64:
        return JSONResponse(status_code=400, content={"code": 400, "msg": "audio must not be empty"})

    try:
        # base64 → WAV bytes (Pi sends complete WAV with header)
        audio_bytes = base64.b64decode(audio_b64)

        # Write WAV file directly for Whisper (no numpy conversion to avoid header being treated as data)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp_path = f.name
            f.write(audio_bytes)

        # Whisper recognition
        from voice.stt import _load_model
        model = _load_model()
        result = model.transcribe(tmp_path, language="zh", fp16=False)
        text = result["text"].strip()

        # Cleanup
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

        logger.info("[Server] STT recognized: %s", text)
        return JSONResponse(content={"code": 200, "text": text})

    except Exception as e:
        logger.error("[Server] STT failed: %s", e, exc_info=True)
        return JSONResponse(status_code=500, content={"code": 500, "msg": f"STT failed: {e}"})


# ── Load chat history at startup ───────────────────────────────────────────
@app.on_event("startup")
async def _on_startup():
    """Load chat history after FastAPI starts."""
    _chat_history[:] = _load_chat_history()
    logger.info("[Server] Chat history loaded (%d messages)", len(_chat_history))


# ── Entry Point ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("   Desktop Pet LLM Server  (LangGraph v3)")
    print(f"   Listening: http://0.0.0.0:8001")
    print("   Endpoints: POST /pi/upload    (Raspberry Pi data)")
    print("              POST /pc/upload    (PC app data)")
    print("              POST /voice        (text chat)")
    print("              POST /transcribe   (audio → text)")
    print("   Press Ctrl+C to stop")
    print("=" * 55)
    uvicorn.run("pc.server:app", host="0.0.0.0", port=8001, reload=False)
