from __future__ import annotations
"""
pc/server.py
============
Desktop Pet LLM — FastAPI Server (LangGraph version)

Data flow:
    Pi (every 10s) ──POST /pi/upload──→ api_server ──fusion──→ LLM Agent
    PC (every 10s) ──POST /pc/upload──↗

Fused state format (for LLM):
{
    "device": "raspberry_pi_01",
    "timestamp": 1778571200.0,
    "emotion": {"emotion": "happy", "confidence": 0.91, "face_detected": true},
    "presence": {"user_absent_s": 0, "engagement_threshold_s": 900, "active_camera": "pc_camera"},
    "robot":   {"edge_danger": false, "obstacle_detected": false, "safe_distance_cm": 24.5},
    "usage":   {"current_app": "VSCode", "continuous_time": 150.0, "today_total": 2700.0},
    "voice":   {"user_speaking": false, "last_command": "move forward"}
}

How to start (from project root):
    python P/server.py
    # or
    uvicorn PC.server:app --host 0.0.0.0 --port 8000 --reload
"""

import json
import logging
import re
import sys
import os
import threading
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio

import requests
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Optional, Literal

from comm.auth import get_secret_headers, verify_secret, SECRET_HEADER
from comm.vision_state import normalize_vision_snapshot
from pc import console_state
from pc.camera_failover import CameraFailover
from pc.console import router as console_router
from voice.dialogue import normalize_language, text_language

load_dotenv()

_STOP_COMMAND_RE = re.compile(
    r"紧急停止|停下|停止|\b(?:emergency\s+stop|stop|halt)\b",
    flags=re.IGNORECASE,
)
_NEGATED_STOP_RE = re.compile(
    r"不要停|别停|\b(?:don't|do\s+not|never)\s+(?:stop|halt)\b",
    flags=re.IGNORECASE,
)


def run_agent(state_str: str) -> dict:
    """Lazy import keeps LLM_DRY_RUN usable without an API key/client setup."""
    from pc.agent import run_agent as _run_agent
    return _run_agent(state_str)


def preview_agent_decision(state_str: str) -> dict:
    """Load the one-shot real-LLM preview path only when preview is used."""
    from pc.agent import preview_agent_decision as _preview_agent_decision
    return _preview_agent_decision(state_str)


def run_chat(text: str, history: list[dict], sensor_state: dict | None = None,
             language: str | None = None):
    """Load the chat agent only when the voice endpoint is actually used."""
    from pc.agent import run_chat as _run_chat
    return _run_chat(text, history, sensor_state, language)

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
app.include_router(console_router)   # /app/* web console (see docs/console_api.md)


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def select_llm_mode(dry_run: bool, preview: bool) -> str:
    """Resolve mode deterministically; the safest no-cloud mode wins."""
    if dry_run:
        return "dry_run"
    if preview:
        return "preview"
    return "normal"


LLM_DRY_RUN = _env_bool("LLM_DRY_RUN", False)
LLM_PREVIEW_MODE = _env_bool("LLM_PREVIEW_MODE", False)
LLM_MODE = select_llm_mode(LLM_DRY_RUN, LLM_PREVIEW_MODE)
LLM_MIN_INTERVAL_SECONDS = max(
    0.0, float(os.getenv("LLM_MIN_INTERVAL_SECONDS", "300"))
)
VISION_STALE_AFTER_SECONDS = max(
    0.0, float(os.getenv("VISION_STALE_AFTER_SECONDS", "5"))
)
USAGE_STALE_AFTER_SECONDS = max(
    0.0, float(os.getenv("USAGE_STALE_AFTER_SECONDS", "15"))
)


def current_llm_mode() -> str:
    """Return the active mode (kept dynamic so configuration tests stay simple)."""
    return select_llm_mode(LLM_DRY_RUN, LLM_PREVIEW_MODE)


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


class VisionState(BaseModel):
    """Device-independent live Vision snapshot uploaded by a local adapter."""

    schema_version: Literal[1] = 1
    source: str
    captured_at: float
    sequence: int = Field(ge=0)
    face_detected: bool
    dominant_emotion: Optional[
        Literal["happy", "sad", "angry", "neutral", "fear", "disgust", "surprise"]
    ] = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    emotions: dict[str, float] = Field(default_factory=dict)
    observation_window_s: float = Field(default=0.0, ge=0.0)
    detector_status: Literal["ok", "no_face", "camera_error", "detector_error"]
    error_message: Optional[str] = None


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
    per_app_today_minutes: Optional[dict[str, float]] = None   # D1, older clients omit it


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

_pi_state: dict | None = None      # Latest Pi safety/voice + legacy emotion data
_pc_state: dict | None = None      # Latest PC usage data
_pi_last_ts: float | None = None   # Last /pi/upload arrival (console A1 online light)
_pc_last_ts: float | None = None   # Last /pc/upload arrival
# Per-source vision slots: two cameras can never overwrite each other, and the
# failover arbiter alone decides which slot feeds the fused state.
_vision_states: dict[str, dict] = {}
_failover = CameraFailover(time.time())
_last_signature: tuple | None = None   # Signature of the last decided state (dedup key)
_last_decision_at: float | None = None  # Monotonic time of last LLM/dry-run decision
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


def _on_settings_changed() -> None:
    """New gates / thresholds must reach the user immediately: forget the last
    decided state and the decision-interval clock so the next upload triggers
    a fresh decision."""
    global _last_signature, _last_decision_at
    _last_signature = None
    _last_decision_at = None


console_state.on_settings_change(_on_settings_changed)


# =====================================
# Data Fusion Logic
# =====================================

def _freshness(captured_at: float, stale_after: float, now: float) -> tuple[int | None, bool]:
    if not captured_at or captured_at <= 0:
        return None, True
    age_seconds = max(0.0, now - captured_at)
    stale = stale_after > 0 and age_seconds > stale_after
    return round(age_seconds * 1000), stale


def _failover_cfg() -> dict:
    """Live camera-failover config from the console settings (hot-reloadable)."""
    return console_state.get_settings().get("camera_failover", {})


def _build_fusion_state(now: float | None = None) -> dict | None:
    """Build latest-value fusion; sensor timestamps need not be synchronized."""
    if _pi_state is None and _pc_state is None and not _vision_states:
        return None

    current_time = time.time() if now is None else now

    # Only the arbiter's active source feeds the fused emotion state. The
    # standby camera's slot keeps its data but is never trusted. Legacy
    # PiData emotion remains a compatibility fallback until all Pi
    # deployments migrate to the dedicated Vision channel.
    vision = _vision_states.get(_failover.active_source)
    if vision is not None:
        pass
    elif _pi_state is not None:
        legacy_emotion = _pi_state.get("emotion", {})
        legacy_face = bool(legacy_emotion.get("face_detected", False))
        vision = {
            "source": "legacy_pi_upload",
            "captured_at": _pi_state.get("timestamp", 0),
            "sequence": 0,
            "face_detected": legacy_face,
            "dominant_emotion": legacy_emotion.get("emotion") if legacy_face else None,
            "confidence": legacy_emotion.get("confidence", 0),
            "detector_status": "ok" if legacy_face else "no_face",
        }
    else:
        vision = {}

    vision_captured_at = float(vision.get("captured_at", 0) or 0)
    vision_age_ms, vision_stale = _freshness(
        vision_captured_at, VISION_STALE_AFTER_SECONDS, current_time
    )
    vision_valid = (
        not vision_stale
        and vision.get("detector_status") == "ok"
        and bool(vision.get("face_detected", False))
        and vision.get("dominant_emotion") is not None
    )
    emotion = {
        "source": vision.get("source", "unavailable"),
        "face_detected": vision_valid,
        "emotion": vision.get("dominant_emotion", "neutral") if vision_valid else "neutral",
        "confidence": vision.get("confidence", 0) if vision_valid else 0,
        "captured_at": vision_captured_at,
        "age_ms": vision_age_ms,
        "stale": vision_stale,
        "sequence": vision.get("sequence", 0),
        "detector_status": vision.get("detector_status", "no_face"),
    }

    # Camera gate (B1): with the camera off, no emotion data reaches the LLM
    if not console_state.is_camera_enabled():
        emotion = {
            "source": "disabled", "face_detected": False, "emotion": "neutral",
            "confidence": 0, "captured_at": 0.0, "age_ms": None, "stale": True,
            "sequence": 0, "detector_status": "disabled",
        }

    # Proactive engagement: t_absent grows while NEITHER camera sees a face
    # (it is never reset by camera switching). Once it crosses the console's
    # engagement threshold, the decision signature changes and the LLM gets a
    # chance to speak up on its own.
    camera_on = console_state.is_camera_enabled()
    engagement_threshold = console_state.engagement_threshold_s()
    presence = {
        "user_absent_s": int(_failover.t_absent(current_time)) if camera_on else 0,
        "engagement_threshold_s": engagement_threshold if camera_on else None,
        "active_camera": _failover.active_source if camera_on else "disabled",
    }

    safety = (_pi_state or {}).get("safe", (_pi_state or {}).get("safety", {}))
    voice_state = (_pi_state or {}).get("voice", {})
    robot = {
        "edge_danger": safety.get("edge_detected", False),
        "obstacle_detected": safety.get("obstacle_detected", False),
        "safe_distance_cm": safety.get("safe_distance_cm"),
    }

    # PC usage is authoritative. The optional PiData app_usage is only a
    # backwards-compatible fallback.
    if _pc_state and "app_usage" in _pc_state:
        app = _pc_state["app_usage"]
        usage_captured_at = float(_pc_state.get("timestamp", 0) or 0)
    elif _pi_state and _pi_state.get("app_usage"):
        app = _pi_state["app_usage"]
        usage_captured_at = float(_pi_state.get("timestamp", 0) or 0)
    else:
        app = {}
        usage_captured_at = 0.0

    usage_age_ms, usage_stale = _freshness(
        usage_captured_at, USAGE_STALE_AFTER_SECONDS, current_time
    )
    usage = {
        "current_app": app.get("current_app", "unknown") if not usage_stale else "unknown",
        "continuous_time": (
            app.get("continuous_time_minutes", 0) * 60 if not usage_stale else 0
        ),
        "today_total": (
            app.get("today_total_time_minutes", 0) * 60 if not usage_stale else 0
        ),
        "captured_at": usage_captured_at,
        "age_ms": usage_age_ms,
        "stale": usage_stale,
    }

    device = (_pi_state or _pc_state or {}).get("device", "pc_vision_fusion")
    return {
        "device": device,
        "timestamp": current_time,
        "emotion": emotion,
        "presence": presence,
        "robot": robot,
        "usage": usage,
        "voice": {
            "user_speaking": voice_state.get("user_speaking", False),
            "last_command": voice_state.get("last_command"),
        },
    }

def _decision_signature(fusion: dict) -> tuple:
    """Decision-relevant fields only — the dedup key for triggering the LLM.
    Excludes per-upload jitter that would otherwise re-trigger a decision on
    every push: timestamp, emotion confidence, safe_distance_cm. Usage
    counters grow continuously, so they are bucketed to 300 s — the
    1800/3600/5400 thresholds are all multiples of 300, so a threshold
    crossing always changes the bucket and still triggers a decision.
    user_absent_s is bucketed by the engagement threshold: one trigger when
    the threshold is crossed, then one re-trigger per additional threshold.
    """
    emotion = fusion.get("emotion", {})
    robot = fusion.get("robot", {})
    usage = fusion.get("usage", {})
    voice = fusion.get("voice", {})
    presence = fusion.get("presence", {})
    threshold = presence.get("engagement_threshold_s") or 0
    absent = presence.get("user_absent_s", 0) or 0
    if threshold > 0 and absent >= threshold:
        absent_bucket = 1 + int(absent // threshold)
    else:
        absent_bucket = 0
    return (
        emotion.get("source"),
        emotion.get("emotion"),
        emotion.get("face_detected"),
        emotion.get("stale"),
        emotion.get("detector_status"),
        robot.get("edge_danger"),
        robot.get("obstacle_detected"),
        usage.get("current_app"),
        usage.get("stale"),
        int((usage.get("continuous_time") or 0) // 300),
        int((usage.get("today_total") or 0) // 300),
        voice.get("user_speaking"),
        absent_bucket,
    )


# ── Sensor-path voice playback ─────────────────────────────────────────────
_PI_BASE = os.getenv("PI_BASE_URL", "").strip().rstrip("/")
_VOICE_TOOLS = {"play_voice", "robot_speak"}
_VALID_TONES = {"normal", "friendly", "warning"}


def _tts_prefs() -> dict:
    """Console-selected TTS voice/rate (B8) — only the non-empty fields, so an
    older Pi that ignores unknown keys keeps working."""
    tts = console_state.get_settings().get("tts", {}) or {}
    return {key: tts[key] for key in ("voice", "rate") if tts.get(key)}


def _play_action_on_pi(action: dict) -> None:
    """Send a voice tool's text to Pi /speak so sensor reminders are actually
    spoken. Sensor path only — the voice-chat path plays replies in
    pi/voice_loop.py, which has its own echo guard."""
    if not console_state.is_voice_enabled():
        return
    if not _PI_BASE:
        logger.error("[Server] PI_BASE_URL is not configured; cannot play reminder")
        return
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
    # The Pi picks a voice that can pronounce the reminder; it would infer the
    # same language from the text, but saying so keeps the two sides in step.
    payload = {"text": text[:500], "tone": tone, "language": text_language(text)}
    payload.update(_tts_prefs())
    if tool == "play_voice":
        # Lets the Pi play its pre-rendered clip for this key when the text matches
        key = (action.get("args") or {}).get("message")
        if isinstance(key, str) and key:
            payload["voice_key"] = key
    try:
        requests.post(
            f"{_PI_BASE}/speak",
            json=payload,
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
        "vision_connected": bool(_vision_states),
        "llm_dry_run": LLM_DRY_RUN,
        "llm_preview_mode": LLM_PREVIEW_MODE,
        "llm_mode": current_llm_mode(),
    }


# ── Core Processing Logic ──────────────────────────────────────────────────
async def _handle_fusion(source: str = "sensor") -> JSONResponse:
    """Called when fused state changes to trigger LLM Agent decision.
    source is carried into the console decision log ("sensor" / "simulate")."""
    global _last_signature, _last_decision_at, _latest_state

    fusion = _build_fusion_state()
    if fusion is None:
        return JSONResponse(content={"code": 200, "msg": "Waiting for sensor data..."})

    # Update latest state (for voice chat context injection)
    _latest_state = fusion
    logger.info(
        "[Fusion] state updated: vision=%s/%s usage=%s stale(v=%s,u=%s)",
        fusion["emotion"]["source"],
        fusion["emotion"]["emotion"],
        fusion["usage"]["current_app"],
        fusion["emotion"]["stale"],
        fusion["usage"]["stale"],
    )

    # Sequence-active gate: a multi-step behavior owns motion until
    # completion; sensor decisions must not interrupt it. The executor worker
    # checks edge danger continuously and posts an emergency stop without
    # another LLM call, so we skip here unconditionally. Dedup/interval state
    # is deliberately untouched so the same fusion can still trigger a fresh
    # decision once the sequence ends.
    from pc.sequence import is_sequence_active
    if is_sequence_active():
        logger.info("[Server] sequence active, decision skipped")
        return JSONResponse(content={
            "code": 200,
            "msg": "sequence active, sensor decision skipped",
            "fusion_state": fusion,
        })

    # Do Not Disturb (C2): the sensor path stays silent, but the emergency
    # path is never blocked. Dedup/interval state is deliberately untouched so
    # the same state can still trigger a decision once DND ends.
    if console_state.is_dnd_active() and fusion.get("robot", {}).get("edge_danger") is not True:
        logger.info("[Server] DND active, decision skipped")
        return JSONResponse(content={"code": 200, "msg": "dnd active, decision skipped"})

    # Lock: only one LLM call at a time; requests waiting for lock will have updated data
    async with _agent_lock:
        # Rebuild after waiting so a decision always uses the newest values.
        fusion = _build_fusion_state()
        _latest_state = fusion
        signature = _decision_signature(fusion)
        if signature == _last_signature:
            logger.info("[Decision] skipped: fusion signature unchanged")
            return JSONResponse(content={
                "code": 200,
                "msg": "no change",
                "fusion_state": fusion,
            })

        decision_now = time.monotonic()
        if _last_decision_at is not None:
            elapsed = decision_now - _last_decision_at
            if elapsed < LLM_MIN_INTERVAL_SECONDS:
                retry_after = LLM_MIN_INTERVAL_SECONDS - elapsed
                logger.info(
                    "[Decision] skipped: minimum interval (retry in %.2fs)", retry_after
                )
                return JSONResponse(content={
                    "code": 200,
                    "msg": "minimum interval",
                    "retry_after_seconds": round(retry_after, 3),
                    "fusion_state": fusion,
                })

        started = time.monotonic()
        allowed, suppress_reason = True, ""
        state_str = json.dumps(fusion, ensure_ascii=False, indent=2)
        mode = current_llm_mode()
        decision_reason = "initial state" if _last_signature is None else "fusion changed"
        logger.info(
            "[Decision] triggered: mode=%s reason=%s signature=%s",
            mode,
            decision_reason,
            signature,
        )

        if mode == "dry_run":
            logger.info(
                "\n================ LLM INPUT (DRY RUN) ================\n"
                "%s\n"
                "=====================================================",
                state_str,
            )
            action = {
                "tool": "dry_run",
                "args": {},
                "result": "Cloud LLM call skipped by LLM_DRY_RUN",
            }
        elif mode == "preview":
            logger.info(
                "\n================ LLM PREVIEW INPUT ==================\n"
                "timestamp: %.3f\n"
                "reason: %s\n"
                "signature: %s\n"
                "%s\n"
                "=====================================================",
                fusion["timestamp"],
                decision_reason,
                signature,
                state_str,
            )
            try:
                action = await asyncio.to_thread(preview_agent_decision, state_str)
                logger.info(
                    "\n================ LLM PREVIEW OUTPUT =================\n"
                    "explanation (%s): %s\n"
                    "tool: %s\n"
                    "args:\n%s\n"
                    "=====================================================",
                    action.get("explanation_source", "unknown"),
                    action.get("explanation", ""),
                    action.get("tool", "noop"),
                    json.dumps(action.get("args", {}), ensure_ascii=False, indent=2),
                )
            except Exception as e:
                logger.error("[Server] Agent preview failed: %s", e, exc_info=True)
                action = {"tool": "noop", "args": {}, "result": f"error: {e}"}
        else:
            try:
                # Worker thread keeps the event loop responsive:
                # /voice, /transcribe and health checks keep working during decisions
                action = await asyncio.to_thread(run_agent, state_str)
                logger.info("[Server] Agent decision: %s", action)
            except Exception as e:
                logger.error("[Server] Agent execution failed: %s", e, exc_info=True)
                action = {"tool": "noop", "args": {}, "result": f"error: {e}"}

            # Same-category reminder cooldown (C1) — sensor/simulate paths
            # only; chat and manual actions are user-initiated.
            allowed, suppress_reason = console_state.gate_reminder(action, fusion.get("usage"))
            if allowed:
                # play_voice / robot_speak only return text — actually speak it
                # on the Pi. Dry-run and preview never reach hardware playback.
                await asyncio.to_thread(_play_action_on_pi, action)
            else:
                logger.info("[Server] Reminder suppressed: %s", suppress_reason)

        _last_signature = signature
        _last_decision_at = decision_now

        console_state.record_decision(
            source, fusion, action, (time.monotonic() - started) * 1000,
            suppressed=not allowed, suppress_reason=suppress_reason,
        )
    return JSONResponse(content={
        "code": 200,
        "msg": "Decision complete",
        "fusion_state": fusion,
        "action": action,
    })


# ── Endpoint 1: Receive device-independent Vision Data ─────────────────────
@app.post("/vision/upload")
async def upload_vision_data(data: VisionState):
    """Receive the latest standardized Vision snapshot from any camera source.

    Snapshots are stored per source (no cross-camera overwrite) and the
    failover arbiter observes every upload from the active source.
    """
    snapshot = normalize_vision_snapshot(data.model_dump(), allow_legacy=False)
    source = snapshot["source"]
    now = time.time()
    _vision_states[source] = snapshot

    switched = _failover.observe(
        source, snapshot["face_detected"], now, _failover_cfg()
    )
    if switched:
        logger.info(
            "[Failover] camera switched → %s (reason=%s, t_absent=%.0fs)",
            _failover.active_source,
            _failover.last_switch_reason,
            _failover.t_absent(now),
        )

    logger.info(
        "[Vision] update received: source=%s seq=%s status=%s face=%s emotion=%s%s",
        snapshot["source"],
        snapshot["sequence"],
        snapshot["detector_status"],
        snapshot["face_detected"],
        snapshot["dominant_emotion"],
        "" if source == _failover.active_source else " (standby, not fused)",
    )

    # Emotion history is only kept while the camera gate is on (privacy), and
    # only from the active source so the two cameras never mix in one curve.
    if console_state.is_camera_enabled() and source == _failover.active_source:
        console_state.record_emotion({
            "emotion": snapshot.get("dominant_emotion") or "neutral",
            "confidence": snapshot.get("confidence") or 0,
            "face_detected": bool(snapshot.get("face_detected")),
        })

    return await _handle_fusion()


# ── Camera failover arbiter status (polled by both camera workers) ─────────
@app.get("/vision/active")
def vision_active():
    """Which camera should be running right now.

    GET endpoints are unauthenticated by design, so the Pi worker can poll
    this every couple of seconds. The poll doubles as the arbiter's
    time-driven tick: a silent active source still hits its give-up / dwell
    edges even though no observe() events arrive.
    """
    now = time.time()
    cfg = _failover_cfg()
    switched = _failover.tick(now, cfg, stale_after=VISION_STALE_AFTER_SECONDS)
    if switched:
        logger.info(
            "[Failover] camera switched → %s (reason=%s, via tick)",
            _failover.active_source,
            _failover.last_switch_reason,
        )
    return _failover.status(now, cfg)


# ── Endpoint 2: Receive Raspberry Pi Data ──────────────────────────────────
@app.post("/pi/upload")
async def upload_pi_data(data: PiData):
    """Receive Pi safety/voice data plus legacy bundled emotion state."""
    global _pi_state, _pi_last_ts
    _pi_state = data.model_dump()
    _pi_last_ts = time.time()

    logger.info("[Server] Received Pi data: emotion=%s, edge=%s",
                _pi_state.get("emotion", {}).get("emotion"),
                _pi_state.get("safety", {}).get("edge_detected"))

    # Legacy bundled emotion: only recorded while the camera gate is on and
    # no dedicated vision channel is pushing (which records in /vision/upload)
    if not _vision_states and console_state.is_camera_enabled():
        console_state.record_emotion(_pi_state.get("emotion") or {})

    return await _handle_fusion()


# ── Endpoint 3: Receive PC App Data ────────────────────────────────────────
@app.post("/pc/upload")
async def upload_pc_data(data: PCData):
    """Receive app usage data pushed at the configured monitor interval."""
    global _pc_state, _pc_last_ts
    _pc_state = data.model_dump()
    _pc_last_ts = time.time()

    logger.info("[Server] Received PC data: app=%s, continuous=%.1fmin",
                _pc_state.get("app_usage", {}).get("current_app"),
                _pc_state.get("app_usage", {}).get("continuous_time_minutes", 0))

    # Console history (D1) + reminder-effect evaluation (D2) both speak the
    # fusion usage dialect (seconds), not the raw minutes from pc_client
    app_usage = _pc_state.get("app_usage") or {}
    usage = {
        "current_app": app_usage.get("current_app", "unknown"),
        "continuous_time": (app_usage.get("continuous_time_minutes") or 0) * 60,
        "today_total": (app_usage.get("today_total_time_minutes") or 0) * 60,
    }
    console_state.record_usage(usage, app_usage.get("per_app_today_minutes"))
    console_state.observe_usage(usage)

    return await _handle_fusion()


# ── Endpoint 4: Voice Chat ─────────────────────────────────────────────────
@app.post("/voice")
async def voice_command(request: Request):
    """
    Receive voice-recognized text and pass it to the Chat Agent with memory.
    Supports multi-turn conversation; the Agent can remember previous chat content and user state.

    Body: {"text": "hello", "language": "en" | "zh" (optional, from /transcribe)}
    Returns the spoken reply plus "language" (the language of that reply, so the
    Pi picks a voice that can pronounce it) and "voice_key" for a play_voice
    action (the Pi may own a pre-rendered clip for it).
    """
    if not console_state.is_voice_enabled():
        return JSONResponse(status_code=403,
                            content={"code": 403, "msg": "voice disabled by privacy switch"})

    # Sequence-active gate: refuse voice input while a multi-step behavior
    # is running so it cannot be interrupted mid-execution. Pi handles 423
    # by silently backing off (no TTS, no error message).
    from pc.sequence import is_sequence_active
    if is_sequence_active():
        return JSONResponse(status_code=423,
                            content={"code": 423, "msg": "busy executing sequence"})

    try:
        body = await request.json()
        text = body.get("text", "").strip()[:500]  # Truncate to prevent injection
        # What the recogniser heard; anything we don't speak is dropped.
        language = normalize_language(body.get("language"))
    except Exception as e:
        return JSONResponse(status_code=400, content={"code": 400, "msg": "Invalid JSON"})

    if not text:
        return JSONResponse(status_code=400, content={"code": 400, "msg": "text must not be empty"})

    from pc import sequence as sequence_mod
    if sequence_mod.is_sequence_active():
        # Voice remains a safety channel during choreography. Ordinary chat is
        # locked, but a clear stop command bypasses the LLM and stops now.
        if _STOP_COMMAND_RE.search(text) and not _NEGATED_STOP_RE.search(text):
            sequence_mod.abort_sequence("voice_stop", stop_robot=False)
            from pc.tools import emergency_stop
            result = await asyncio.to_thread(emergency_stop.invoke, {})
            failed = str(result).startswith("FAILED:")
            reply = (
                "停止失败，请立即手动断开电机电源。"
                if failed and language == "zh"
                else "Stop failed. Disconnect motor power immediately."
                if failed
                else "已停止。"
                if language == "zh"
                else "Stopped."
            )
            action = {
                "tool": "emergency_stop",
                "args": {},
                "result": str(result),
                "speak_text": reply,
                "dialogue_ended": True,
                "path": ["sequence", "voice_stop"],
            }
            console_state.record_decision(
                "chat", None, action, 0.0, note=f'User said: "{text[:60]}"'
            )
            return JSONResponse(content={
                "code": 200,
                "msg": "Sequence stopped",
                "speak_text": reply,
                "dialogue_ended": True,
                "language": text_language(reply),
                "tts": _tts_prefs(),
                "action": action,
            })
        return JSONResponse(
            status_code=423,
            content={"code": 423, "msg": "busy executing sequence"},
        )

    logger.info("[Server] Received voice input (%s): %s", language or "unknown", text)

    try:
        with _chat_lock:
            current_history = list(_chat_history)
            current_state = _latest_state

        # Same lock as the sensor path: one LLM at a time, so a sensor
        # reminder and a chat reply can't be decided (and spoken) in parallel
        async with _agent_lock:
            chat_started = time.monotonic()
            # The language is only forwarded once the recogniser named one, so
            # a caller that never sends it (the console's text chat) reaches
            # the agent exactly as before.
            action, updated_history = await asyncio.to_thread(
                run_chat, text, current_history, current_state,
                **({"language": language} if language else {})
            )
            chat_latency_ms = (time.monotonic() - chat_started) * 1000

        with _chat_lock:
            _chat_history[:] = updated_history
            _save_chat_history(updated_history)

        logger.info(
            "[Server] Chat action: tool=%s args=%s result=%s path=%s",
            action.get("tool", "noop"),
            action.get("args", {}),
            action.get("result", ""),
            action.get("path", []),
        )
    except Exception as e:
        logger.error("[Server] Chat execution failed: %s", e, exc_info=True)
        action = {"tool": "noop", "args": {}, "result": f"error: {e}"}
        chat_latency_ms = None

    # Chat is user-initiated: logged for the console, never cooldown-gated
    console_state.record_decision("chat", None, action, chat_latency_ms,
                                  note=f'User said: "{text[:60]}"')

    # Decide which text to play to avoid duplication:
    # - If LLM called a voice tool (play_voice/robot_speak) → only play tool result
    # - If LLM didn't call a voice tool (pure chat/noop) → play LLM natural language reply
    tool = action.get("tool", "noop")
    tool_result = action.get("result", "")
    llm_reply = action.get("speak_text", "")
    voice_tools = {"play_voice", "robot_speak"}

    if tool == "execute_sequence" and (action.get("args") or {}).get("pre_speak"):
        # The background worker owns pre/post speech; avoid saying the LLM's
        # acknowledgement over the same speaker at the same time.
        speak_text = ""
    elif tool in voice_tools:
        speak_text = tool_result
    else:
        speak_text = llm_reply

    logger.info("[Server] speak_text='%s' (tool=%s, tool_result='%s', llm_reply='%s')",
                speak_text, tool, tool_result[:50], llm_reply[:50])

    payload = {
        "code": 200,
        "msg": "Chat complete",
        "speak_text": speak_text,
        "dialogue_ended": bool(action.get("dialogue_ended", True)),
        # Read off the reply itself: the model is asked to answer in the user's
        # language but is never trusted to have done so.
        "language": text_language(speak_text),
        # Console voice/rate so the Pi dialogue loop speaks with the same voice
        # as sensor reminders; empty when nothing is selected.
        "tts": _tts_prefs(),
        "action": action,
    }
    if tool == "play_voice":
        # Lets the Pi play its pre-rendered clip for this key when the text matches
        key = (action.get("args") or {}).get("message")
        if isinstance(key, str) and key:
            payload["voice_key"] = key
    return JSONResponse(content=payload)


# ── Endpoint 5: Speech Recognition (receive audio, return text) ─────────────
@app.post("/transcribe")
async def transcribe_audio(request: Request):
    """
    Receive audio recorded by Pi (base64 WAV), recognize with Whisper, return text.

    Body: {"audio": "<base64-encoded WAV data>", "sample_rate": 16000}
    Returns: {"text": "recognized text", "language": "en", "confidence": {...},
              "rejected": null | "no_speech" | "low_confidence"}
    ``text`` is empty when the clip was rejected, so noise never reaches the LLM.
    """
    if not console_state.is_voice_enabled():
        return JSONResponse(status_code=403,
                            content={"code": 403, "msg": "voice disabled by privacy switch"})

    # Sequence-active gate: skip STT while a sequence is running so we don't
    # burn Whisper cycles on audio we cannot act on. The Pi voice loop will
    # then see /voice return 423 and back off silently.
    from pc.sequence import is_sequence_active
    if is_sequence_active():
        return JSONResponse(status_code=423,
                            content={"code": 423, "msg": "busy executing sequence"})

    import base64
    import tempfile

    try:
        body = await request.json()
        audio_b64 = body.get("audio", "")
    except Exception:
        return JSONResponse(status_code=400, content={"code": 400, "msg": "Invalid JSON"})

    if not audio_b64:
        return JSONResponse(status_code=400, content={"code": 400, "msg": "audio must not be empty"})

    tmp_path = None
    try:
        # base64 → WAV bytes (Pi sends complete WAV with header)
        audio_bytes = base64.b64decode(audio_b64)

        # Write WAV file directly for Whisper (no numpy conversion to avoid header being treated as data)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp_path = f.name
            f.write(audio_bytes)

        # Whisper recognition; language policy, decoding options and confidence
        # gating all live in voice/stt.py
        from voice import stt
        result = stt.transcribe_file(stt._load_model(), tmp_path)

        logger.info("[Server] STT recognized (%s, rejected=%s): %s",
                    result["language"], result["rejected"] or "no", result["raw_text"])
        return JSONResponse(content={
            "code": 200,
            "text": result["text"],
            "language": result["language"],
            "confidence": result["confidence"],
            "rejected": result["rejected"],
        })

    except Exception as e:
        logger.error("[Server] STT failed: %s", e, exc_info=True)
        return JSONResponse(status_code=500, content={"code": 500, "msg": f"STT failed: {e}"})
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


# ── Sequence executor: manual abort ────────────────────────────────────────
@app.post("/app/sequence/abort")
async def abort_sequence():
    """Manually abort a running sequence (called by the console Stop button).
    Aborts at the next step boundary; motors in flight on Pi are not stopped
    unless the calling page also issues a /stop."""
    from pc import sequence as sequence_mod
    ok = sequence_mod.abort_sequence(reason="manual")
    return {"code": 200, "aborted": ok, "sequence": sequence_mod.snapshot()}


# ── Load chat history at startup ───────────────────────────────────────────
@app.on_event("startup")
async def _on_startup():
    """Load chat history after FastAPI starts."""
    console_state.install_log_buffer()   # feeds the console log tab (A7)
    _chat_history[:] = _load_chat_history()
    logger.info("[Server] Chat history loaded (%d messages)", len(_chat_history))
    logger.info(
        "[Config]\n"
        "LLM mode: %s\n"
        "LLM minimum interval: %gs\n"
        "Vision stale after: %gs\n"
        "Usage stale after: %gs",
        current_llm_mode(),
        LLM_MIN_INTERVAL_SECONDS,
        VISION_STALE_AFTER_SECONDS,
        USAGE_STALE_AFTER_SECONDS,
    )
    if LLM_DRY_RUN and LLM_PREVIEW_MODE:
        logger.warning(
            "Both LLM_DRY_RUN and LLM_PREVIEW_MODE are enabled. "
            "LLM_DRY_RUN takes precedence."
        )


# ── Entry Point ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("   Desktop Pet LLM Server  (LangGraph v3)")
    print(f"   Listening: http://0.0.0.0:8001")
    print("   Endpoints: POST /pi/upload    (Raspberry Pi data)")
    print("              POST /vision/upload (Vision snapshot)")
    print("              GET  /vision/active (camera failover arbiter)")
    print("              POST /pc/upload    (PC app data)")
    print("              POST /voice        (text chat)")
    print("              POST /transcribe   (audio → text)")
    print("   Console:   http://0.0.0.0:8001/app")
    print("   Press Ctrl+C to stop")
    print("=" * 55)
    #uvicorn.run("pc.server:app", host="0.0.0.0", port=8001, reload=False)
    uvicorn.run("pc.server:app", host="0.0.0.0", port=8001, reload=False, access_log=False)
