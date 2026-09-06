"""
pc/console.py
=============
Web console API router — all /app/* endpoints. Contract: docs/console_api.md

NOTE: never import pc.server / pc.agent / pc.tools at module top level
(circular import — server.py imports this module to mount the router).
Handlers do `from pc import server as srv` at call time instead.
pc.console_state is safe to import here: it imports nothing from pc.*.

Auth is handled by server.py's global middleware (POST needs X-Pet-Secret,
GET is exempt), so nothing in this file checks the secret itself.
"""

from __future__ import annotations

import asyncio
import csv
import functools
import importlib.util
import inspect
import io
import logging
import os
import re
import time

import requests
from dotenv import load_dotenv
from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response

from comm.auth import get_secret_headers
from pc import console_state
from pc.desk_edge_demo import DeskEdgeDemo, DeskEdgeReached

logger = logging.getLogger(__name__)

router = APIRouter()

# pc.server imports this module before its own load_dotenv() call. Load the
# repository-root file here as well so direct `python pc/server.py` startup and
# the web console always resolve PI_BASE_URL consistently.
_REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(_REPOSITORY_ROOT, ".env"))

# ── Constants ───────────────────────────────────────────────────────────────

_STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
_CONSOLE_HTML = os.path.join(_STATIC_DIR, "console.html")

# Same env var and default as pc/tools.py, so console commands and LLM tool
# calls always reach the same Pi.
_PI_BASE = os.getenv("PI_BASE_URL", "").strip().rstrip("/")
_TURN_90_SECONDS = max(
    0.1, min(float(os.getenv("MOTION_TURN_90_SECONDS", "1.0")), 7.5)
)
# This disposable recording branch defaults to a PC-only desk-edge simulator.
# Set false to restore the normal Pi forwarding path.
_DESK_EDGE_DEMO_MODE = os.getenv("DESK_EDGE_DEMO_MODE", "true").strip().lower() in {
    "1", "true", "yes", "on",
}
_motion_settings = console_state.get_settings().get("motion_safety", {})
_desk_edge_demo = DeskEdgeDemo(
    _motion_settings.get("length_seconds", 100.0),
    _motion_settings.get("width_seconds", 100.0),
)

# DeepFace native 7 classes — same contract as server.EmotionState.
_DEEPFACE_EMOTIONS = ("happy", "sad", "angry", "neutral", "fear", "disgust", "surprise")

_VALID_TONES = {"normal", "friendly", "warning"}

# /app/control action → the equivalent tool name, for the decision record.
_CONTROL_TOOLS = {
    "forward": "move_forward",
    "backward": "move_backward",
    "left": "turn_left",
    "right": "turn_right",
    "stop": "stop_robot",
    "emergency_stop": "emergency_stop",
}
_MOVE_ACTIONS = ("forward", "backward", "left", "right")

# Same 6 expressions the Pi's ExpressionRequest accepts (B4).
_EXPRESSIONS = ("happy", "sad", "angry", "neutral", "tired", "warning")

_PI_ONLINE_S = 15.0   # /pi/upload arrives every few seconds
_PC_ONLINE_S = 30.0   # /pc/upload arrives every ~10s

_DEFAULT_SECRET = "desktop-pet-dev-secret-2026"

# Reasoning models wrap their scratchpad in <think>; same cleanup as agent.py,
# inlined rather than importing that module's private helper.
_THINK_RE = re.compile(r"<think>[\s\S]*?</think>\s*")

_PLACEHOLDER_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Desktop Pet Console</title></head>
<body style="background:#12151c;color:#e6e8ef;font-family:system-ui,sans-serif;
padding:48px;line-height:1.7">
<h1>console.html has not been built yet</h1>
<p>Missing page file <code>pc/static/console.html</code>.</p>
<p>The backend API is ready — you can access read-only endpoints directly, such as
<code>/app/state</code>, <code>/app/settings</code>, and <code>/app/decisions</code>.</p>
</body></html>"""


# ── Small helpers ───────────────────────────────────────────────────────────

def _err(code: int, msg: str) -> JSONResponse:
    return JSONResponse(status_code=code, content={"code": code, "msg": msg})


def _clamp(value, low: float, high: float, default: float) -> float:
    """Coerce to float and clamp; fall back to default on missing/junk input."""
    try:
        if value is None:
            return float(default)
        return max(low, min(float(value), high))
    except (AttributeError, TypeError, ValueError):
        return float(default)


async def _read_json(request: Request) -> dict:
    """Body as a dict — an empty or malformed body means 'all defaults'."""
    try:
        body = await request.json()
    except Exception:
        return {}
    return body if isinstance(body, dict) else {}


def _guarded(handler):
    """Never let an unexpected exception break the page's polling loop:
    turn it into a 500 JSON envelope the frontend can show as a toast."""
    @functools.wraps(handler)
    async def wrapper(*args, **kwargs):
        try:
            return await handler(*args, **kwargs)
        except Exception as e:  # noqa: BLE001 — deliberate catch-all
            logger.exception("[Console] %s failed", handler.__name__)
            return _err(500, f"{type(e).__name__}: {e}")
    return wrapper


def _pi_post(endpoint: str, payload: dict, timeout: float):
    """Blocking POST to the Pi — always called through asyncio.to_thread."""
    if not _PI_BASE:
        raise requests.ConnectionError(
            "PI_BASE_URL is not configured in the repository-root .env"
        )
    return requests.post(
        f"{_PI_BASE}{endpoint}", json=payload,
        headers=get_secret_headers(), timeout=timeout,
    )


def _pi_get(endpoint: str, timeout: float):
    """Blocking GET from the Pi — always called through asyncio.to_thread."""
    if not _PI_BASE:
        raise requests.ConnectionError(
            "PI_BASE_URL is not configured in the repository-root .env"
        )
    return requests.get(
        f"{_PI_BASE}{endpoint}", headers=get_secret_headers(), timeout=timeout,
    )


def _pi_response_body(response) -> dict:
    try:
        body = response.json()
    except (AttributeError, TypeError, ValueError):
        body = None
    if isinstance(body, dict):
        return body
    return {"message": str(getattr(response, "text", ""))[:500]}


async def _forward_to_pi(
    endpoint: str, payload: dict, timeout: float,
) -> tuple[dict | None, JSONResponse | None]:
    """Forward a command to the Pi off the event loop.
    Returns (Pi JSON, None) on success, or (None, error response)."""
    try:
        resp = await asyncio.to_thread(_pi_post, endpoint, payload, timeout)
    except requests.RequestException as e:
        return None, _err(502, f"Pi unreachable: {e}")
    status = getattr(resp, "status_code", 200)
    body = _pi_response_body(resp)
    if status != 200:
        detail = body.get("detail", body)
        outward_status = status if 400 <= status < 600 else 502
        return None, _err(outward_status, f"Pi rejected command: HTTP {status} {detail}")
    return body, None


def _strip_think(text: str) -> str:
    return _THINK_RE.sub("", text or "").strip()


# ── A1: page + state overview ───────────────────────────────────────────────

@router.get("/app")
async def console_page():
    """Serve the single-file dashboard, or a hint page before it is built."""
    if os.path.exists(_CONSOLE_HTML):
        return FileResponse(_CONSOLE_HTML, media_type="text/html")
    return HTMLResponse(_PLACEHOLDER_HTML)


@router.get("/app/state")
@_guarded
async def app_state():
    """A1: link freshness, LLM health, current fused state, privacy gates."""
    from pc import server as srv

    now = time.time()
    # server.py stamps these on upload; read defensively so the console still
    # renders against a build that predates them.
    pi_ts = getattr(srv, "_pi_last_ts", None)
    pc_ts = getattr(srv, "_pc_last_ts", None)
    pi_age = None if pi_ts is None else now - float(pi_ts)
    pc_age = None if pc_ts is None else now - float(pc_ts)

    try:
        fusion = srv._build_fusion_state()
    except Exception as e:  # noqa: BLE001 — a bad payload must not 500 the page
        logger.warning("[Console] fusion build failed: %s", e)
        fusion = None

    metrics = console_state.get_metrics()
    # No call yet → unknown (null); afterwards the last error decides the light.
    llm_ok = None if metrics["calls"] == 0 else (metrics["last_error"] is None)
    settings = console_state.get_settings()

    # Dual-camera failover arbiter status (defensive: older builds lack it)
    failover = None
    try:
        failover = srv._failover.status(now, srv._failover_cfg())
    except Exception:  # noqa: BLE001
        failover = None

    return {
        "ts": now,
        "pi_online": pi_age is not None and pi_age < _PI_ONLINE_S,
        "pi_age_s": None if pi_age is None else round(pi_age, 1),
        "pc_online": pc_age is not None and pc_age < _PC_ONLINE_S,
        "pc_age_s": None if pc_age is None else round(pc_age, 1),
        "llm": {
            "ok": llm_ok,
            "last_ok_ts": metrics["last_ok_ts"],
            "last_error": metrics["last_error"],
        },
        "fusion": fusion,
        "failover": failover,
        "gates": {
            "move": bool(settings["move_enabled"]),
            "camera": bool(settings["camera_enabled"]),
            "voice": bool(settings["voice_enabled"]),
        },
        "dnd_active": console_state.is_dnd_active(),
        "settings": settings,
        "sequence": _sequence_snapshot(),
    }


def _sequence_snapshot() -> dict:
    from pc.sequence import snapshot
    return snapshot()


# ── B1 / C1 / C2 / C3 / B8: settings ────────────────────────────────────────

@router.get("/app/settings")
@_guarded
async def get_app_settings():
    return {
        "settings": console_state.get_settings(),
        "personas": {
            key: {"label": preset["label"]}
            for key, preset in console_state.PERSONAS.items()
        },
        "dnd_active": console_state.is_dnd_active(),
    }


@router.post("/app/settings")
@_guarded
async def post_app_settings(request: Request):
    """Partial settings patch (deep merge). The pseudo-key `dnd_snooze_min`
    means 'Do Not Disturb for N minutes' (0 cancels) and is applied before the rest of the patch."""
    body = await _read_json(request)
    settings = None
    motion_result = None

    # Apply safety configuration to the authoritative ESP32 before persisting
    # it on the PC. This avoids showing a value the hardware rejected.
    motion_block = body.get("motion_safety")
    if isinstance(motion_block, dict) and any(
        key in motion_block
        for key in ("boundary_seconds", "length_seconds", "width_seconds")
    ):
        current_motion = console_state.get_settings().get("motion_safety", {})
        legacy = motion_block.get("boundary_seconds")
        try:
            length_seconds = float(motion_block.get(
                "length_seconds",
                legacy if legacy is not None else current_motion.get("length_seconds", 100),
            ))
            width_seconds = float(motion_block.get(
                "width_seconds",
                legacy if legacy is not None else current_motion.get("width_seconds", 100),
            ))
        except (TypeError, ValueError):
            return _err(400, "motion_safety length and width must be numbers")
        if (
            not 1.0 <= length_seconds <= 3600.0
            or not 1.0 <= width_seconds <= 3600.0
        ):
            return _err(400, "motion_safety length and width must be between 1 and 3600")
        if _DESK_EDGE_DEMO_MODE:
            motion_result = _desk_edge_demo.configure(length_seconds, width_seconds)
        else:
            motion_result, failure = await _forward_to_pi(
                "/motion/config",
                {
                    "length_seconds": length_seconds,
                    "width_seconds": width_seconds,
                },
                5,
            )
            if failure is not None:
                return failure

    if "dnd_snooze_min" in body:
        try:
            minutes = float(body["dnd_snooze_min"])
        except (TypeError, ValueError):
            return _err(400, "dnd_snooze_min must be a number")
        settings = console_state.dnd_snooze(minutes)

    patch = {k: v for k, v in body.items() if k != "dnd_snooze_min"}
    if patch:
        try:
            settings = console_state.update_settings(patch)
        except console_state.SettingsError as e:
            return _err(400, str(e))

    response = {"code": 200, "settings": settings or console_state.get_settings()}
    if motion_result is not None:
        response["motion"] = motion_result
    return response


@router.get("/app/motion/status")
@_guarded
async def get_app_motion_status():
    """Proxy the Pi/ESP32 simulated position for the browser console."""
    if _DESK_EDGE_DEMO_MODE:
        return _desk_edge_demo.status()
    try:
        response = await asyncio.to_thread(_pi_get, "/motion/status", 5)
    except requests.RequestException as exc:
        return _err(502, f"Pi unreachable: {exc}")
    body = _pi_response_body(response)
    status = getattr(response, "status_code", 200)
    if status != 200:
        return _err(status if 400 <= status < 600 else 502, f"Pi HTTP {status}: {body}")
    return body


# ── A2 / E2: decision stream ────────────────────────────────────────────────

@router.get("/app/decisions")
@_guarded
async def get_app_decisions(limit: int = 50):
    return {"decisions": console_state.get_decisions(int(_clamp(limit, 1, 50, 50)))}


# ── A3 / B6: chat history ───────────────────────────────────────────────────

@router.get("/app/chat")
@_guarded
async def get_app_chat():
    from pc import server as srv
    with srv._chat_lock:
        history = list(srv._chat_history)
    return {"history": history}


@router.post("/app/chat/clear")
@_guarded
async def post_app_chat_clear():
    from pc import server as srv
    with srv._chat_lock:
        srv._chat_history[:] = []
        srv._save_chat_history([])
    logger.info("[Console] Chat history cleared")
    return {"code": 200}


# ── B5: speak on demand ─────────────────────────────────────────────────────

@router.post("/app/say")
@_guarded
async def post_app_say(request: Request):
    """Speak free text, or one of the 12 pre-made voice presets, on the Pi."""
    from pc.tools import _VOICE_KEYS, _VOICE_TEXT

    body = await _read_json(request)

    if not console_state.is_voice_enabled():
        return _err(403, "voice disabled")

    preset = body.get("preset")
    if preset:
        preset = str(preset)
        if preset not in _VOICE_KEYS:
            return _err(400, f"unknown preset: {preset}")
        # sit_* wording follows the user's current C1 thresholds, not 30/60/90.
        text = console_state.sit_voice_text(preset) or _VOICE_TEXT[preset]
    else:
        text = str(body.get("text") or "").strip()[:500]

    if not text:
        return _err(400, "text or preset must be provided")

    tone = str(body.get("tone") or "friendly")
    if tone not in _VALID_TONES:
        tone = "friendly"

    payload = {"text": text, "tone": tone}
    if preset:
        payload["voice_key"] = preset   # Pi plays the pre-rendered clip when it matches
    # B8 preferences — only sent when set, so an older Pi keeps working.
    tts = console_state.get_settings().get("tts", {})
    if tts.get("voice"):
        payload["voice"] = tts["voice"]
    if tts.get("rate"):
        payload["rate"] = tts["rate"]

    pi_result, failure = await _forward_to_pi("/speak", payload, 35)
    if failure is not None:
        return failure

    logger.info("[Console] Spoke on Pi: %s", text[:60])
    return {"code": 200, "msg": "ok", "text": text, "pi": pi_result}


# ── B2 / B3: manual remote control ──────────────────────────────────────────

@router.post("/app/control")
@_guarded
async def post_app_control(request: Request):
    """Manual driving. stop / emergency_stop deliberately bypass the move gate:
    a disabled switch must never prevent stopping the robot."""
    body = await _read_json(request)
    action = str(body.get("action") or "")

    # B4: manual expression switch — a screen change, so it bypasses the move
    # gate just like stop does, and forwards to the Pi's /set_expression.
    if action == "expression":
        expr = str(body.get("type") or "")
        if expr not in _EXPRESSIONS:
            return _err(400, f"type must be one of {sorted(_EXPRESSIONS)}")
        pi_result, failure = await _forward_to_pi("/set_expression", {"type": expr}, 5)
        if failure is not None:
            return failure
        console_state.record_decision(
            "manual", None,
            {"tool": "set_expression", "args": {"type": expr},
             "result": "ok", "path": ["manual"]},
            None, note="Manual console action",
        )
        return {"code": 200, "msg": "ok", "action": action, "pi": pi_result}

    if action not in _CONTROL_TOOLS:
        return _err(400, f"action must be one of {sorted(_CONTROL_TOOLS) + ['expression']}")

    is_move = action in _MOVE_ACTIONS
    if is_move and not console_state.is_move_enabled():
        return _err(403, "movement disabled")
    if is_move:
        from pc.sequence import is_sequence_active
        if is_sequence_active():
            return _err(423, "sequence active; stop it before manual movement")

    duration = round(_clamp(body.get("duration", 2.0), 0.1, 30.0, 2.0), 2)
    speed = round(_clamp(body.get("speed", 0.5), 0.0, 1.0, 0.5), 2)

    if is_move:
        endpoint = "/move"
        if action in {"left", "right"}:
            # Manual left/right has the same reliable 90° meaning as voice.
            duration, speed = round(_TURN_90_SECONDS, 3), 0.8
            payload = {
                "direction": action,
                "duration": duration,
                "speed": speed,
                "quarter_turns": 1,
            }
        else:
            payload = {"direction": action, "duration": duration, "speed": speed}
        args = {"duration": duration, "speed": speed}
    else:
        endpoint = "/stop"
        payload = {"emergency": True} if action == "emergency_stop" else {}
        args = {}

    if action in {"stop", "emergency_stop"}:
        # Prevent the sequence worker from dispatching another step after a
        # manual stop. Emergency determines the Pi stop strength, not whether
        # the sequence should remain alive.
        from pc.sequence import abort_sequence
        abort_sequence(f"manual_{action}", stop_robot=False)

    if _DESK_EDGE_DEMO_MODE:
        try:
            if is_move:
                pi_result = _desk_edge_demo.move(action, duration, speed)
            else:
                pi_result = _desk_edge_demo.stop(action == "emergency_stop")
        except DeskEdgeReached as exc:
            return JSONResponse(
                status_code=409,
                content={"code": 409, "msg": str(exc), "motion": exc.motion},
            )
    else:
        pi_result, failure = await _forward_to_pi(endpoint, payload, 5)
        if failure is not None:
            return failure

    # User-initiated: no cooldown gate, but it still belongs in the stream.
    console_state.record_decision(
        "manual", None,
        {"tool": _CONTROL_TOOLS[action], "args": args,
         "result": pi_result or "ok", "path": ["manual"]},
        None, note="Manual console action",
    )
    return {"code": 200, "msg": "ok", "action": action, "pi": pi_result}


@router.post("/app/sequence/abort")
@_guarded
async def post_sequence_abort():
    from pc.sequence import abort_sequence, snapshot
    aborted = await asyncio.to_thread(abort_sequence, "manual", True)
    return {"code": 200, "aborted": aborted, "sequence": snapshot()}


# ── E1: simulated sensor injection ──────────────────────────────────────────

@router.post("/app/simulate")
@_guarded
async def post_app_simulate(request: Request):
    """Inject a synthetic Pi/PC state and force a real decision through the
    normal fusion path — the demo driver for scenarios we can't stage live."""
    from pc import server as srv

    body = await _read_json(request)

    emotion = str(body.get("emotion") or "neutral")
    if emotion not in _DEEPFACE_EMOTIONS:
        return _err(400, f"emotion must be one of {list(_DEEPFACE_EMOTIONS)}")

    now = time.time()
    srv._pi_state = {
        "device": "simulator",
        "timestamp": now,
        "emotion": {
            "emotion": emotion,
            "confidence": _clamp(body.get("confidence", 0.9), 0.0, 1.0, 0.9),
            "face_detected": bool(body.get("face_detected", True)),
        },
        "safety": {
            "edge_detected": bool(body.get("edge_danger", False)),
            "obstacle_detected": bool(body.get("obstacle_detected", False)),
            "safe_distance_cm": None,
        },
        "voice": {
            "user_speaking": bool(body.get("user_speaking", False)),
            "last_command": None,
        },
        "app_usage": None,
    }

    # Usage is only overwritten when the caller actually asked for it, so an
    # emotion-only injection keeps whatever the real pc_client last pushed.
    if any(key in body for key in ("current_app", "continuous_minutes", "today_minutes")):
        srv._pc_state = {
            "device": "simulator",
            "timestamp": now,
            "app_usage": {
                "current_app": str(body.get("current_app") or "unknown"),
                "continuous_time_minutes": _clamp(
                    body.get("continuous_minutes", 0), 0.0, 10_000.0, 0.0),
                "today_total_time_minutes": _clamp(
                    body.get("today_minutes", 0), 0.0, 10_000.0, 0.0),
            },
        }

    # Force a decision even when the signature matches the previous state,
    # bypassing the LLM minimum-interval clock, and let the injected legacy
    # emotion win over any live vision snapshot (the next real /vision/upload
    # restores it).
    srv._last_signature = None
    if hasattr(srv, "_last_decision_at"):
        srv._last_decision_at = None
    if hasattr(srv, "_vision_states"):
        srv._vision_states.clear()

    # `source` arrived with the state-machine work; stay callable either way.
    if "source" in inspect.signature(srv._handle_fusion).parameters:
        return await srv._handle_fusion(source="simulate")
    return await srv._handle_fusion()


# ── A5 / D1 / F1 / D2 / A7: read-only data ──────────────────────────────────

@router.get("/app/emotion/history")
@_guarded
async def get_app_emotion_history(hours: float = 24):
    return {"points": console_state.get_emotion_history(_clamp(hours, 0.1, 168.0, 24.0), 2000)}


@router.get("/app/usage")
@_guarded
async def get_app_usage():
    return console_state.get_usage_today()


@router.get("/app/metrics")
@_guarded
async def get_app_metrics():
    return console_state.get_metrics()


@router.get("/app/effect")
@_guarded
async def get_app_effect():
    return console_state.get_effect_stats()


@router.get("/app/logs")
@_guarded
async def get_app_logs(limit: int = 200):
    return {"lines": console_state.get_logs(int(_clamp(limit, 1, 500, 200)))}


# ── A6: one-click self-check ────────────────────────────────────────────────

def _check_tts() -> dict:
    """Both engines are optional; either one is enough to speak."""
    available, missing = [], []
    for name in ("edge_tts", "pyttsx3"):
        try:
            found = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            found = False
        (available if found else missing).append(name)
    detail = "available: %s" % (", ".join(available) or "none")
    if missing:
        detail += "; missing: %s" % ", ".join(missing)
    return {"name": "tts", "ok": bool(available), "detail": detail}


def _check_env() -> dict:
    """Config sanity — the failure mode that looks like 'the LLM is broken'."""
    problems, notes = [], []
    if not os.getenv("OPENAI_API_KEY"):
        problems.append("OPENAI_API_KEY is not set")
    if not os.getenv("OPENAI_BASE_URL"):
        problems.append("OPENAI_BASE_URL is not set")
    if os.getenv("PET_SECRET", _DEFAULT_SECRET) == _DEFAULT_SECRET:
        problems.append("PET_SECRET is still the default value; set your own secret in .env")
    if not _PI_BASE:
        problems.append("PI_BASE_URL is not set")
    return {"name": "env", "ok": not problems,
            "detail": "; ".join(problems + notes) or "Environment variables OK"}


async def _check_pi() -> dict:
    started = time.time()
    if not _PI_BASE:
        return {"name": "pi", "ok": False, "detail": "PI_BASE_URL is not set", "latency_ms": 0.0}
    try:
        resp = await asyncio.to_thread(
            requests.get, f"{_PI_BASE}/", headers=get_secret_headers(), timeout=3,
        )
        ok = getattr(resp, "status_code", 0) == 200
        detail = f"HTTP {getattr(resp, 'status_code', '?')} @ {_PI_BASE}"
    except Exception as e:  # noqa: BLE001 — any failure is just a red light
        ok, detail = False, f"{type(e).__name__}: {e}"
    return {"name": "pi", "ok": ok, "detail": detail[:200],
            "latency_ms": round((time.time() - started) * 1000, 1)}


def _invoke_health_llm():
    from pc.agent import llm
    return llm.invoke("Reply with exactly: OK")


async def _check_llm() -> dict:
    """Reaching the model at all is the signal — the exact wording is not."""
    started = time.time()
    ok, detail, usage, error = False, "", None, None
    try:
        resp = await asyncio.wait_for(asyncio.to_thread(_invoke_health_llm), 10)
        ok = True
        detail = _strip_think(str(getattr(resp, "content", "")))[:120] or "(empty reply)"
        usage = getattr(resp, "usage_metadata", None)
    except asyncio.TimeoutError:
        error = detail = "LLM timeout (>10s)"
    except Exception as e:  # noqa: BLE001
        error = detail = f"{type(e).__name__}: {e}"[:200]
    latency = round((time.time() - started) * 1000, 1)
    console_state.record_llm_call("health", latency, ok, usage, error)
    return {"name": "llm", "ok": ok, "detail": detail, "latency_ms": latency}


def _timed(name: str, check) -> dict:
    started = time.time()
    try:
        result = check()
    except Exception as e:  # noqa: BLE001
        result = {"name": name, "ok": False, "detail": f"{type(e).__name__}: {e}"[:200]}
    result["latency_ms"] = round((time.time() - started) * 1000, 1)
    return result


@router.post("/app/health/run")
@_guarded
async def post_app_health_run():
    """A6. Every probe is independent — one red light must not hide the others."""
    checks = [await _check_pi(), await _check_llm(),
              _timed("tts", _check_tts), _timed("env", _check_env)]
    return {"code": 200, "checks": checks}


# ── D3: LLM-written daily / weekly report ───────────────────────────────────

def _emotion_distribution(points: list[dict]) -> str:
    counts: dict[str, int] = {}
    for point in points:
        key = str(point.get("emotion", "neutral"))
        counts[key] = counts.get(key, 0) + 1
    if not counts:
        return "no data"
    total = sum(counts.values())
    ordered = sorted(counts.items(), key=lambda kv: -kv[1])[:5]
    return ", ".join(f"{k} {v}x ({round(v * 100 / total)}%)" for k, v in ordered)


def _report_material(period: str) -> str:
    """Compact digest of everything the report should mention."""
    usage = console_state.get_usage_today()
    per_app = sorted(usage.get("per_app", {}).items(), key=lambda kv: -kv[1])[:8]
    hours = 24 if period == "today" else 168
    emotions = console_state.get_emotion_history(hours, 500)
    effect = console_state.get_effect_stats()
    metrics = console_state.get_metrics()

    tool_counts: dict[str, int] = {}
    for record in console_state.get_decisions(20):
        tool = str(record.get("tool", "noop"))
        tool_counts[tool] = tool_counts.get(tool, 0) + 1
    tools_text = ", ".join(
        f"{k}×{v}" for k, v in sorted(tool_counts.items(), key=lambda kv: -kv[1])
    ) or "none"

    rate = effect.get("rate")
    rate_text = "no data yet" if rate is None else f"{round(rate * 100)}%"

    return "\n".join([
        f"Period: {'today' if period == 'today' else 'this week'}",
        f"Total usage today: {usage.get('today_total_min', 0)} minutes",
        "Top apps (minutes): " + (", ".join(f"{a} {m}" for a, m in per_app) or "no data"),
        f"Emotion distribution (last {hours} hours, {len(emotions)} samples): {_emotion_distribution(emotions)}",
        f"Reminders: {effect.get('total', 0)} total, {effect.get('responded', 0)} responded, "
        f"Response rate {rate_text} (switching apps or getting up within {effect.get('window_min', 5)} minutes counts as a response)",
        f"Tools used in recent decisions: {tools_text}",
        f"LLM calls: {metrics.get('calls', 0)}, failures: {metrics.get('failures', 0)}, "
        f"average latency {metrics.get('avg_latency_ms', 0)} ms",
    ])


@router.post("/app/report")
@_guarded
async def post_app_report(request: Request):
    """D3: feed the period's stats to the LLM and let it speak as the pet."""
    from langchain_core.messages import HumanMessage, SystemMessage

    from pc import server as srv
    from pc.agent import llm

    body = await _read_json(request)
    period = str(body.get("period") or "today")
    if period not in ("today", "week"):
        return _err(400, "period must be 'today' or 'week'")

    prompt_vars = console_state.get_prompt_vars()
    system = (
        f"You are {prompt_vars['pet_name']}, the user's desktop pet.\n"
        f"{prompt_vars['persona_style']}\n"
        f"Write a 100-150 word {'daily' if period == 'today' else 'weekly'} summary report "
        "in English, speaking to the owner in the first person. It must cover: usage "
        "duration, main apps, emotional tone, and reminders and how they were responded "
        "to, ending with one concrete suggestion. "
        "Output only the body text — no title, no list, no markdown, no emoji."
    )
    messages = [SystemMessage(content=system),
                HumanMessage(content=_report_material(period))]

    started = time.time()
    try:
        # Same lock as the sensor path: never two LLM runs at once.
        async with srv._agent_lock:
            resp = await asyncio.wait_for(asyncio.to_thread(llm.invoke, messages), 30)
    except asyncio.TimeoutError:
        console_state.record_llm_call("report", (time.time() - started) * 1000,
                                      False, None, "report timeout (>30s)")
        return _err(500, "report timeout (>30s)")
    except Exception as e:  # noqa: BLE001
        console_state.record_llm_call("report", (time.time() - started) * 1000,
                                      False, None, str(e))
        return _err(500, f"report failed: {e}")

    latency = (time.time() - started) * 1000
    console_state.record_llm_call("report", latency, True,
                                  getattr(resp, "usage_metadata", None), None)
    return {"code": 200, "period": period,
            "report": _strip_think(str(getattr(resp, "content", ""))),
            "latency_ms": round(latency, 1)}


# ── D4: CSV export ──────────────────────────────────────────────────────────

def _chat_csv() -> tuple[str, str]:
    """Chat history has no JSONL file — build the CSV from live memory."""
    from pc import server as srv

    with srv._chat_lock:
        history = list(srv._chat_history)
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["role", "content"])
    for message in history:
        writer.writerow([message.get("role", ""), message.get("content", "")])
    filename = f"pet_chat_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    return filename, "﻿" + buffer.getvalue()


@router.get("/app/export/{kind}")
@_guarded
async def get_app_export(kind: str):
    """kind ∈ decisions|emotion|usage|chat. UTF-8 BOM keeps Excel happy."""
    if kind == "chat":
        filename, text = _chat_csv()
    else:
        try:
            filename, text = console_state.export_csv(kind)
        except KeyError:
            return _err(404, f"unknown export kind: {kind}")
    return Response(
        content=text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
