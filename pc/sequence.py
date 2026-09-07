"""Safe background executor for LLM-generated multi-step behaviours.

Each motor tool returns after the ESP32 accepts the bounded command.  This
executor then waits for that command's effective duration before dispatching
the next step, checking abort/edge state throughout the wait.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
import re
import threading
import time
import uuid
from typing import Any

import requests
from dotenv import load_dotenv

from comm.auth import get_secret_headers
from voice.dialogue import text_language

load_dotenv()

logger = logging.getLogger(__name__)

_PI_BASE = os.getenv("PI_BASE_URL", "").strip().rstrip("/")
_TIMEOUT_SECONDS = max(1.0, float(os.getenv("SEQUENCE_TIMEOUT_SECONDS", "60")))
_MAX_STEPS = max(1, int(os.getenv("SEQUENCE_MAX_STEPS", "8")))
_POLL_SECONDS = 0.05

SEQUENCE_ALLOWED_TOOLS = frozenset({
    "set_expression",
    "move_forward",
    "move_backward",
    "turn_left",
    "turn_right",
    "turn_around",
    "spin",
    "stop_robot",
    "play_voice",
    "robot_speak",
})
_MOTION_TOOLS = {
    "move_forward", "move_backward", "turn_left", "turn_right",
    "turn_around", "spin",
}
_DURATION_RE = re.compile(r"(?:duration=|for\s+)([0-9]+(?:\.[0-9]+)?)s")


@dataclass
class SequenceState:
    id: str
    name: str
    steps: list[dict]
    pre_speak: str = ""
    post_speak: str = ""
    current_step: int = -1
    status: str = "pending"
    abort_reason: str = ""
    started_at: float = 0.0
    finished_at: float = 0.0
    results: list[dict] = field(default_factory=list)


_ACTIVE: SequenceState | None = None
_ABORT_EVENT = threading.Event()
_LOCK = threading.RLock()
_CANCEL_EPOCH = 0


def cancellation_epoch():
    with _LOCK:
        return _CANCEL_EPOCH


def get_max_steps() -> int:
    return _MAX_STEPS


def is_sequence_active() -> bool:
    with _LOCK:
        return _ACTIVE is not None and _ACTIVE.finished_at == 0


def snapshot() -> dict:
    with _LOCK:
        state = _ACTIVE
        if state is None:
            return {"active": False, "sequence": None}
        return {
            "active": is_sequence_active(),
            "sequence": {
                "id": state.id,
                "name": state.name,
                "status": state.status,
                "current_step": state.current_step,
                "total_steps": len(state.steps),
                "started_at": state.started_at,
                "finished_at": state.finished_at,
                "abort_reason": state.abort_reason,
                "steps": list(state.results),
            },
        }


def _validated_plan(plan: dict) -> tuple[list[dict] | None, str]:
    actions = plan.get("actions")
    if not isinstance(actions, list):
        return None, "actions must be a list"
    if len(actions) > _MAX_STEPS:
        return None, f"actions length {len(actions)} exceeds max {_MAX_STEPS}"
    normalized = []
    for index, step in enumerate(actions):
        if not isinstance(step, dict):
            return None, f"actions[{index}] must be an object"
        name = step.get("tool")
        from pc.tools import _tools_by_name
        if not isinstance(name, str) or name not in _tools_by_name:
            return None, f"actions[{index}] tool '{name}' is not allowed"
        args = step.get("args", {})
        if not isinstance(args, dict):
            return None, f"actions[{index}] args must be an object"
        on_error = step.get("on_error", "abort")
        if on_error != "abort":
            return None, f"actions[{index}] on_error must be abort"
        if name == 'emergency_stop' and index != len(actions) - 1:
            return None, 'emergency_stop must be the last step'
        tool = _tools_by_name[name]
        if hasattr(tool, 'get_input_schema'):
            schema = tool.get_input_schema()
            try:
                if set(args) - set(schema.model_fields):
                    raise ValueError('unknown parameter')
                schema.model_validate(args, strict=True)
            except Exception as exc:
                return None, f"actions[{index}] invalid args: {exc}"
        normalized.append({"tool": name, "args": args, "on_error": on_error})
    return normalized, ""


def start_sequence(plan: dict, expected_epoch=None) -> dict:
    global _ACTIVE
    steps, error = _validated_plan(plan)
    if steps is None:
        return {"accepted": False, "error": error}

    with _LOCK:
        if expected_epoch is not None and expected_epoch != _CANCEL_EPOCH:
            return {"accepted": False, "error": "planning cancelled by stop"}
        if is_sequence_active():
            return {
                "accepted": False,
                "error": "a sequence is already running",
                "existing_id": _ACTIVE.id,
            }
        state = SequenceState(
            id=uuid.uuid4().hex[:8],
            name=str(plan.get("name") or "sequence").strip()[:60] or "sequence",
            steps=steps,
            pre_speak=str(plan.get("pre_speak") or "").strip()[:500],
            post_speak=str(plan.get("post_speak") or "").strip()[:500],
        )
        _ACTIVE = state
        _ABORT_EVENT.clear()

    threading.Thread(
        target=_worker,
        args=(state,),
        name=f"sequence-{state.id}",
        daemon=True,
    ).start()
    return {"accepted": True, "id": state.id, "steps": len(steps)}


def abort_sequence(reason: str = "manual", stop_robot: bool = True) -> bool:
    global _CANCEL_EPOCH
    with _LOCK:
        _CANCEL_EPOCH += 1
        if _ACTIVE is None or _ACTIVE.status not in {"pending", "running", "cancelling"}:
            return False
        _ACTIVE.status = "cancelling"
        _ACTIVE.abort_reason = reason
        _ABORT_EVENT.set()
    if stop_robot:
        _post_stop(emergency=True)
    return True


def _edge_danger() -> bool:
    try:
        from pc import server as srv
        state = getattr(srv, "_pi_state", None) or {}
        safety = state.get("safety") or {}
        return bool(safety.get("edge_detected"))
    except Exception:
        return False


def _post_stop(emergency: bool) -> None:
    if not _PI_BASE:
        logger.error("[Sequence] PI_BASE_URL is not configured; cannot stop Pi")
        return
    try:
        response = requests.post(
            f"{_PI_BASE}/stop",
            json={"emergency": emergency},
            headers=get_secret_headers(),
            timeout=5,
        )
        if response.status_code != 200:
            logger.error("[Sequence] stop rejected: HTTP %s", response.status_code)
    except requests.RequestException as exc:
        logger.error("[Sequence] stop failed: %s", exc)


def _post_speak(text: str, tone: str = 'friendly', voice_key: str = '') -> None:
    if not text:
        return
    if not _PI_BASE:
        raise RuntimeError('PI_BASE_URL missing; speech cannot complete')
    from pc.server import _tts_prefs
    payload = {"text": text, "tone": tone, "language": text_language(text),
               **_tts_prefs()}
    if voice_key:
        payload['voice_key'] = voice_key
    try:
        response = requests.post(
            f"{_PI_BASE}/speak",
            json=payload,
            headers=get_secret_headers(),
            timeout=35,
        )
        response.raise_for_status()
        body = response.json()
        if body.get('status') not in {None, 'success', 'ok'}:
            raise RuntimeError(f"speech failed: {body}")
    except requests.RequestException as exc:
        raise RuntimeError(f"speech failed: {exc}") from exc


def _motion_wait_seconds(tool_name: str, args: dict, result: str) -> float:
    match = _DURATION_RE.search(result)
    if match:
        return max(0.0, float(match.group(1)))
    if tool_name in {"move_forward", "move_backward"}:
        return max(0.1, min(float(args.get("duration", 2.0)), 30.0))
    from pc import tools
    quarters = {
        "turn_left": 1,
        "turn_right": 1,
        "turn_around": 2,
        "spin": 4,
    }.get(tool_name, 0)
    return tools._TURN_90_SECONDS * quarters


def _wait_motion(state: SequenceState, seconds: float, deadline: float) -> bool:
    motion_deadline = time.monotonic() + seconds
    while time.monotonic() < motion_deadline:
        remaining = max(0.0, motion_deadline - time.monotonic())
        if _ABORT_EVENT.wait(timeout=min(_POLL_SECONDS, remaining)):
            return False
        if time.monotonic() >= deadline:
            abort_sequence("sequence_timeout", stop_robot=True)
            return False
        if _edge_danger():
            abort_sequence("edge_danger", stop_robot=True)
            return False
    return True


def _confirm_motion_complete(state, deadline):
    """ACK/time alone is insufficient: require ESP32's live stopped state."""
    while not _ABORT_EVENT.is_set():
        if time.monotonic() >= deadline:
            raise TimeoutError('motion completion timed out')
        response = requests.get(f'{_PI_BASE}/motion/status',
                                headers=get_secret_headers(), timeout=3)
        response.raise_for_status()
        hardware = response.json().get('hardware', {})
        active = hardware.get('active_motion')
        if active == 'stop':
            return True
        if active not in {'forward', 'backward', 'left', 'right'}:
            raise RuntimeError('missing or invalid hardware completion state')
        if _edge_danger():
            abort_sequence('edge_danger')
            return False
        _ABORT_EVENT.wait(.1)
    return False


def _worker(state):
    # Timer requests stop even if a synchronous tool is still blocked on I/O.
    # Keep ownership until that invocation exits: Python cannot safely kill it.
    def expire():
        with _LOCK:
            if _ACTIVE is not state or not is_sequence_active():
                return
            abort_sequence('sequence_timeout', stop_robot=False)
        _post_stop(emergency=True)
    timer = threading.Timer(_TIMEOUT_SECONDS, expire)
    timer.daemon = True
    timer.start()
    try:
        _execute_worker(state)
    except Exception as exc:
        logger.exception('sequence failed')
        with _LOCK:
            state.status = 'failed'
            state.abort_reason = str(exc)
        _post_stop(emergency=True)
    finally:
        timer.cancel()
        # A watchdog already sending STOP must finish before another sequence
        # acquires ownership, otherwise that STOP could cancel the next job.
        timer.join()
        # Stop once more after a late in-flight tool returns following abort.
        if _ABORT_EVENT.is_set():
            _post_stop(emergency=True)
        with _LOCK:
            if state.status in {'running', 'pending', 'cancelling'}:
                state.status = 'aborted'
            state.finished_at = time.time()


def _execute_worker(state: SequenceState) -> None:
    from pc.console_state import record_decision
    from pc.tools import _tools_by_name

    started_monotonic = time.monotonic()
    deadline = started_monotonic + _TIMEOUT_SECONDS
    with _LOCK:
        if _ABORT_EVENT.is_set():
            return
        state.status = "running"
        state.started_at = time.time()

    _post_speak(state.pre_speak)
    for index, step in enumerate(state.steps):
        if _ABORT_EVENT.is_set():
            break
        if step['tool'] in _MOTION_TOOLS and _edge_danger():
            abort_sequence("edge_danger", stop_robot=True)
            break
        if time.monotonic() >= deadline:
            abort_sequence("sequence_timeout", stop_robot=True)
            break

        started = time.monotonic()
        with _LOCK:
            state.current_step = index
        from pc import console_state
        if step['tool'] in _MOTION_TOOLS and not console_state.is_move_enabled():
            raise RuntimeError('movement disabled')
        if step['tool'] in {'robot_speak', 'play_voice'} and not console_state.is_voice_enabled():
            raise RuntimeError('voice disabled')
        tool = _tools_by_name.get(step["tool"])
        try:
            result = (
                f"FAILED: tool '{step['tool']}' not found"
                if tool is None
                else str(tool.invoke(step["args"]))
            )
        except Exception as exc:
            logger.exception("[Sequence] step %d failed", index)
            result = f"FAILED: {type(exc).__name__}: {exc}"
        failed = result.startswith(("FAILED:", "error:", "unknown message:"))
        item = {
            "step": index,
            "tool": step["tool"],
            "args": step["args"],
            "status": "failed" if failed else "ok",
            "result": result[:500],
            "latency_ms": round((time.monotonic() - started) * 1000, 1),
        }
        with _LOCK:
            state.current_step = index
            state.results.append(item)

        if failed and step["on_error"] == "abort":
            with _LOCK:
                state.status = "failed"
                state.abort_reason = f"step {index} failed"
            _post_stop(emergency=False)
            break

        if not failed and step["tool"] in _MOTION_TOOLS:
            wait_s = _motion_wait_seconds(step["tool"], step["args"], result)
            item["wait_seconds"] = round(wait_s, 3)
            if not _wait_motion(state, wait_s, deadline):
                break
            if not _confirm_motion_complete(state, deadline):
                break
        elif not failed and step["tool"] in {"play_voice", "robot_speak"}:
            # These tools normally return text for the outer voice pipeline;
            # a background sequence must explicitly send it to Pi TTS.
            if not _ABORT_EVENT.is_set():
                _post_speak(result, tone=step['args'].get('tone', 'friendly'),
                            voice_key=step['args'].get('message', ''))
    else:
        if not _ABORT_EVENT.is_set():
            _post_speak(state.post_speak)
        with _LOCK:
            if state.status == 'running':
                state.status = 'completed'

    with _LOCK:
        if state.status == "running":
            state.status = "aborted"
            state.abort_reason = state.abort_reason or "cancelled"
        status = state.status

    try:
        record_decision(
            source="chat_sequence",
            fusion=None,
            action={
                "tool": "execute_sequence",
                "args": {"name": state.name},
                "result": f"sequence {status}: {len(state.results)}/{len(state.steps)} steps",
                "path": ["llm", "sequence_executor"],
            },
            latency_ms=(time.monotonic() - started_monotonic) * 1000,
            note=f"sequence={state.name} id={state.id}",
            steps=list(state.results),
        )
    except Exception:
        logger.exception("[Sequence] could not record result")
