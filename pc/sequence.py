"""Safe background executor for LLM-generated multi-step behaviours.

After the chat LLM emits a single `execute_sequence` tool call, this module
runs the validated plan steps serially in a daemon worker thread.  While a
sequence is active:

- the sensor fusion path skips LLM decisions (returns "sequence active"),
- `/voice` and `/transcribe` return 423 Locked,
- `edge_danger` (or an external emergency stop) from the latest `_pi_state`
  aborts the sequence immediately and posts an emergency stop to Pi.

Each motor tool returns after the ESP32 accepts the bounded command.  This
executor then waits for that command's effective duration before dispatching
the next step, checking abort/edge state throughout the wait.  The LLM is
**not** invoked per step; steps dispatch directly to the same tool functions
the graph tools node uses (`pc.tools._tools_by_name`).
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
_TIMEOUT_SECONDS = max(1.0, float(os.getenv("SEQUENCE_TIMEOUT_SECONDS", "90")))
_MAX_STEPS = max(1, int(os.getenv("SEQUENCE_MAX_STEPS", "8")))
_POLL_SECONDS = 0.05

# Tools allowed inside a sequence. emergency_stop is intentionally absent
# (sequences must not bypass themselves); noop / warn_user / comfort_user are
# sensor-path concepts and do not belong in a multi-step behavior plan.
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
    """Mutable in-memory state for one running (or finished) sequence."""
    id: str
    name: str
    steps: list[dict]
    pre_speak: str = ""
    post_speak: str = ""
    current_step: int = -1
    status: str = "pending"  # pending|running|completed|aborted|failed
    abort_reason: str = ""
    started_at: float = 0.0
    finished_at: float = 0.0
    results: list[dict] = field(default_factory=list)
    rejected: bool = False  # True when start_sequence refused (concurrent)


# Module-level singleton. Only one sequence can be active at a time.
_ACTIVE: SequenceState | None = None
_ABORT_EVENT = threading.Event()
_LOCK = threading.RLock()


def get_max_steps() -> int:
    """Read by tools.py for validation messages."""
    return _MAX_STEPS


def is_sequence_active() -> bool:
    """True iff a sequence is currently pending or running."""
    with _LOCK:
        return _ACTIVE is not None and _ACTIVE.status in {"pending", "running"}


def snapshot() -> dict:
    """JSON-friendly snapshot consumed by /app/state."""
    with _LOCK:
        state = _ACTIVE
        if state is None:
            return {"active": False, "sequence": None}
        elapsed = 0.0
        if state.started_at:
            elapsed = time.time() - state.started_at
        return {
            "active": state.status in {"pending", "running"},
            "sequence": {
                "id": state.id,
                "name": state.name,
                "status": state.status,
                "current_step": state.current_step,
                "total_steps": len(state.steps),
                "started_at": state.started_at,
                "finished_at": state.finished_at,
                "elapsed_s": round(elapsed, 2),
                "pre_speak": state.pre_speak,
                "post_speak": state.post_speak,
                "abort_reason": state.abort_reason,
                "steps": list(state.results),
            },
        }


def _validated_plan(plan: dict) -> tuple[list[dict] | None, str]:
    actions = plan.get("actions")
    if not isinstance(actions, list) or not actions:
        return None, "actions must be a non-empty list"
    if len(actions) > _MAX_STEPS:
        return None, f"actions length {len(actions)} exceeds max {_MAX_STEPS}"
    normalized = []
    for index, step in enumerate(actions):
        if not isinstance(step, dict):
            return None, f"actions[{index}] must be an object"
        name = step.get("tool")
        if name not in SEQUENCE_ALLOWED_TOOLS:
            return None, f"actions[{index}] tool '{name}' is not allowed"
        args = step.get("args") or {}
        if not isinstance(args, dict):
            return None, f"actions[{index}] args must be an object"
        on_error = step.get("on_error", "abort")
        if on_error not in {"abort", "continue"}:
            return None, f"actions[{index}] on_error must be abort or continue"
        normalized.append({"tool": name, "args": args, "on_error": on_error})
    return normalized, ""


def start_sequence(plan: dict) -> dict:
    """Validate-then-spawn. Returns a small status dict for the caller.

    The tool layer (`pc.tools.execute_sequence`) inspects `accepted` and
    `error` to decide whether to surface `"FAILED: ..."` or
    `"sequence accepted: ..."`.
    """
    global _ACTIVE
    steps, error = _validated_plan(plan)
    if steps is None:
        return {"accepted": False, "error": error}

    with _LOCK:
        if _ACTIVE is not None and _ACTIVE.status in {"pending", "running"}:
            # Mark the existing one as rejected so callers can introspect
            _ACTIVE.rejected = True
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
    logger.info(
        "[Sequence] started id=%s name=%s steps=%d",
        state.id, state.name, len(state.steps),
    )
    return {"accepted": True, "id": state.id, "steps": len(steps)}


def abort_sequence(reason: str = "manual", stop_robot: bool = True) -> bool:
    """Signal the worker to stop at the next step boundary.

    Returns True if there was a running sequence to abort.  When
    `stop_robot` is true an emergency stop is also posted to the Pi.
    """
    with _LOCK:
        if _ACTIVE is None or _ACTIVE.status not in {"pending", "running"}:
            return False
        _ACTIVE.status = "aborted"
        _ACTIVE.abort_reason = reason
        _ABORT_EVENT.set()
    logger.info("[Sequence] abort requested reason=%s", reason)
    if stop_robot:
        _post_stop(emergency=True)
    return True


def _edge_danger() -> bool:
    """Read the latest _pi_state safety flag without taking a lock."""
    try:
        from pc import server as srv
        state = getattr(srv, "_pi_state", None) or {}
        safety = state.get("safety") or {}
        return bool(safety.get("edge_detected"))
    except Exception:  # noqa: BLE001 — best effort
        return False


def _emergency_stop_active() -> bool:
    """True when the most recent Pi upload includes an emergency flag."""
    try:
        from pc import server as srv
        state = getattr(srv, "_pi_state", None) or {}
        safety = state.get("safety") or {}
        # Pi may include `emergency` directly, or surface it via safety field
        return bool(safety.get("emergency") or safety.get("emergency_stop_requested"))
    except Exception:  # noqa: BLE001 — best effort
        return False


def _post_stop(emergency: bool) -> None:
    """Direct /stop to Pi (bypasses the sensor LLM path)."""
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


def _post_speak(text: str) -> None:
    """Reuse Pi's /speak endpoint. Best-effort; failure is logged, not raised."""
    if not text or not _PI_BASE:
        return
    try:
        requests.post(
            f"{_PI_BASE}/speak",
            json={"text": text[:500], "tone": "friendly", "language": text_language(text)},
            headers=get_secret_headers(),
            timeout=35,
        )
    except requests.RequestException as exc:
        logger.warning("[Sequence] speech failed: %s", exc)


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


def _worker(state: SequenceState) -> None:
    """Background thread: run each step, update state.results, record decision."""
    # Late imports: avoid circular import with pc.tools at module load time.
    from pc.console_state import record_decision
    from pc.tools import _tools_by_name

    started_monotonic = time.monotonic()
    deadline = started_monotonic + _TIMEOUT_SECONDS
    with _LOCK:
        if state.status == "aborted":
            return
        state.status = "running"
        state.started_at = time.time()

    _post_speak(state.pre_speak)
    for index, step in enumerate(state.steps):
        if _ABORT_EVENT.is_set():
            break
        if _edge_danger():
            abort_sequence("edge_danger", stop_robot=True)
            break
        # External emergency stop request (e.g., console manual /app/control
        # emergency_stop forwards to Pi directly; executor should stop too)
        if _emergency_stop_active():
            abort_sequence("emergency_stop", stop_robot=True)
            break
        if time.monotonic() >= deadline:
            abort_sequence("sequence_timeout", stop_robot=True)
            break

        started = time.monotonic()
        tool = _tools_by_name.get(step["tool"])
        try:
            result = (
                f"FAILED: tool '{step['tool']}' not found"
                if tool is None
                else str(tool.invoke(step["args"]))
            )
        except Exception as exc:  # noqa: BLE001 — propagate as FAILED, like tools node does
            logger.exception("[Sequence] step %d failed", index)
            result = f"FAILED: {type(exc).__name__}: {exc}"
        failed = result.startswith("FAILED:")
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
        elif not failed and step["tool"] in {"play_voice", "robot_speak"}:
            # These tools normally return text for the outer voice pipeline;
            # a background sequence must explicitly send it to Pi TTS.
            _post_speak(result)
    else:
        with _LOCK:
            if state.status == "running":
                state.status = "completed"

    with _LOCK:
        if state.status == "running":
            state.status = "aborted"
            state.abort_reason = state.abort_reason or "cancelled"
        state.finished_at = time.time()
        status = state.status

    # Post-speak only when the whole sequence completed cleanly
    if status == "completed":
        _post_speak(state.post_speak)

    # Record aggregate decision (one row, steps sub-list)
    try:
        record_decision(
            source="chat_sequence",
            fusion=None,
            action={
                "tool": "execute_sequence",
                "args": {
                    "name": state.name,
                    "actions": [
                        {"tool": s["tool"], "args": s.get("args") or {}}
                        for s in state.steps
                    ],
                },
                "result": f"sequence {status}: {len(state.results)}/{len(state.steps)} steps",
                "path": ["llm", "sequence_executor"] + [
                    r.get("tool", "?") for r in state.results
                ],
            },
            latency_ms=(time.monotonic() - started_monotonic) * 1000,
            note=f"sequence={state.name} id={state.id} status={status}",
            steps=list(state.results),
        )
    except Exception:  # noqa: BLE001
        logger.exception("[Sequence] could not record result")

    logger.info(
        "[Sequence] finished id=%s status=%s steps=%d/%d reason=%s",
        state.id, status, len(state.results), len(state.steps), state.abort_reason,
    )
