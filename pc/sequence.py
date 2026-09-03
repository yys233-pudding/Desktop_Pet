"""
pc/sequence.py
==============
Background sequence executor.

After the chat LLM emits a single `execute_sequence` tool call (its one
allowed tool per turn), this module runs the validated plan steps serially
in a daemon worker thread. While a sequence is active:

- `_handle_fusion` skips sensor LLM decisions (returns "sequence active").
- `/voice` and `/transcribe` return 423 Locked.
- `edge_danger` from the latest `_pi_state` aborts the sequence immediately
  and posts an emergency stop to Pi (no sensor LLM round-trip).

The LLM is **not** invoked per step. Steps dispatch directly to the same
tool functions the graph tools node uses (`pc.tools._tools_by_name`).
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import requests
from dotenv import load_dotenv

from comm.auth import get_secret_headers

load_dotenv()

logger = logging.getLogger(__name__)

_PI_BASE = os.getenv("PI_BASE_URL", "http://10.21.31.23:8000")

# ── Tunables (env, server-side only) ────────────────────────────────────────

_SEQUENCE_TIMEOUT_SECONDS = max(
    1.0, float(os.getenv("SEQUENCE_TIMEOUT_SECONDS", "90"))
)
_SEQUENCE_MAX_STEPS = max(1, int(os.getenv("SEQUENCE_MAX_STEPS", "8")))

# Tools allowed inside a sequence. emergency_stop is intentionally absent
# (sequences must not bypass themselves); noop / warn_user / comfort_user are
# sensor-path concepts and do not belong in a multi-step behavior plan.
SEQUENCE_ALLOWED_TOOLS = frozenset({
    "set_expression", "move_forward", "move_backward",
    "turn_left", "turn_right", "turn_around",
    "stop_robot", "play_voice", "robot_speak",
})

# ── State ───────────────────────────────────────────────────────────────────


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
_LOCK = threading.Lock()


# ── Public API ──────────────────────────────────────────────────────────────


def is_sequence_active() -> bool:
    """True iff a sequence is currently in `running` state."""
    return _ACTIVE is not None and _ACTIVE.status == "running"


def get_max_steps() -> int:
    """Read by tools.py for validation messages."""
    return _SEQUENCE_MAX_STEPS


def snapshot() -> dict:
    """JSON-friendly snapshot consumed by /app/state."""
    with _LOCK:
        if _ACTIVE is None:
            return {"active": False, "sequence": None}
        st = _ACTIVE
        elapsed = 0.0
        if st.started_at:
            elapsed = time.monotonic() - st.started_at
        return {
            "active": st.status == "running",
            "sequence": {
                "id": st.id,
                "name": st.name or (f"seq-{st.id[:6]}"),
                "status": st.status,
                "current_step": st.current_step,
                "total_steps": len(st.steps),
                "started_at": st.started_at,
                "elapsed_s": round(elapsed, 2),
                "pre_speak": st.pre_speak,
                "post_speak": st.post_speak,
                "abort_reason": st.abort_reason,
                "steps": list(st.results),
            },
        }


def start_sequence(plan: dict) -> dict:
    """Validate-then-spawn. Returns a small status dict for the caller.

    The tool layer (`pc.tools.execute_sequence`) inspects `accepted` and `error`
    to decide whether to surface `"FAILED: ..."` or `"sequence accepted: ..."`.
    """
    global _ACTIVE
    name = (plan.get("name") or "").strip()
    pre_speak = (plan.get("pre_speak") or "").strip()
    post_speak = (plan.get("post_speak") or "").strip()
    raw_actions = plan.get("actions") or []

    # Validation (also re-checked at tool layer, but defense in depth)
    if not isinstance(raw_actions, list) or not raw_actions:
        return {"accepted": False, "error": "actions must be a non-empty list"}
    if len(raw_actions) > _SEQUENCE_MAX_STEPS:
        return {
            "accepted": False,
            "error": f"actions length {len(raw_actions)} exceeds max {_SEQUENCE_MAX_STEPS}",
        }
    for i, step in enumerate(raw_actions):
        if not isinstance(step, dict):
            return {"accepted": False, "error": f"actions[{i}] must be a dict"}
        tool = step.get("tool")
        if tool not in SEQUENCE_ALLOWED_TOOLS:
            return {
                "accepted": False,
                "error": f"actions[{i}] tool '{tool}' not allowed in sequence",
            }
        args = step.get("args")
        if args is not None and not isinstance(args, dict):
            return {"accepted": False, "error": f"actions[{i}] args must be a dict"}
        on_error = step.get("on_error", "abort")
        if on_error not in ("abort", "continue"):
            return {
                "accepted": False,
                "error": f"actions[{i}] on_error must be 'abort' or 'continue'",
            }

    # Concurrent sequences are rejected
    with _LOCK:
        if _ACTIVE is not None and _ACTIVE.status == "running":
            # Mark the existing one as rejected so callers can introspect
            _ACTIVE.rejected = True
            return {
                "accepted": False,
                "error": "a sequence is already running",
                "existing_id": _ACTIVE.id,
            }

        # Fresh state
        st = SequenceState(
            id=uuid.uuid4().hex[:8],
            name=name or f"seq-{uuid.uuid4().hex[:6]}",
            steps=[
                {
                    "tool": s.get("tool"),
                    "args": s.get("args") or {},
                    "on_error": s.get("on_error", "abort"),
                }
                for s in raw_actions
            ],
            pre_speak=pre_speak,
            post_speak=post_speak,
        )
        st.status = "pending"
        _ACTIVE = st
        _ABORT_EVENT.clear()

    # Spawn worker outside the lock
    thread = threading.Thread(
        target=_executor_worker,
        args=(st,),
        name=f"sequence-{st.id}",
        daemon=True,
    )
    thread.start()

    logger.info(
        "[Sequence] started id=%s name=%s steps=%d",
        st.id, st.name, len(st.steps),
    )
    return {"accepted": True, "id": st.id, "steps": len(st.steps)}


def abort_sequence(reason: str = "manual") -> bool:
    """Signal the worker to stop at the next step boundary.

    Returns True if there was a running sequence to abort.
    """
    global _ACTIVE
    with _LOCK:
        if _ACTIVE is None or _ACTIVE.status != "running":
            return False
        _ACTIVE.abort_reason = reason
        _ACTIVE.status = "aborted"
    _ABORT_EVENT.set()
    logger.info("[Sequence] abort requested reason=%s", reason)
    return True


# ── Worker ──────────────────────────────────────────────────────────────────


def _executor_worker(state: SequenceState) -> None:
    """Background thread: run each step, update state.results, record decision."""
    # Late imports: avoid circular import with pc.tools at module load time.
    from pc.console_state import record_decision
    from pc.tools import _tools_by_name

    with _LOCK:
        state.status = "running"
        state.started_at = time.monotonic()
        state.current_step = -1

    # Play pre_speak through the same /speak channel the sensor path uses
    if state.pre_speak:
        _post_speak(state.pre_speak, tone="friendly")

    seq_completed = True
    total_ms = 0.0

    for i, step in enumerate(state.steps):
        # Cooperative abort
        if _ABORT_EVENT.is_set():
            seq_completed = False
            break

        # Wall-clock timeout
        elapsed = time.monotonic() - state.started_at
        if elapsed > _SEQUENCE_TIMEOUT_SECONDS:
            with _LOCK:
                state.status = "failed"
                state.abort_reason = "timeout"
                state.current_step = i
            seq_completed = False
            break

        # Edge danger → abort + emergency stop
        if _edge_danger():
            _post_emergency_stop()
            with _LOCK:
                state.status = "aborted"
                state.abort_reason = "edge_danger"
                state.current_step = i
            seq_completed = False
            break

        # External emergency stop request (e.g., console manual /app/control
        # emergency_stop forwards to Pi directly; executor should stop too)
        if _emergency_stop_active():
            with _LOCK:
                state.status = "aborted"
                state.abort_reason = "emergency_stop"
                state.current_step = i
            seq_completed = False
            break

        tool_obj = _tools_by_name.get(step["tool"])
        if tool_obj is None:
            # Should not happen (validation at start_sequence), but be safe
            result_str = f"FAILED: tool '{step['tool']}' not found"
            step_status = "failed"
        else:
            t0 = time.monotonic()
            try:
                result_str = str(tool_obj.invoke(step.get("args") or {}))
            except Exception as e:  # noqa: BLE001 — propagate as FAILED, like tools node does
                logger.exception("[Sequence] step %d raised", i)
                result_str = f"FAILED: {type(e).__name__}: {e}"
            latency_ms = round((time.monotonic() - t0) * 1000, 1)
            step_status = "ok" if not _is_failed(result_str) else "failed"

        with _LOCK:
            state.current_step = i
            state.results.append({
                "step": i,
                "tool": step["tool"],
                "args": step.get("args") or {},
                "status": step_status,
                "result": result_str[:500],
                "latency_ms": latency_ms if tool_obj is not None else 0.0,
            })

        if step_status == "failed":
            if step.get("on_error", "abort") == "abort":
                with _LOCK:
                    state.status = "failed"
                    state.abort_reason = f"step {i} failed: {result_str[:80]}"
                seq_completed = False
                break
            # on_error=continue: keep going, mark step failed, sequence still runs

    total_ms = round((time.monotonic() - state.started_at) * 1000, 1)

    with _LOCK:
        if seq_completed and state.status == "running":
            state.status = "completed"
        state.finished_at = time.monotonic()
        state.current_step = len(state.results)

    # Post-speak only when the whole sequence completed cleanly
    if state.status == "completed" and state.post_speak:
        _post_speak(state.post_speak, tone="friendly")

    # Record aggregate decision (one row, steps sub-list)
    try:
        path = ["llm", "sequence_executor"] + [
            r.get("tool", "?") for r in state.results
        ]
        if state.status == "completed":
            result_str = f"sequence completed: {len(state.results)}/{len(state.steps)} steps"
        else:
            result_str = f"sequence {state.status}: {state.abort_reason}"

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
                "result": result_str,
                "path": path,
            },
            latency_ms=total_ms,
            note=f"sequence={state.name} id={state.id} status={state.status}",
            suppressed=False,
            steps=list(state.results),
        )
    except Exception as e:  # noqa: BLE001
        logger.error("[Sequence] failed to record decision: %s", e, exc_info=True)

    logger.info(
        "[Sequence] finished id=%s status=%s steps=%d/%d reason=%s",
        state.id, state.status, len(state.results), len(state.steps), state.abort_reason,
    )


# ── Helpers ─────────────────────────────────────────────────────────────────


def _is_failed(s: str) -> bool:
    """Match the FAILED: convention shared by all pc/tools.py tools."""
    return isinstance(s, str) and s.startswith("FAILED:")


def _post_speak(text: str, tone: str) -> None:
    """Reuse Pi's /speak endpoint. Best-effort; failure is logged, not raised."""
    try:
        resp = requests.post(
            f"{_PI_BASE}/speak",
            json={"text": text[:500], "tone": tone},
            headers=get_secret_headers(),
            timeout=30,
        )
        if resp.status_code != 200:
            logger.warning("[Sequence] pre/post speak HTTP %s", resp.status_code)
    except requests.RequestException as e:
        logger.warning("[Sequence] pre/post speak failed: %s", e)


def _post_emergency_stop() -> None:
    """Direct /stop {emergency: true} to Pi (bypasses sensor LLM path)."""
    try:
        resp = requests.post(
            f"{_PI_BASE}/stop",
            json={"emergency": True},
            headers=get_secret_headers(),
            timeout=5,
        )
        logger.info(
            "[Sequence] emergency stop forwarded to Pi: HTTP %s", resp.status_code
        )
    except requests.RequestException as e:
        logger.warning("[Sequence] emergency stop failed: %s", e)


def _edge_danger() -> bool:
    """Read the latest _pi_state safety flag without taking a lock."""
    try:
        # Lazy import to avoid circular with pc.server at module load
        from pc import server as srv
        pi = getattr(srv, "_pi_state", None)
        if not pi:
            return False
        safety = pi.get("safety") or {}
        return bool(safety.get("edge_detected"))
    except Exception:  # noqa: BLE001 — best effort
        return False


def _emergency_stop_active() -> bool:
    """True when the most recent Pi upload includes an emergency flag."""
    try:
        from pc import server as srv
        pi = getattr(srv, "_pi_state", None)
        if not pi:
            return False
        safety = pi.get("safety") or {}
        # Pi may include `emergency` directly, or surface it via safety field
        return bool(safety.get("emergency") or safety.get("emergency_stop_requested"))
    except Exception:  # noqa: BLE001
        return False