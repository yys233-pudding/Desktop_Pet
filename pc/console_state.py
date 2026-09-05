"""
pc/console_state.py
===================
Console state & policy layer — the backend core of the /app web console.

Owns everything the console needs that is NOT live sensor state:
- Settings with JSON persistence (privacy gates B1 / reminder thresholds C1 /
  DND C2 / persona C3 / TTS prefs B8)
- Decision ring buffer (last 50) + full JSONL append (A2, D4, E2 path data)
- Reminder cooldown + reminder-effect tracking (C1 cooldown, D2 response rate)
- Emotion history JSONL (A5)
- Usage history JSONL + per-app aggregation (D1)
- LLM call metrics (F1)
- In-memory log ring buffer (A7)

Import direction: this module imports NOTHING from pc.* — both pc/server.py
and pc/console.py depend on it, never the reverse.

Thread-safety: FastAPI handlers run on the event loop while agent/tool code
runs in worker threads, so every mutating API here takes a re-entrant lock.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import re
import threading
import time
from collections import deque
from datetime import datetime

logger = logging.getLogger(__name__)

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(_BASE_DIR, "data")
SETTINGS_FILE = os.path.join(DATA_DIR, "settings.json")
DECISIONS_FILE = os.path.join(DATA_DIR, "decisions.jsonl")
EMOTION_FILE = os.path.join(DATA_DIR, "emotion_history.jsonl")
USAGE_FILE = os.path.join(DATA_DIR, "usage_history.jsonl")

os.makedirs(DATA_DIR, exist_ok=True)

_lock = threading.RLock()


# =====================================
# Personas (C3) — swapping prompt variables, not code
# =====================================

PERSONAS: dict[str, dict] = {
    "gentle": {
        "label": "Gentle Companion",
        "style": (
            "PERSONALITY: You are a gentle, warm companion. Speak softly, with "
            "care and encouragement. Reminders sound like a friend who worries "
            "about the user, never like an alarm."
        ),
    },
    "coach": {
        "label": "Strict Coach",
        "style": (
            "PERSONALITY: You are a strict, no-nonsense coach. Be direct and "
            "firm. Reminders are commands for the user's own good: short, "
            "decisive, slightly bossy, but never insulting."
        ),
    },
    "buddy": {
        "label": "Sassy Buddy",
        "style": (
            "PERSONALITY: You are a witty, teasing best friend. Use playful "
            "banter and light sarcasm. Reminders come wrapped in a joke or a "
            "friendly jab, but the care underneath is real."
        ),
    },
}


# =====================================
# Settings (B1 / C1 / C2 / C3 / B8)
# =====================================

DEFAULT_SETTINGS: dict = {
    "move_enabled": True,
    "camera_enabled": True,
    "voice_enabled": True,
    "sit_thresholds_min": {"gentle": 30, "firm": 60, "urgent": 90},
    "reminder_cooldown_min": 10,
    "dnd": {"scheduled": False, "start": "23:00", "end": "07:00", "until_ts": 0},
    "persona": {"preset": "gentle", "pet_name": "Pip"},
    "tts": {"voice": "", "rate": ""},
    # Half-dimensions of the simulated desk, measured as motor run-time.
    # Length is forward/backward; width is left/right.
    "motion_safety": {"length_seconds": 100.0, "width_seconds": 100.0},
    # Dual-camera failover (arbiter in pc/camera_failover.py). PC camera is
    # the preferred source; the Pi camera is the temporary search fallback.
    "camera_failover": {
        "enabled": True,
        "pc_no_face_seconds": 5,     # PC 连续无人满 N 秒 → 切到 Pi 找人
        "pi_max_dwell_seconds": 30,  # Pi 驻留上限，到点无条件回 PC 重探
        "pi_give_up_seconds": 5,     # Pi 无人且已搜 N 秒 → 提前回 PC
    },
    # Proactive engagement: how long both cameras may see nobody before the
    # LLM is nudged to speak up. t_absent only resets on a real detection.
    "engagement": {"level": "medium"},   # off | low | medium | high
}

# engagement level → user-absence threshold in seconds (None = never nudge)
ENGAGEMENT_ABSENT_SECONDS: dict[str, float | None] = {
    "off": None,
    "low": 1800.0,     # 30 min
    "medium": 900.0,   # 15 min
    "high": 300.0,     # 5 min
}

_TIME_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
_RATE_RE = re.compile(r"^[+-]\d{1,3}%$")

_settings: dict = {}
_settings_listeners: list = []


def _deep_copy(obj):
    return json.loads(json.dumps(obj))


def _load_settings() -> dict:
    merged = _deep_copy(DEFAULT_SETTINGS)
    try:
        if os.path.exists(SETTINGS_FILE):
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                for key, value in saved.items():
                    if key not in merged:
                        continue
                    if isinstance(merged[key], dict) and isinstance(value, dict):
                        merged[key].update(
                            {k: v for k, v in value.items() if k in merged[key]}
                        )
                    else:
                        merged[key] = value
                # Migrate the earlier single-value square boundary without
                # requiring users to delete data/settings.json.
                old_motion = saved.get("motion_safety")
                if isinstance(old_motion, dict) and "boundary_seconds" in old_motion:
                    old_boundary = old_motion["boundary_seconds"]
                    if "length_seconds" not in old_motion:
                        merged["motion_safety"]["length_seconds"] = old_boundary
                    if "width_seconds" not in old_motion:
                        merged["motion_safety"]["width_seconds"] = old_boundary
    except Exception as e:
        logger.warning("[Console] Failed to load settings, using defaults: %s", e)
    return merged


def _save_settings() -> None:
    try:
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(_settings, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.warning("[Console] Failed to save settings: %s", e)


_settings = _load_settings()


def get_settings() -> dict:
    """Return a deep copy of current settings (safe to mutate)."""
    with _lock:
        return _deep_copy(_settings)


def on_settings_change(callback) -> None:
    """Register callback() fired after every successful settings update.
    pc/server.py uses this to reset the decision dedup signature so new
    thresholds / gates get a fresh decision immediately."""
    _settings_listeners.append(callback)


class SettingsError(ValueError):
    """Raised by update_settings on an invalid patch (maps to HTTP 400)."""


def _snap_threshold(value) -> int:
    v = int(float(value))
    v = max(5, min(v, 240))
    return int(round(v / 5.0) * 5) or 5


def _validate_patch(patch: dict, current: dict) -> dict:
    """Merge patch into a copy of current settings, validating every field.
    Unknown keys are ignored (forward compatibility with older pages)."""
    out = _deep_copy(current)

    for key in ("move_enabled", "camera_enabled", "voice_enabled"):
        if key in patch:
            out[key] = bool(patch[key])

    if "sit_thresholds_min" in patch:
        block = patch["sit_thresholds_min"]
        if not isinstance(block, dict):
            raise SettingsError("sit_thresholds_min must be an object")
        vals = dict(out["sit_thresholds_min"])
        for name in ("gentle", "firm", "urgent"):
            if name in block:
                try:
                    vals[name] = _snap_threshold(block[name])
                except (TypeError, ValueError):
                    raise SettingsError(f"sit_thresholds_min.{name} must be a number")
        ordered = sorted([vals["gentle"], vals["firm"], vals["urgent"]])
        out["sit_thresholds_min"] = {
            "gentle": ordered[0], "firm": ordered[1], "urgent": ordered[2],
        }

    if "reminder_cooldown_min" in patch:
        try:
            out["reminder_cooldown_min"] = max(0, min(int(float(patch["reminder_cooldown_min"])), 120))
        except (TypeError, ValueError):
            raise SettingsError("reminder_cooldown_min must be a number")

    if "dnd" in patch:
        block = patch["dnd"]
        if not isinstance(block, dict):
            raise SettingsError("dnd must be an object")
        dnd = dict(out["dnd"])
        if "scheduled" in block:
            dnd["scheduled"] = bool(block["scheduled"])
        for name in ("start", "end"):
            if name in block:
                value = str(block[name])
                if not _TIME_RE.match(value):
                    raise SettingsError(f"dnd.{name} must be HH:MM")
                dnd[name] = value
        if "until_ts" in block:
            try:
                dnd["until_ts"] = max(0.0, float(block["until_ts"]))
            except (TypeError, ValueError):
                raise SettingsError("dnd.until_ts must be a number")
        out["dnd"] = dnd

    if "persona" in patch:
        block = patch["persona"]
        if not isinstance(block, dict):
            raise SettingsError("persona must be an object")
        persona = dict(out["persona"])
        if "preset" in block:
            if block["preset"] not in PERSONAS:
                raise SettingsError(f"persona.preset must be one of {sorted(PERSONAS)}")
            persona["preset"] = block["preset"]
        if "pet_name" in block:
            name = str(block["pet_name"]).strip()[:20]
            if not name:
                raise SettingsError("persona.pet_name must not be empty")
            persona["pet_name"] = name
        out["persona"] = persona

    if "tts" in patch:
        block = patch["tts"]
        if not isinstance(block, dict):
            raise SettingsError("tts must be an object")
        tts = dict(out["tts"])
        if "voice" in block:
            tts["voice"] = str(block["voice"]).strip()[:60]
        if "rate" in block:
            rate = str(block["rate"]).strip()
            if rate and not _RATE_RE.match(rate):
                raise SettingsError("tts.rate must look like +10% / -20% (or empty)")
            tts["rate"] = rate
        out["tts"] = tts

    if "motion_safety" in patch:
        block = patch["motion_safety"]
        if not isinstance(block, dict):
            raise SettingsError("motion_safety must be an object")
        motion_safety = dict(out["motion_safety"])
        # boundary_seconds is the legacy square-setting alias.
        if "boundary_seconds" in block:
            block = dict(block)
            block.setdefault("length_seconds", block["boundary_seconds"])
            block.setdefault("width_seconds", block["boundary_seconds"])
        for name in ("length_seconds", "width_seconds"):
            if name not in block:
                continue
            try:
                seconds = float(block[name])
            except (TypeError, ValueError):
                raise SettingsError(f"motion_safety.{name} must be a number")
            if not 1.0 <= seconds <= 3600.0:
                raise SettingsError(
                    f"motion_safety.{name} must be between 1 and 3600"
                )
            motion_safety[name] = round(seconds, 3)
        out["motion_safety"] = motion_safety

    if "camera_failover" in patch:
        block = patch["camera_failover"]
        if not isinstance(block, dict):
            raise SettingsError("camera_failover must be an object")
        failover = dict(out["camera_failover"])
        if "enabled" in block:
            failover["enabled"] = bool(block["enabled"])
        bounds = {
            "pc_no_face_seconds": (1, 60),
            "pi_max_dwell_seconds": (5, 600),
            "pi_give_up_seconds": (1, 120),
        }
        for name, (low, high) in bounds.items():
            if name in block:
                try:
                    value = int(float(block[name]))
                except (TypeError, ValueError):
                    raise SettingsError(f"camera_failover.{name} must be a number")
                failover[name] = max(low, min(value, high))
        out["camera_failover"] = failover

    if "engagement" in patch:
        block = patch["engagement"]
        if not isinstance(block, dict):
            raise SettingsError("engagement must be an object")
        engagement = dict(out["engagement"])
        if "level" in block:
            level = str(block["level"]).strip().lower()
            if level not in ENGAGEMENT_ABSENT_SECONDS:
                raise SettingsError(
                    f"engagement.level must be one of {sorted(ENGAGEMENT_ABSENT_SECONDS)}"
                )
            engagement["level"] = level
        out["engagement"] = engagement

    return out


def update_settings(patch: dict) -> dict:
    """Validate + deep-merge a partial settings patch, persist, notify listeners.
    Raises SettingsError on invalid values. Returns the new settings copy."""
    if not isinstance(patch, dict):
        raise SettingsError("settings patch must be a JSON object")
    with _lock:
        new_settings = _validate_patch(patch, _settings)
        _settings.clear()
        _settings.update(new_settings)
        _save_settings()
        snapshot = _deep_copy(_settings)
    for callback in list(_settings_listeners):
        try:
            callback()
        except Exception as e:
            logger.warning("[Console] settings listener failed: %s", e)
    return snapshot


def dnd_snooze(minutes: float) -> dict:
    """'Do Not Disturb for N minutes' quick action. minutes<=0 cancels the snooze."""
    until = time.time() + minutes * 60 if minutes > 0 else 0
    return update_settings({"dnd": {"until_ts": until}})


# ── Gate helpers (B1 / C2) ─────────────────────────────────────────────────

def is_move_enabled() -> bool:
    with _lock:
        return bool(_settings["move_enabled"])


def is_camera_enabled() -> bool:
    with _lock:
        return bool(_settings["camera_enabled"])


def is_voice_enabled() -> bool:
    with _lock:
        return bool(_settings["voice_enabled"])


def engagement_threshold_s() -> float | None:
    """User-absence threshold (seconds) for proactive LLM engagement.

    None means the 'off' level — t_absent is tracked but never triggers.
    """
    with _lock:
        level = _settings.get("engagement", {}).get("level", "medium")
    return ENGAGEMENT_ABSENT_SECONDS.get(level)


def camera_failover_config() -> dict:
    """Live dual-camera failover config block for the arbiter."""
    with _lock:
        return _deep_copy(_settings.get("camera_failover", {}))


def is_dnd_active(now: float | None = None) -> bool:
    """DND is active when a snooze is running, or the scheduled window
    (which may cross midnight) contains the current local time."""
    now = time.time() if now is None else now
    with _lock:
        dnd = _settings["dnd"]
        if dnd.get("until_ts", 0) > now:
            return True
        if not dnd.get("scheduled"):
            return False
        start, end = dnd.get("start", "23:00"), dnd.get("end", "07:00")
    current = datetime.fromtimestamp(now).strftime("%H:%M")
    if start <= end:
        return start <= current < end
    return current >= start or current < end


# =====================================
# Prompt variables (C1 thresholds + C3 persona → agent prompts)
# =====================================

def get_prompt_vars() -> dict:
    """Everything pc/agent.py needs to build the system prompts dynamically."""
    with _lock:
        thresholds = dict(_settings["sit_thresholds_min"])
        persona = dict(_settings["persona"])
    preset = PERSONAS.get(persona.get("preset", "gentle"), PERSONAS["gentle"])
    return {
        "pet_name": persona.get("pet_name", "Pip"),
        "persona_preset": persona.get("preset", "gentle"),
        "persona_label": preset["label"],
        "persona_style": preset["style"],
        "t_gentle_min": thresholds["gentle"], "t_gentle_s": thresholds["gentle"] * 60,
        "t_firm_min": thresholds["firm"],     "t_firm_s": thresholds["firm"] * 60,
        "t_urgent_min": thresholds["urgent"], "t_urgent_s": thresholds["urgent"] * 60,
    }


_SIT_TEXT_TEMPLATES = {
    "sit_30": "You've been sitting for {m} minutes. Time to stretch!",
    "sit_60": "You've been sitting for {m} minutes. Please take a short break.",
    "sit_90": "You've been sitting for {m} minutes! You really need to rest now!",
}
_SIT_KEY_TO_THRESHOLD = {"sit_30": "gentle", "sit_60": "firm", "sit_90": "urgent"}


def sit_voice_text(key: str) -> str | None:
    """Spoken text for sit_30/sit_60/sit_90 that matches the CURRENT
    thresholds (C1) instead of the hardcoded 30/60/90. None for other keys."""
    template = _SIT_TEXT_TEMPLATES.get(key)
    if template is None:
        return None
    with _lock:
        minutes = _settings["sit_thresholds_min"][_SIT_KEY_TO_THRESHOLD[key]]
    return template.format(m=minutes)


# =====================================
# Decision records (A2 / E2 / D4)
# =====================================

_decisions: deque = deque(maxlen=50)
_decision_seq = 0


def _append_jsonl(path: str, record: dict) -> None:
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as e:
        logger.warning("[Console] Failed to append %s: %s", os.path.basename(path), e)


def _summarize_trigger(fusion: dict | None, note: str) -> str:
    if not fusion:
        return note or "-"
    emotion = fusion.get("emotion", {})
    usage = fusion.get("usage", {})
    robot = fusion.get("robot", {})
    parts = []
    if robot.get("edge_danger"):
        parts.append("EDGE DANGER")
    if robot.get("obstacle_detected"):
        parts.append("obstacle")
    parts.append(
        "emotion=%s(%.2f)%s" % (
            emotion.get("emotion", "?"),
            emotion.get("confidence") or 0,
            "" if emotion.get("face_detected") else " no-face",
        )
    )
    parts.append("app=%s" % usage.get("current_app", "?"))
    parts.append("sit=%dmin" % int((usage.get("continuous_time") or 0) // 60))
    return " ".join(parts)


def record_decision(
    source: str,
    fusion: dict | None,
    action: dict,
    latency_ms: float | None = None,
    note: str = "",
    suppressed: bool = False,
    suppress_reason: str = "",
    steps: list[dict] | None = None,
) -> dict:
    """Append one decision to the ring buffer (last 50) and decisions.jsonl.
    source: "sensor" | "chat" | "simulate" | "manual" | "chat_sequence"."""
    global _decision_seq
    action = action or {}
    with _lock:
        _decision_seq += 1
        record = {
            "id": _decision_seq,
            "ts": time.time(),
            "source": source,
            "trigger": _summarize_trigger(fusion, note),
            "tool": action.get("tool", "noop"),
            "args": action.get("args") or {},
            "result": str(action.get("result", ""))[:500],
            "speak_text": str(action.get("speak_text", ""))[:500],
            "path": list(action.get("path") or []),
            "latency_ms": None if latency_ms is None else round(float(latency_ms), 1),
            "suppressed": bool(suppressed),
            "suppress_reason": suppress_reason,
            "note": note,
        }
        if steps is not None:
            record["steps"] = steps
        _decisions.append(record)
    _append_jsonl(DECISIONS_FILE, record)
    return record


def get_decisions(limit: int = 50) -> list[dict]:
    """Newest first."""
    with _lock:
        items = list(_decisions)
    return list(reversed(items))[: max(1, min(int(limit), 50))]


# =====================================
# Reminder cooldown (C1) + effect tracking (D2)
# =====================================

_last_reminder_ts: dict[str, float] = {}
_pending_effects: list[dict] = []
_effect_events: deque = deque(maxlen=200)

EFFECT_WINDOW_S = 300  # "within 5 minutes after a reminder" per the checklist
_SIT_FAMILY = {"sit_30", "sit_60", "sit_90"}


def _reminder_key(action: dict) -> str | None:
    """Map an action to its cooldown category, or None if not a reminder."""
    tool = action.get("tool")
    args = action.get("args") or {}
    if tool == "play_voice":
        return str(args.get("message", "unknown"))
    if tool == "warn_user":
        return f"warn_{args.get('level', 'low')}"
    if tool == "comfort_user":
        return f"comfort_{args.get('emotion', 'sad')}"
    if tool == "robot_speak":
        return "robot_speak"
    return None


def gate_reminder(action: dict, usage: dict | None) -> tuple[bool, str]:
    """Cooldown gate for SENSOR/SIMULATE reminders (same-category reminder cooldown).

    Returns (allowed, reason). When allowed, marks the cooldown clock and —
    for sit/warn reminders — registers a pending D2 effect observation.
    Chat / manual actions are user-initiated: do NOT call this for them.
    """
    key = _reminder_key(action)
    if key is None:
        return True, ""
    now = time.time()
    with _lock:
        cooldown_s = _settings["reminder_cooldown_min"] * 60
        last = _last_reminder_ts.get(key)
        if cooldown_s > 0 and last is not None and now - last < cooldown_s:
            remaining = int(cooldown_s - (now - last))
            return False, f"cooldown {key} ({remaining}s left)"
        _last_reminder_ts[key] = now
        if usage and (key in _SIT_FAMILY or key.startswith("warn_")):
            _pending_effects.append({
                "ts": now,
                "key": key,
                "baseline_app": usage.get("current_app"),
                "baseline_continuous": float(usage.get("continuous_time") or 0),
            })
    return True, ""


def observe_usage(usage: dict) -> None:
    """D2 evaluator — call on every /pc/upload. A pending reminder counts as
    'responded' if within 5 min the user switched apps or their continuous
    timer reset (i.e. they actually took a break)."""
    if not usage:
        return
    now = time.time()
    app = usage.get("current_app")
    continuous = float(usage.get("continuous_time") or 0)
    with _lock:
        still_pending = []
        for pending in _pending_effects:
            elapsed = now - pending["ts"]
            responded, response_type = False, ""
            if continuous < pending["baseline_continuous"] - 60:
                responded, response_type = True, "break"
            elif app and pending["baseline_app"] and app != pending["baseline_app"]:
                responded, response_type = True, "switched"
            if responded:
                _effect_events.append({
                    "ts": pending["ts"], "key": pending["key"],
                    "responded": True, "response_type": response_type,
                    "elapsed_s": round(elapsed, 1),
                })
            elif elapsed > EFFECT_WINDOW_S:
                _effect_events.append({
                    "ts": pending["ts"], "key": pending["key"],
                    "responded": False, "response_type": "",
                    "elapsed_s": round(elapsed, 1),
                })
            else:
                still_pending.append(pending)
        _pending_effects[:] = still_pending


def get_effect_stats() -> dict:
    """D2 reminder response rate — the perception→decision→action→effect loop metric."""
    now = time.time()
    with _lock:
        # Finalize overdue pendings even if no /pc/upload arrived since.
        still_pending = []
        for pending in _pending_effects:
            if now - pending["ts"] > EFFECT_WINDOW_S:
                _effect_events.append({
                    "ts": pending["ts"], "key": pending["key"],
                    "responded": False, "response_type": "",
                    "elapsed_s": round(now - pending["ts"], 1),
                })
            else:
                still_pending.append(pending)
        _pending_effects[:] = still_pending
        events = list(_effect_events)
    total = len(events)
    responded = sum(1 for e in events if e["responded"])
    return {
        "total": total,
        "responded": responded,
        "rate": round(responded / total, 3) if total else None,
        "window_min": EFFECT_WINDOW_S // 60,
        "pending": len(still_pending),
        "events": list(reversed(events))[:50],
    }


# =====================================
# Emotion history (A5)
# =====================================

_last_emotion_write = 0.0
_last_emotion_sig: tuple | None = None
EMOTION_HEARTBEAT_S = 30  # write at least every 30s even if unchanged


def record_emotion(emotion: dict) -> None:
    """Sampled JSONL append — writes on emotion/face change or every 30s."""
    if not emotion:
        return
    global _last_emotion_write, _last_emotion_sig
    now = time.time()
    sig = (emotion.get("emotion"), bool(emotion.get("face_detected")))
    with _lock:
        if sig == _last_emotion_sig and now - _last_emotion_write < EMOTION_HEARTBEAT_S:
            return
        _last_emotion_sig = sig
        _last_emotion_write = now
    _append_jsonl(EMOTION_FILE, {
        "ts": round(now, 1),
        "emotion": emotion.get("emotion", "neutral"),
        "confidence": round(float(emotion.get("confidence") or 0), 3),
        "face_detected": bool(emotion.get("face_detected")),
    })


def _read_jsonl_tail(path: str, max_bytes: int = 1_500_000) -> list[dict]:
    """Read up to the last max_bytes of a JSONL file, tolerating a torn first line."""
    if not os.path.exists(path):
        return []
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            if size > max_bytes:
                f.seek(size - max_bytes)
                f.readline()  # drop the (possibly torn) first partial line
            raw = f.read().decode("utf-8", errors="replace")
    except Exception as e:
        logger.warning("[Console] Failed to read %s: %s", os.path.basename(path), e)
        return []
    records = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def get_emotion_history(hours: float = 24, max_points: int = 2000) -> list[dict]:
    cutoff = time.time() - hours * 3600
    points = [r for r in _read_jsonl_tail(EMOTION_FILE) if r.get("ts", 0) >= cutoff]
    if len(points) > max_points:
        stride = len(points) // max_points + 1
        points = points[::stride]
    return points


# =====================================
# Usage history (D1)
# =====================================

_last_usage_write = 0.0
_per_app_today: dict[str, float] = {}   # app → minutes (from pc_client, if provided)
_per_app_date = ""
USAGE_SAMPLE_S = 30


def record_usage(usage: dict, per_app: dict | None = None) -> None:
    """Call on every /pc/upload. Samples a timeline point every 30s and caches
    the per-app totals pushed by pc_client (D1)."""
    if not usage:
        return
    global _last_usage_write, _per_app_date
    now = time.time()
    today = datetime.now().strftime("%Y-%m-%d")
    with _lock:
        if _per_app_date != today:
            _per_app_today.clear()
            _per_app_date = today
        if isinstance(per_app, dict):
            _per_app_today.clear()
            for app, minutes in per_app.items():
                try:
                    _per_app_today[str(app)] = round(float(minutes), 1)
                except (TypeError, ValueError):
                    continue
        if now - _last_usage_write < USAGE_SAMPLE_S:
            return
        _last_usage_write = now
    _append_jsonl(USAGE_FILE, {
        "ts": round(now, 1),
        "app": usage.get("current_app", "unknown"),
        "continuous_s": round(float(usage.get("continuous_time") or 0), 1),
        "today_total_s": round(float(usage.get("today_total") or 0), 1),
    })


def get_usage_today() -> dict:
    """Timeline + per-app shares for today. If pc_client didn't push per-app
    totals, estimate them from the 30s timeline samples."""
    midnight = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    timeline = [r for r in _read_jsonl_tail(USAGE_FILE) if r.get("ts", 0) >= midnight]
    with _lock:
        per_app = dict(_per_app_today)
    if not per_app and timeline:
        estimate: dict[str, float] = {}
        for record in timeline:
            app = record.get("app", "unknown")
            estimate[app] = estimate.get(app, 0) + USAGE_SAMPLE_S / 60.0
        per_app = {app: round(minutes, 1) for app, minutes in estimate.items()}
    today_total_min = round(timeline[-1]["today_total_s"] / 60, 1) if timeline else 0.0
    return {"per_app": per_app, "timeline": timeline, "today_total_min": today_total_min}


# =====================================
# LLM metrics (F1)
# =====================================

_metrics = {
    "calls": 0,
    "failures": 0,
    "total_latency_ms": 0.0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "last_error": None,
    "last_ok_ts": None,
    "by_kind": {},   # kind → {calls, failures}
}


def record_llm_call(
    kind: str,
    latency_ms: float,
    ok: bool,
    usage: dict | None = None,
    error: str | None = None,
) -> None:
    """Record one raw LLM invocation. kind ∈ sensor/chat/report/health.
    usage follows LangChain usage_metadata: {input_tokens, output_tokens}."""
    with _lock:
        _metrics["calls"] += 1
        _metrics["total_latency_ms"] += float(latency_ms)
        bucket = _metrics["by_kind"].setdefault(kind, {"calls": 0, "failures": 0})
        bucket["calls"] += 1
        if ok:
            _metrics["last_ok_ts"] = time.time()
        else:
            _metrics["failures"] += 1
            bucket["failures"] += 1
            if error:
                _metrics["last_error"] = str(error)[:300]
        if usage:
            _metrics["prompt_tokens"] += int(usage.get("input_tokens") or 0)
            _metrics["completion_tokens"] += int(usage.get("output_tokens") or 0)


def get_metrics() -> dict:
    with _lock:
        calls = _metrics["calls"]
        return {
            "calls": calls,
            "failures": _metrics["failures"],
            "avg_latency_ms": round(_metrics["total_latency_ms"] / calls, 1) if calls else 0,
            "prompt_tokens": _metrics["prompt_tokens"],
            "completion_tokens": _metrics["completion_tokens"],
            "by_kind": _deep_copy(_metrics["by_kind"]),
            "last_error": _metrics["last_error"],
            "last_ok_ts": _metrics["last_ok_ts"],
        }


# =====================================
# Log ring buffer (A7)
# =====================================

_log_buffer: deque = deque(maxlen=500)
_log_handler_installed = False


class _BufferLogHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            _log_buffer.append(self.format(record))
        except Exception:
            pass


def install_log_buffer(level: int = logging.INFO) -> None:
    """Attach the in-memory ring handler to the root logger (idempotent)."""
    global _log_handler_installed
    with _lock:
        if _log_handler_installed:
            return
        handler = _BufferLogHandler(level=level)
        handler.setFormatter(logging.Formatter(
            "%(asctime)s  %(name)-20s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S",
        ))
        logging.getLogger().addHandler(handler)
        _log_handler_installed = True


def get_logs(limit: int = 200) -> list[str]:
    """Oldest → newest."""
    with _lock:
        lines = list(_log_buffer)
    return lines[-max(1, min(int(limit), 500)):]


# =====================================
# CSV export (D4)
# =====================================

_EXPORT_SOURCES = {
    "decisions": (DECISIONS_FILE, ["id", "ts", "source", "trigger", "tool", "args",
                                   "result", "latency_ms", "suppressed", "suppress_reason"]),
    "emotion": (EMOTION_FILE, ["ts", "emotion", "confidence", "face_detected"]),
    "usage": (USAGE_FILE, ["ts", "app", "continuous_s", "today_total_s"]),
}


def export_csv(kind: str) -> tuple[str, str]:
    """Return (filename, csv_text) for kind ∈ decisions|emotion|usage.
    UTF-8 with BOM so Excel opens Chinese text correctly. Raises KeyError
    on unknown kind."""
    path, columns = _EXPORT_SOURCES[kind]
    records = _read_jsonl_tail(path, max_bytes=8_000_000)
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(columns + ["time_local"])
    for record in records:
        row = []
        for column in columns:
            value = record.get(column, "")
            if isinstance(value, (dict, list)):
                value = json.dumps(value, ensure_ascii=False)
            row.append(value)
        ts = record.get("ts")
        row.append(datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S") if ts else "")
        writer.writerow(row)
    filename = f"pet_{kind}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return filename, "\ufeff" + buffer.getvalue()
