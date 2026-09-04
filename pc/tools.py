"""
pc/tools.py
===========
All tool definitions the LangGraph agent can call (LangChain ``@tool``).

- play_voice / robot_speak return the text to speak; pc/server.py forwards it
  to the Pi's ``/speak`` endpoint (edge-tts + sox on the Pi, espeak-ng fallback).
- Hardware tools (move_* / turn_* / stop / expression / warn / comfort) POST to
  the Pi's HTTP endpoints with the shared-secret header.
- Movement tools are gated by the console's move switch; stop_robot and
  emergency_stop are never gated.
- LangGraph handles routing / argument validation; each function body only
  says "what the tool does".
"""

import os
import sys
from typing import Any, Literal
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import requests
from dotenv import load_dotenv
from langchain_core.tools import tool

from comm.auth import get_secret_headers
from comm.expressions import EXPRESSION_NAMES, ExpressionName
from pc import console_state

load_dotenv()

_PI_BASE = os.getenv("PI_BASE_URL", "").strip().rstrip("/")
_TURN_90_SECONDS = max(
    0.1, min(float(os.getenv("MOTION_TURN_90_SECONDS", "1.0")), 7.5)
)
_TURN_SPEED = 0.8


def _clamp_move(duration: float, speed: float) -> tuple[float, float]:
    """Clamp duration and speed to safe ranges to prevent abnormal values from LLM."""
    duration = max(0.1, min(float(duration), 30.0))  # 0.1s ~ 30s
    speed = max(0.0, min(float(speed), 1.0))         # 0.0 ~ 1.0
    return duration, speed


def _response_body(response: Any) -> dict[str, Any]:
    """Decode a Pi response without assuming that every error is JSON."""
    try:
        body = response.json()
    except (AttributeError, TypeError, ValueError):
        body = None
    if isinstance(body, dict):
        return body
    return {"message": str(getattr(response, "text", ""))[:500]}


def _post(endpoint: str, payload: dict) -> tuple[bool, dict[str, Any]]:
    """
    Send hardware command to Pi's pi_server (with auth header).
    Returns: (success: bool, message: str)
    """
    if not _PI_BASE:
        return False, {
            "code": "pi_base_url_missing",
            "message": "PI_BASE_URL is not configured in the repository-root .env",
        }

    timeout = 30 if endpoint == "/speak" else 5
    try:
        resp = requests.post(
            f"{_PI_BASE}{endpoint}", json=payload,
            headers=get_secret_headers(), timeout=timeout,
        )
        body = _response_body(resp)
        body.setdefault("http_status", resp.status_code)
        return resp.status_code == 200, body
    except requests.ConnectionError:
        return False, {
            "code": "pi_offline",
            "message": f"Pi offline (cannot connect to {_PI_BASE}{endpoint})",
        }
    except requests.Timeout:
        return False, {"code": "pi_timeout", "message": f"Pi timeout (>{timeout}s)"}
    except requests.RequestException as e:
        return False, {"code": "pi_request_failed", "message": str(e)}


def _result_error(result: Any) -> str:
    """Turn the Pi's structured error envelope into a concise tool error."""
    if not isinstance(result, dict):
        return str(result)
    detail = result.get("detail")
    if isinstance(detail, dict):
        code = detail.get("code")
        message = detail.get("message")
        if code and message:
            return f"{code}: {message}"
        if message or code:
            return str(message or code)
    return str(
        result.get("message")
        or result.get("msg")
        or result.get("code")
        or result
    )


def _move_success(direction: str, requested_duration: float,
                  requested_speed: float, result: Any) -> str:
    """Report what the firmware accepted, including any safety-budget clamp."""
    if not isinstance(result, dict) or "duration" not in result:
        verb = {
            "forward": "moving forward",
            "backward": "moving backward",
            "left": "turning left",
            "right": "turning right",
        }[direction]
        return f"{verb} for {requested_duration}s"

    duration = result.get("duration", requested_duration)
    speed = result.get("speed", requested_speed)
    remaining = result.get("remaining_after_move_seconds")
    summary = (
        f"movement accepted: direction={direction}, duration={duration}s, "
        f"speed={speed}"
    )
    if remaining is not None:
        summary += f", remaining_budget={remaining}s"
    return summary


# ── Voice Tools (PC only returns text, Pi plays TTS locally) ────────────────

_VOICE_KEYS = {
    "welcome", "sit_30", "sit_60", "sit_90",
    "comfort_sad", "comfort_stress", "tired", "eye_care",
    "drink_water", "late_night", "encourage", "happy_hi",
}

_VOICE_TEXT = {
    "welcome":        "Welcome back!",
    "sit_30":         "You've been sitting for 30 minutes. Time to stretch!",
    "sit_60":         "You've been sitting for an hour. Please take a short break.",
    "sit_90":         "You've been sitting for 90 minutes! You really need to rest now!",
    "comfort_sad":    "Hey, don't be sad. I'm here with you.",
    "comfort_stress": "Take a deep breath. You're doing great.",
    "tired":          "You look tired. Maybe get some rest?",
    "eye_care":       "Your eyes need a break. Look at something far away.",
    "drink_water":    "Remember to drink some water!",
    "late_night":     "It's very late. You should go to sleep soon.",
    "encourage":      "Keep up the good work! You're awesome!",
    "happy_hi":       "Hi there! Nice to see you happy!",
}


@tool
def play_voice(message: str) -> str:
    """Signal the robot's emotion via a pre-made voice category. Does NOT speak directly.

    WHEN TO USE:
    - User needs a reminder, comfort, or greeting — ALWAYS prefer this over robot_speak.
    - Triggered by sensor state: sitting too long, detected emotion, time of day, etc.
    - User asks to be greeted, encouraged, or reminded.

    PARAMETERS:
    - message: one of the following keys (pick the best match):
        welcome | sit_30 | sit_60 | sit_90 | comfort_sad | comfort_stress |
        tired | eye_care | drink_water | late_night | encourage | happy_hi
    """
    if message not in _VOICE_KEYS:
        return f"unknown message: {message}"
    # Return reminder text (sensor path needs this for playback)
    # Under voice path, /voice endpoint decides which text to use based on tool type to avoid duplication
    # sit_30/60/90 wording follows the console thresholds, not the fixed 30/60/90
    return console_state.sit_voice_text(message) or _VOICE_TEXT.get(message, message)


@tool
def robot_speak(text: str, tone: str = "normal") -> str:
    """Return a custom sentence for Pi to speak locally via TTS.
    Use ONLY when no pre-made play_voice message fits.

    WHEN TO USE:
    - User asks to say something specific that is NOT in the play_voice library.
    - User requests a custom sentence, joke, or free-form response.
    - Fallback when play_voice key doesn't match the situation.

    PARAMETERS:
    - text: the sentence to speak. Keep it SHORT (1-2 sentences).
    - tone: voice tone. One of: "normal" | "friendly" | "warning"
    """
    return text


@tool
def noop() -> str:
    """Do nothing. End the turn without any action.

    WHEN TO USE:
    - Sensor state is normal: no danger, no long sitting, no strong emotion.
    - User said something unclear, chit-chat, or no action is needed.
    - All situations are calm and the robot doesn't need to react.

    PARAMETERS: none.
    """


# ── Hardware Tools (connected to Pi's HTTP interface; other groups can modify pi_server function body) ──

@tool
def set_expression(type: ExpressionName) -> str:
    """Automatically switch the expression on the Raspberry Pi's screen
    based on the user's PC usage state (screen time, detected emotion, etc.).

    Sends an HTTP POST to the Pi server, which renders one large centered emoji
    and writes it to the attached screen's framebuffer.

    WHEN TO USE:
    - continuous_time > 1800 (30 min sitting) → concerned / warning expression.
    - continuous_time > 3600 (60 min) → tired / urging expression.
    - emotion detected as "sad" / "stressed" → comforting expression.
    - emotion detected as "happy" → cheerful expression.

    PARAMETERS:
    - type: expression name. One of: "happy" | "sad" | "angry" | "neutral" | "tired" | "warning"
    """
    if type not in EXPRESSION_NAMES:
        allowed = ", ".join(sorted(EXPRESSION_NAMES))
        return f"FAILED: invalid expression '{type}', must be one of: {allowed}"
    ok, result = _post("/set_expression", {"type": type})
    return f"expression set to {type}" if ok else f"FAILED: {_result_error(result)}"


@tool
def move_forward(duration: float = 3.0, speed: float = 1.0) -> str:
    """Move the robot forward on the desk.

    WHEN TO USE:
    - User says "向前走", "前进", "go forward", "move ahead".
    - Voice command explicitly requests forward movement.

    PARAMETERS:
    - duration: how long to move, in seconds. Default 3.0.
    - speed: movement speed, 0.0 (slowest) to 1.0 (fastest). Default 1.0.
    """
    if not console_state.is_move_enabled():
        return "FAILED: movement disabled by privacy switch"
    duration, speed = _clamp_move(duration, speed)
    ok, result = _post("/move", {"direction": "forward", "duration": duration, "speed": speed})
    return _move_success("forward", duration, speed, result) if ok else f"FAILED: {_result_error(result)}"


@tool
def move_backward(duration: float = 3.0, speed: float = 1.0) -> str:
    """Move the robot backward on the desk.

    WHEN TO USE:
    - User says "后退", "go back", "move backward(s)", "back up".
    - Voice command explicitly requests backward movement.

    PARAMETERS:
    - duration: how long to move, in seconds. Default 3.0.
    - speed: movement speed, 0.0 (slowest) to 1.0 (fastest). Default 1.0.
    """
    if not console_state.is_move_enabled():
        return "FAILED: movement disabled by privacy switch"
    duration, speed = _clamp_move(duration, speed)
    ok, result = _post("/move", {"direction": "backward", "duration": duration, "speed": speed})
    return _move_success("backward", duration, speed, result) if ok else f"FAILED: {_result_error(result)}"


def _turn(direction: Literal["left", "right"], quarter_turns: int) -> str:
    duration = round(_TURN_90_SECONDS * quarter_turns, 3)
    ok, result = _post(
        "/move",
        {
            "direction": direction,
            "duration": duration,
            "speed": _TURN_SPEED,
            "quarter_turns": quarter_turns,
        },
    )
    return (
        _move_success(direction, duration, _TURN_SPEED, result)
        if ok
        else f"FAILED: {_result_error(result)}"
    )


@tool
def turn_left(duration: float = 4.0, speed: float = 1.0) -> str:
    """Turn the robot left (rotate counterclockwise).

    WHEN TO USE:
    - User says "左转", "turn left", "go left".
    - Voice command explicitly requests left turn.

    PARAMETERS:
    - duration: how long to turn, in seconds. Default 4.0.
    - speed: turn speed, 0.0 (slowest) to 1.0 (fastest). Default 1.0.
    """
    if not console_state.is_move_enabled():
        return "FAILED: movement disabled by privacy switch"
    return _turn("left", 1)


@tool
def turn_right(duration: float = 4.0, speed: float = 1.0) -> str:
    """Turn the robot right (rotate clockwise).

    WHEN TO USE:
    - User says "右转", "turn right", "go right".
    - Voice command explicitly requests right turn.

    PARAMETERS:
    - duration: how long to turn, in seconds. Default 4.0.
    - speed: turn speed, 0.0 (slowest) to 1.0 (fastest). Default 1.0.
    """
    if not console_state.is_move_enabled():
        return "FAILED: movement disabled by privacy switch"
    return _turn("right", 1)


@tool
def turn_around(
    direction: Literal["left", "right"] = "left",
    duration: float = 6.0,
    speed: float = 0.8,
) -> str:
    """Turn 180 degrees in place using two calibrated quarter turns.

    WHEN TO USE:
    - User says "转身", "掉头", or "turn around".
    - If the user does not specify clockwise/right, default to turning left.

    PARAMETERS:
    - direction: turn direction, either "left" or "right". Default "left".
    - duration: how long to rotate, in seconds. Default 6.0. Without wheel
      encoders this is time-based and must be calibrated on the real robot.
    - speed: turn speed, 0.0 (slowest) to 1.0 (fastest). Default 0.8.
    """
    if not console_state.is_move_enabled():
        return "FAILED: movement disabled by privacy switch"
    return _turn(direction, 2)


@tool
def spin(direction: Literal["left", "right"] = "left") -> str:
    """Rotate one complete 360-degree circle in place.

    Use for "转一圈", "原地转圈", "spin around", or "full circle". Duration is
    four times MOTION_TURN_90_SECONDS and speed is fixed at 0.8.

    PARAMETERS:
    - direction: turn direction, either "left" or "right". Default "left".
    """
    if not console_state.is_move_enabled():
        return "FAILED: movement disabled by privacy switch"
    return _turn(direction, 4)


@tool
def stop_robot() -> str:
    """Stop all robot movement immediately (non-emergency stop).

    WHEN TO USE:
    - User says "停", "停下", "stop", "halt".
    - Robot is moving and user wants it to stop.
    - NOT for emergencies — use emergency_stop for danger situations.

    PARAMETERS: none.
    """
    ok, result = _post("/stop", {})
    return "stopped" if ok else f"FAILED: {_result_error(result)}"


@tool
def emergency_stop() -> str:
    """Emergency stop — immediately halt all robot motors due to danger.

    WHEN TO USE:
    - sensor_state.robot.edge_danger is true (robot near desk edge).
    - User says "紧急停止", "危险", "emergency", "danger".
    - Any safety-critical situation requiring instant stop.

    PARAMETERS: none.
    """
    ok, result = _post("/stop", {"emergency": True})
    return "emergency stop executed" if ok else f"FAILED: {_result_error(result)}"


@tool
def warn_user(level: str) -> str:
    """Issue a warning to the user about excessive screen usage.

    WHEN TO USE:
    - Sensor data shows long screen time but play_voice is unavailable.
    - Need a structured warning with severity level.

    PARAMETERS:
    - level: warning severity. One of:
        "low"    → gentle nudge (30 min usage)
        "medium" → firm reminder (60 min usage)
        "high"   → urgent alert (90+ min usage)
    """
    allowed = {"low", "medium", "high"}
    if level not in allowed:
        return f"FAILED: invalid level '{level}', must be one of {allowed}"
    ok, result = _post("/warn", {"level": level})
    return f"warning issued ({level})" if ok else f"FAILED: {_result_error(result)}"


@tool
def comfort_user(emotion: str) -> str:
    """Provide emotional comfort to the user based on detected mood.

    WHEN TO USE:
    - Sensor detects negative emotion (sad, stressed) but play_voice is unavailable.
    - User expresses sadness or stress in conversation.

    PARAMETERS:
    - emotion: the detected emotion to respond to. One of:
        "sad"     → gentle comfort, warm tone
        "stress"  → calming words, breathing suggestion
    """
    allowed = {"sad", "stressed"}
    if emotion not in allowed:
        return f"FAILED: invalid emotion '{emotion}', must be one of {allowed}"
    ok, result = _post("/comfort", {"emotion": emotion})
    return f"comforting user ({emotion})" if ok else f"FAILED: {_result_error(result)}"


# ── Sequence Executor Tool (chat-only) ──────────────────────────────────────

@tool
def execute_sequence(
    actions: list[dict],
    name: str = "",
    pre_speak: str = "",
    post_speak: str = "",
) -> str:
    """Run a multi-step behavior plan in one uninterruptible burst.

    Use this tool when the user asks for a behavior that naturally decomposes
    into several physical or expressive actions in a row — for example:
    "dance", "do a workout", "patrol the desk", "celebrate", "wake up routine",
    "stretch", or any choreographed sequence. The actions run serially in the
    background and cannot be interrupted by sensor uploads or new voice input.
    Emergency stop (edge danger) still aborts the sequence immediately.

    PARAMETERS:
    - actions: ordered list of step dicts. Each step has the form
        {"tool": "<tool_name>", "args": {...}, "on_error": "abort"|"continue"}
      Valid tool names are: set_expression, move_forward, move_backward,
      turn_left, turn_right, turn_around, spin, stop_robot, play_voice,
      robot_speak.
      `emergency_stop`, `noop`, `warn_user`, `comfort_user` are NOT allowed
      inside a sequence.
      Default `on_error` is "abort": the first failure terminates the whole
      sequence. Set "continue" on a specific step when the user explicitly
      wants the sequence to keep going no matter what.
    - name: short human-readable label (e.g. "dance"). Used by the console.
    - pre_speak: optional short sentence spoken BEFORE the sequence runs
      (e.g. "Watch me dance!"). Keep to one sentence.
    - post_speak: optional short sentence spoken AFTER the sequence completes
      cleanly (e.g. "That was fun!"). Not spoken on failure.

    IMPORTANT: this must be the ONLY tool you call in your initial response.
    Do not also call move_forward, set_expression, etc. in the same turn —
    the sequence tool represents all of those steps.
    """
    # Late import keeps tools.py importable without pc.sequence wired up.
    from pc.sequence import (
        SEQUENCE_ALLOWED_TOOLS,
        get_max_steps,
        start_sequence as _start_sequence,
    )

    if not isinstance(actions, list) or not actions:
        return "FAILED: actions must be a non-empty list"
    max_steps = get_max_steps()
    if len(actions) > max_steps:
        return f"FAILED: actions length {len(actions)} exceeds max {max_steps}"
    for i, step in enumerate(actions):
        if not isinstance(step, dict):
            return f"FAILED: actions[{i}] must be a dict"
        tool_name = step.get("tool")
        if tool_name not in SEQUENCE_ALLOWED_TOOLS:
            return (
                f"FAILED: actions[{i}] tool '{tool_name}' not allowed in sequence; "
                f"allowed: {sorted(SEQUENCE_ALLOWED_TOOLS)}"
            )
        args = step.get("args")
        if args is not None and not isinstance(args, dict):
            return f"FAILED: actions[{i}] args must be a dict"
        on_error = step.get("on_error", "abort")
        if on_error not in ("abort", "continue"):
            return f"FAILED: actions[{i}] on_error must be 'abort' or 'continue'"

    result = _start_sequence({
        "name": name,
        "pre_speak": pre_speak,
        "post_speak": post_speak,
        "actions": actions,
    })

    if not result.get("accepted"):
        return f"FAILED: {result.get('error', 'unknown')}"

    return f"sequence accepted: id={result.get('id')}, steps={result.get('steps', len(actions))}"


# ── Tool List (registered with Agent) ───────────────────────────────────────
all_tools = [
    play_voice, robot_speak, noop,
    set_expression,
    move_forward, move_backward, turn_left, turn_right, turn_around, spin,
    stop_robot, emergency_stop,
    warn_user, comfort_user,
    execute_sequence,
]

# Used by pc.sequence to dispatch already validated steps without another LLM
# round trip. execute_sequence itself is deliberately excluded from nesting.
_tools_by_name: dict[str, Any] = {
    item.name: item for item in all_tools if item.name != "execute_sequence"
}
