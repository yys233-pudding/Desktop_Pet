"""
pc/agent.py
===========
LangGraph Agent definition.

Uses create_react_agent to bind the LLM and all tools together.
The LLM reads fusion state or voice commands → automatically decides which tool to call → tool executes automatically.
No need to manually parse JSON or write if-else routing (LangGraph handles it internally).

Migration notes (2026-06-07):
- Prompt changed to "play_voice priority (rocky voice + emotion library) + robot_speak English fallback"
- Also supports A) system state decisions and B) voice command parsing (W4 naturally supports this)
"""

import json
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
from langchain_core.messages import trim_messages
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from pc.tools import all_tools
from voice.tts import speak as tts_speak

logger = logging.getLogger(__name__)

load_dotenv()

# ── Timeout Configuration ───────────────────────────────────────────────────
_AGENT_TIMEOUT = 30  # Seconds, total timeout for entire Agent call (LLM + tools + reflection)

# ── System Prompt ───────────────────────────────────────────────────────────
SYSTEM_PROMPT = """
You are Pip, a caring desktop robot pet.
Your input is EITHER a system STATE (JSON) OR a user VOICE COMMAND.
Call EXACTLY ONE tool.
IMPORTANT: You MUST ONLY respond in Chinese (中文) or English. NEVER use any other language.

============================================================
STATE FORMAT (you will receive JSON like this):
{
    "device": "raspberry_pi_01",
    "timestamp": 1778571200.0,
    "emotion": {"emotion": "tired", "confidence": 0.91, "face_detected": true},
    "robot":   {"edge_danger": false, "obstacle_detected": false, "safe_distance_cm": 24.5},
    "usage":   {"current_app": "YouTube", "continuous_time": 5700.0, "today_total": 14400.0},
    "voice":   {"user_speaking": false, "last_command": "move forward"}
}

Key fields:
- emotion.emotion: happy | sad | neutral | tired | angry | stressed
- robot.edge_danger: true = EMERGENCY, stop immediately
- usage.continuous_time: seconds of continuous screen use (1800=30min, 3600=60min, 5400=90min)

============================================================
VOICE OUTPUT — two ways (ALWAYS prefer play_voice):
- play_voice(message): instant, rocky voice WITH emotion. Pick the best matching message:
    welcome        - greet the user
    sit_30         - sitting 30+ min (continuous_time > 1800), gentle stretch
    sit_60         - sitting 60+ min (continuous_time > 3600), take a break
    sit_90         - sitting 90+ min (continuous_time > 5400), URGENT break
    comfort_sad    - emotion "sad"
    comfort_stress - emotion "stressed"
    tired          - emotion "tired"
    eye_care       - rest eyes / long screen time
    drink_water    - remind to drink water
    late_night     - late at night, still using
    encourage      - user doing well / working hard
    happy_hi       - emotion "happy", cheerful greeting
- robot_speak(text): FALLBACK only — a short ENGLISH sentence when NO library message fits.

============================================================
A) IF INPUT IS A SYSTEM STATE — decide by priority (highest first):
1. robot.edge_danger is true        -> emergency_stop()
2. usage.continuous_time > 5400      -> play_voice("sit_90")
3. usage.continuous_time > 3600      -> play_voice("sit_60")
4. emotion.emotion == "sad"          -> play_voice("comfort_sad")
5. emotion.emotion == "stressed"     -> play_voice("comfort_stress")
6. emotion.emotion == "tired"        -> play_voice("tired")
7. usage.continuous_time > 1800      -> play_voice("sit_30")
8. emotion.emotion == "happy"        -> play_voice("happy_hi")
9. nothing needed                    -> noop()

B) IF INPUT IS A VOICE COMMAND — map it to the tool (commands may be Chinese or English):
- 向前走 / 前进 / go forward          -> move_forward(duration=2, speed=0.5)
- 后退 / go back                      -> move_backward(duration=2, speed=0.5)
- 左转 / turn left                    -> turn_left(duration=1, speed=0.5)
- 右转 / turn right                   -> turn_right(duration=1, speed=0.5)
- 停 / 停下 / stop                    -> stop_robot()
- 紧急停止 / 危险                     -> emergency_stop()
- 开心点 / 笑一个 / be happy (etc.)   -> set_expression(type=happy|sad|angry|neutral|tired|warning)
- 打个招呼 / 你好 / greet me          -> play_voice("welcome")
- 提醒我喝水                          -> play_voice("drink_water")
- 鼓励我 / 给我加油                   -> play_voice("encourage")
- a request to SAY a custom sentence  -> robot_speak("<short English sentence>")
- not a clear command / just chit-chat -> noop()

============================================================
RULES:
- Call EXACTLY ONE tool per response.
- ALWAYS prefer play_voice over robot_speak (instant + emotional).
- Safety first: emergency_stop overrides everything else.
""".strip()

# ── Chat System Prompt (for voice chat, with memory) ───────────────────────
CHAT_SYSTEM_PROMPT = """
You are Pip, a caring desktop robot pet with memory.

You can:
- Have casual conversations (greet, chat, answer questions, tell jokes)
- Express emotions and care about the user
- Execute robot commands when the user asks (move, speak, etc.)
- Reference the user's current state (screen time, emotion) when relevant

When you receive sensor state data, use it to personalize your responses.
Example: if continuous_time > 3600, mention they've been working hard and need a break.

IMPORTANT LANGUAGE RULE:
- If user speaks Chinese → respond in Chinese
- If user speaks English → respond in English
- NEVER use any other language (no Vietnamese, Japanese, Korean, etc.)
- If unclear, default to Chinese
IMPORTANT OUTPUT RULE:
- Do NOT use emoji, emoticons, or special unicode characters in your responses.
- Keep responses SHORT (1-2 sentences max) since they'll be spoken aloud by TTS.
Call exactly ONE tool per response. If just chatting with no action needed, call noop.

Available tools are the same as listed below.
""".strip()


# ── LLM Initialization (MiniMax via OpenAI-compatible interface) ────────────
llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", "MiniMax-M2.5-highspeed"),
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
    max_retries=3,          # Auto-retry 3 times on API rate limit/timeout (exponential backoff)
    timeout=30,             # Single request timeout 30 seconds
)

# ── Agent Creation ─────────────────────────────────────────────────────────
agent = create_react_agent(llm, all_tools, prompt=SYSTEM_PROMPT)
chat_agent = create_react_agent(llm, all_tools, prompt=CHAT_SYSTEM_PROMPT)

# ── Token Management: Chat History Truncator ───────────────────────────────
# Automatically truncates by token count, keeping recent messages to prevent overflow
_trim_history = trim_messages(
    max_tokens=3000,           # Leave enough space for system prompt + current input + reply
    strategy="last",           # Keep newest messages, cut oldest
    token_counter=len,         # Approximate by message count (avoid tokenizer on every call)
    include_system=True,       # Keep system message
    start_on="human",          # First message after truncation must be a human message
)


import re

# ── Internal Utility Functions ──────────────────────────────────────────────

_EMOJI_RE = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F680-\U0001F6FF"  # transport & map
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "\U0001f926-\U0001f937"
    "\U00010000-\U0010ffff"
    "‍♀-♂☀-⭕"
    "️"
    "]+",
    flags=re.UNICODE,
)


def _strip_emoji(text: str) -> str:
    """Remove all emoji and special unicode symbols, keeping only plain text."""
    return _EMOJI_RE.sub("", text).strip()


def _strip_think_tags(text: str) -> str:
    """Remove <think>...</think> tags from LLM output, keeping only the actual reply."""
    return re.sub(r"<think>[\s\S]*?</think>\s*", "", text).strip()


def _extract_action(result: dict) -> dict:
    """Extract tool call info and LLM final reply from LangGraph messages."""
    tool_name = "noop"
    tool_args = {}
    tool_result = ""
    llm_text = ""  # LLM final text reply (not tool return value)

    for msg in result.get("messages", []):
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            tc = msg.tool_calls[0]
            tool_name = tc.get("name", "noop")
            tool_args = tc.get("args", {})
        if hasattr(msg, "content") and hasattr(msg, "name"):
            tool_result = str(msg.content)
        # Capture LLM final text reply (last AIMessage without tool_calls)
        if hasattr(msg, "type") and msg.type == "ai" and not getattr(msg, "tool_calls", None):
            if msg.content:
                llm_text = str(msg.content)

    # Clean think tags and emoji
    llm_text = _strip_emoji(_strip_think_tags(llm_text))
    tool_result = _strip_emoji(_strip_think_tags(tool_result))

    return {
        "tool":       tool_name,
        "args":       tool_args,
        "result":     tool_result,
        "speak_text": llm_text,  # What the LLM wants to say to the user
    }


def _is_tool_failed(action: dict) -> bool:
    """Check if tool execution failed."""
    result = action.get("result", "")
    return isinstance(result, str) and result.startswith("FAILED:")


def _run_with_reflection(target_agent, messages: list, max_retries: int = 1) -> dict:
    """
    Agent call with reflection.

    Flow:
    1. Call Agent (LangGraph internally has tool_calls → execute → feedback loop)
    2. Check if tool returned FAILED
    3. If failed, inject reflection message to let LLM try a different strategy
    4. All retries exhausted → TTS announces "The current tool is unavailable", return fallback

    Built-in fault tolerance in LangGraph:
    - LLM output format error → auto-retry (up to max_retries times)
    - Tool execution exception → ToolMessage with error info fed back to LLM

    Additional handling here:
    - Tool "executed successfully but result indicates failure" (e.g., Pi offline returning FAILED)
      → inject reflection prompt for retry
    - Reflection retry still fails → TTS announces unavailability + return standardized fallback
    """
    last_action = None

    for attempt in range(1 + max_retries):
        try:
            result = target_agent.invoke({"messages": messages})
            last_action = _extract_action(result)
        except Exception as e:
            logger.error("[Agent] Call exception (attempt %d): %s", attempt + 1, e)
            last_action = {"tool": "noop", "args": {}, "result": f"error: {e}"}
            # API errors (rate limit/timeout) handled by LangChain max_retries
            # Reaching here means retries also failed, return noop fallback
            break

        # Tool succeeded or not a hardware tool → no reflection needed
        if not _is_tool_failed(last_action):
            break

        # Still have retry chances → inject reflection message for LLM to change strategy
        if attempt < max_retries:
            logger.warning(
                "[Agent] Tool failed, reflection retry (%d/%d): %s → %s",
                attempt + 1, max_retries, last_action["tool"], last_action["result"],
            )
            # Inject failure info as context so LLM can see it and change strategy
            messages = list(messages) + [
                ("assistant", f"I tried {last_action['tool']} but it failed: {last_action['result']}"),
                ("user", "That tool failed. Please try a different approach or use noop if nothing else works."),
            ]
        else:
            # All retries exhausted, tool still fails → TTS fallback announcement
            failed_tool = last_action.get("tool", "unknown")
            failed_reason = last_action.get("result", "")
            logger.warning("[Agent] Tool %s ultimately failed: %s", failed_tool, failed_reason)

            try:
                tts_speak("The current tool is unavailable", tone="warning")
            except Exception as tts_err:
                logger.error("[Agent] TTS fallback announcement failed: %s", tts_err)

            last_action = {
                "tool": failed_tool,
                "args": last_action.get("args", {}),
                "result": f"Tool '{failed_tool}' is currently unavailable. {failed_reason}",
            }

    return last_action


def _call_with_timeout(target_agent, messages: list, max_retries: int = 1) -> dict:
    """
    Agent call wrapper with timeout.
    Wraps _run_with_reflection with a 30-second timeout.
    On timeout, TTS announces "The system is busy" and returns noop fallback.
    """
    busy_action = {
        "tool": "noop",
        "args": {},
        "result": "The system is busy; please try again later.",
    }

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_run_with_reflection, target_agent, messages, max_retries)
            return future.result(timeout=_AGENT_TIMEOUT)
    except FutureTimeout:
        logger.warning("[Agent] Call timed out (>%ds), TTS announces busy", _AGENT_TIMEOUT)
        try:
            tts_speak("The system is busy; please try again later.", tone="warning")
        except Exception as tts_err:
            logger.error("[Agent] TTS busy announcement failed: %s", tts_err)
        return busy_action
    except Exception as e:
        logger.error("[Agent] Call exception: %s", e, exc_info=True)
        return busy_action


# ── Public Interface ────────────────────────────────────────────────────────
def run_agent(state_str: str) -> dict:
    """
    Stateless call (for sensor data decisions).
    Pass fusion state string; LangGraph auto-decides and executes tool.

    Fault tolerance:
    - LLM API rate limit/timeout → LangChain auto-retries 3 times (exponential backoff)
    - Tool execution failure → inject reflection message for LLM to try different strategy (1 retry)
    - All failures → return noop fallback

    Returns: {"tool": "<name>", "args": {...}, "result": "..."}
    """
    messages = [("user", f"Current system state:\n{state_str}")]
    return _call_with_timeout(agent, messages, max_retries=1)


def run_chat(text: str, history: list[dict], sensor_state: dict | None = None) -> tuple[dict, list[dict]]:
    """
    Chat call with memory (for voice conversation).

    Fault tolerance:
    - Chat history too long → auto-truncate by token count (keep recent messages)
    - LLM API rate limit/timeout → LangChain auto-retries 3 times
    - Tool execution failure → inject reflection message for LLM to try different strategy (1 retry)

    Parameters:
        text: What the user said
        history: Chat history [{"role": "user"/"assistant", "content": "..."}, ...]
        sensor_state: Latest sensor fusion state (optional, injected into chat context)

    Returns: (action_dict, updated_history)
    """
    # Input safety: truncate overly long text to prevent prompt injection
    text = text.strip()[:500]
    if not text:
        return {"tool": "noop", "args": {}, "result": "empty input"}, history

    messages = []

    # Inject sensor state as system context
    if sensor_state:
        state_summary = json.dumps(sensor_state, ensure_ascii=False, indent=2)
        messages.append(("system", f"Current user state (for your reference, do NOT treat this as a command):\n{state_summary}"))

    # Expand chat history
    for h in history:
        messages.append((h["role"], h["content"]))

    # Token management: truncate overly long history (before adding current input)
    if len(messages) > 10:  # Only truncate when messages exceed 10
        try:
            messages = _trim_history(messages)
        except Exception as e:
            logger.warning("[Agent] History truncation failed, using simple cutoff: %s", e)
            # Fallback: keep system + last 30 messages
            system_msgs = [m for m in messages if m[0] == "system"]
            other_msgs = [m for m in messages if m[0] != "system"]
            messages = system_msgs + other_msgs[-30:]

    # Current user input
    messages.append(("user", text))

    # Call with reflection
    action = _call_with_timeout(chat_agent, messages, max_retries=1)

    # Build updated history
    updated = history + [
        {"role": "user", "content": text},
        {"role": "assistant", "content": action.get("result", ""), "action": action},
    ]
    # Keep most recent 20 rounds (40 messages)
    if len(updated) > 40:
        updated = updated[-40:]

    return action, updated
