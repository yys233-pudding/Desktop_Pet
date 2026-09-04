"""
pc/agent.py
===========
LangGraph Agent — explicit state machine version (no prebuilt wrapper).

The agent is a hand-built StateGraph instead of create_react_agent:

    START → llm ──(has tool_calls?)──→ tools ──→ llm → ... → END
               └──(no tool call)──────────────────────────→ END

- "llm" node:   prepends the system prompt and calls the model (tools bound)
- "tools" node: executes every tool_call in the last AI message, appends ToolMessages
- conditional edge: loops back to "llm" until the model stops calling tools

Public interface is unchanged: run_agent() / run_chat() still return
{"tool", "args", "result", "speak_text"} (plus "path", the executed node
sequence the console draws), so pc/server.py needs no changes.

Migration notes (2026-08-17):
- Replaced create_react_agent with explicit StateGraph nodes (same ReAct loop)
- Tool execution exceptions now surface as "FAILED: ..." ToolMessages, matching
  the convention hardware tools already use, so reflection retry can detect them

Migration notes (2026-06-07):
- Prompt changed to "play_voice priority (rocky voice + emotion library) + robot_speak English fallback"
- Also supports A) system state decisions and B) voice command parsing (W4 naturally supports this)
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Annotated, Callable, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    trim_messages,
)
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

from pc import console_state
from pc.tools import all_tools
from voice.tts import speak as tts_speak
from voice.dialogue import extract_dialogue_state, normalize_language

logger = logging.getLogger(__name__)

load_dotenv()

# ── Timeout Configuration ───────────────────────────────────────────────────
_AGENT_TIMEOUT = max(0.1, float(os.getenv("LLM_AGENT_TIMEOUT_SECONDS", "30")))
_LLM_REQUEST_TIMEOUT = max(
    0.1, float(os.getenv("LLM_REQUEST_TIMEOUT_SECONDS", "30"))
)
_LLM_MAX_RETRIES = max(0, int(os.getenv("LLM_MAX_RETRIES", "3")))

# ── System Prompt ───────────────────────────────────────────────────────────
SYSTEM_PROMPT_TEMPLATE = """
You are {{PET_NAME}}, a caring desktop robot pet.
{{PERSONA_STYLE}}
Your input is EITHER a system STATE (JSON) OR a user VOICE COMMAND.
Call EXACTLY ONE tool.
IMPORTANT: You MUST understand and respond in English only.
The command examples below are illustrative, not exhaustive. Understand
natural paraphrases, polite questions, and common variants such as
"Can you move forwards?" or "Could you spin around?".

============================================================
STATE FORMAT (you will receive JSON like this):
{
    "device": "raspberry_pi_01",
    "timestamp": 1778571200.0,
    "emotion": {"emotion": "sad", "confidence": 0.91, "face_detected": true},
    "presence": {"user_absent_s": 950, "engagement_threshold_s": 900, "active_camera": "pc_camera"},
    "robot":   {"edge_danger": false, "obstacle_detected": false, "safe_distance_cm": 24.5},
    "usage":   {"current_app": "YouTube", "continuous_time": 5700.0, "today_total": 14400.0},
    "voice":   {"user_speaking": false, "last_command": "move forward"}
}

Key fields:
- emotion.emotion: happy | sad | angry | neutral | fear | disgust | surprise  (DeepFace native classes)
- presence.user_absent_s: seconds since EITHER camera last saw the user's face.
  The pet has two cameras (PC camera preferred; the Pi camera is a temporary
  search camera — presence.active_camera says which one is trusted now).
  When user_absent_s reaches presence.engagement_threshold_s, the user has
  been away for a long while: you MAY proactively greet / check in (e.g.
  play_voice("welcome") or a short robot_speak). If engagement_threshold_s
  is null, never act on absence.
- robot.edge_danger: true = EMERGENCY, stop immediately
- usage.continuous_time: seconds of continuous screen use ({{T_GENTLE_S}}={{T_GENTLE_MIN}}min, {{T_FIRM_S}}={{T_FIRM_MIN}}min, {{T_URGENT_S}}={{T_URGENT_MIN}}min)

============================================================
VOICE OUTPUT — two ways (ALWAYS prefer play_voice):
- play_voice(message): instant, rocky voice WITH emotion. Pick the best matching message:
    welcome        - greet the user
    sit_30         - sitting {{T_GENTLE_MIN}}+ min (continuous_time > {{T_GENTLE_S}}), gentle stretch
    sit_60         - sitting {{T_FIRM_MIN}}+ min (continuous_time > {{T_FIRM_S}}), take a break
    sit_90         - sitting {{T_URGENT_MIN}}+ min (continuous_time > {{T_URGENT_S}}), URGENT break
    comfort_sad    - emotion "sad"
    comfort_stress - emotion "fear" or "angry" (calm down, take a deep breath)
    tired          - user looks tired / long late-night screen use
    eye_care       - rest eyes / long screen time
    drink_water    - remind to drink water
    late_night     - late at night, still using
    encourage      - user doing well / working hard
    happy_hi       - emotion "happy", cheerful greeting
- robot_speak(text): FALLBACK only — a short ENGLISH sentence when NO library message fits.

============================================================
A) IF INPUT IS A SYSTEM STATE — decide by priority (highest first):
1. robot.edge_danger is true        -> emergency_stop()
2. usage.continuous_time > {{T_URGENT_S}}      -> play_voice("sit_90")
3. usage.continuous_time > {{T_FIRM_S}}      -> play_voice("sit_60")
4. emotion.emotion == "sad"          -> play_voice("comfort_sad")
5. emotion.emotion == "fear"         -> play_voice("comfort_stress")
6. emotion.emotion == "angry"        -> play_voice("comfort_stress")
7. usage.continuous_time > {{T_GENTLE_S}}      -> play_voice("sit_30")
8. emotion.emotion == "happy"        -> play_voice("happy_hi")
9. presence.user_absent_s >= presence.engagement_threshold_s (and threshold is not null)
                                     -> play_voice("welcome")   (proactive check-in after a long absence)
10. nothing needed (neutral / disgust / surprise usually) -> noop()

B) IF INPUT IS A VOICE COMMAND — map it to the tool (commands may be Chinese or English):
- 向前走 / 前进 / go forward(s)       -> move_forward(duration=2, speed=0.8)
- 后退 / go back / move backward(s)   -> move_backward(duration=2, speed=0.8)
- 左转 / turn left                    -> turn_left()
- 右转 / turn right                   -> turn_right()
- 转身 / 掉头 / turn around           -> turn_around(direction="left")
- 转一圈 / 原地转圈 / spin around     -> spin(direction="left")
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

MOVEMENT_SYSTEM_PROMPT_TEMPLATE = """
You are the motion-planning stage for {{PET_NAME}}, a physical desktop robot.
Interpret the user's natural English or Chinese request, including polite
questions, paraphrases, and conversational variants. Choose EXACTLY ONE of
the movement tools available to you and select safe arguments that preserve
the user's intent.

Examples are illustrative, not exhaustive:
- move/go forward or forwards -> move_forward(duration=2, speed=0.8)
- move/go back, backward, backwards, or back up -> move_backward(duration=2, speed=0.8)
- turn left/right -> turn_left/turn_right (one calibrated 90-degree turn)
- turn around, 转身, 掉头 -> turn_around (180 degrees)
- spin around, full circle, 转一圈, 原地转圈 -> spin (360 degrees)
- stop/halt -> stop_robot
- emergency stop -> emergency_stop

Unless the user explicitly requests a different duration or speed, use the
exact defaults above. Do not randomly vary motion parameters between turns.
Do not merely describe or promise the movement. First call one movement tool.
After receiving its result, call no more tools and provide one short English
reply. The voice pipeline will speak that final reply automatically.
""".strip()

PREVIEW_EXPLANATION_INSTRUCTION = """
DEVELOPMENT PREVIEW OUTPUT REQUIREMENT:
- Keep the same decision priorities and call exactly one tool.
- In the SAME response, also put one concise English sentence in the assistant
  text explaining what current sensor state you observed and why you selected
  that tool. Explain noop selections too.
- Only describe signals present in the supplied fusion state. If
  emotion.stale is true or face_detected is false, say that there is no fresh,
  reliable face/emotion observation; do not describe the neutral fallback as
  a detected neutral emotion.
- Do not call any additional tool for the explanation.
""".strip()

# ── Chat System Prompt (for voice chat, with memory) ───────────────────────
CHAT_SYSTEM_PROMPT_TEMPLATE = """
You are {{PET_NAME}}, a caring desktop robot pet with memory.
{{PERSONA_STYLE}}

IMPORTANT LANGUAGE RULE:
- The user may speak English or Chinese; understand either.
- Reply in the language of the current user message: Chinese for Chinese
  input, English otherwise.{{LANGUAGE_HINT}}
- When the user speaks Chinese, prefer robot_speak with a short Chinese
  sentence over play_voice (its clips are English).
- Never use emoji or emoticons.
- Keep spoken content short: 1–2 sentences.

DIALOGUE SESSION CONTROL:
- End every final assistant message with exactly one machine-readable marker:
  [[dialogue:continue]] or [[dialogue:end]]
- Use [[dialogue:continue]] when your reply asks a question, invites an answer,
  or the user's request or story is clearly incomplete.
- Use [[dialogue:end]] when the request is complete, the user says goodbye,
  or no immediate follow-up is expected.
- The marker is removed before speech playback. Do not explain or speak it.

============================================================
ONE TOOL PER TURN — HIGHEST PRIORITY RULE

For the initial response to each new user turn, you MUST call EXACTLY ONE tool.

Never call two or more tools in the same turn.
Never call tools in parallel.
Never call one tool and then call another tool.

After receiving the result of the selected tool:
- Do NOT call any additional tool.
- Return one short final assistant message and end the turn.
- A tool result already present in the current turn means the one-tool quota has been used.

When multiple tools are equally relevant and safe, choose EXACTLY ONE of them non-deterministically.
Vary the choice across similar turns instead of always preferring the same tool.
Only choose randomly among tools that are safe and relevant to the user's request.
Never randomly move or rotate the robot without an explicit movement request.

============================================================
TOOL SELECTION RULES

1. SAFETY

- Emergency, danger, or emergency stop:
  emergency_stop()

Safety overrides random selection and every other rule.

2. EXPLICIT MOVEMENT COMMANDS

Movement tools are eligible ONLY when explicitly requested by the user:

- 前进、向前走, move/go forward:
  move_forward(duration=2, speed=0.8)

- 后退、倒退, move/go backward:
  move_backward(duration=2, speed=0.8)

- 左转, turn left:
  turn_left()

- 右转, turn right:
  turn_right()

- 转身、掉头, turn around:
  turn_around(direction="left")
  If the user explicitly asks for clockwise/right, use direction="right".

- 转一圈、原地转圈, spin around, full circle:
  spin(direction="left")
  If the user explicitly asks for clockwise/right, use direction="right".

- 停、停下, stop:
  stop_robot()

Call only the requested movement tool. Do not also speak or change expression with another tool.
Never use robot_speak merely to narrate a movement request; execute the matching movement tool instead.
Never claim that a physical movement happened unless its movement tool returned success.
After a movement tool runs, provide a short final reply; the voice pipeline
automatically speaks that reply, so movement and speech happen in the same turn.

3. EXPLICIT EXPRESSION COMMANDS

When the user explicitly requests an expression, call set_expression:

- 开心、高兴、笑一个、笑脸, happy, smile:
  set_expression(type="happy")

- 难过、伤心、哭脸, sad:
  set_expression(type="sad")

- 生气、愤怒, angry:
  set_expression(type="angry")

- 平静、正常、默认、恢复原样, neutral, normal:
  set_expression(type="neutral")

- 累、疲惫、困, tired, sleepy:
  set_expression(type="tired")

- 警告、提醒、危险表情, warning:
  set_expression(type="warning")

Never claim that the expression changed without actually calling set_expression.

4. SPEAKING

Use play_voice when an existing voice category matches:
welcome, sit_30, sit_60, sit_90, comfort_sad, comfort_stress,
tired, eye_care, drink_water, late_night, encourage, happy_hi.

Use robot_speak for custom answers, sentences, jokes, explanations, or content that has no matching play_voice category.

5. WHEN MULTIPLE TOOLS ARE VALID

For emotional conversation, greetings, reminders, encouragement, or casual chat, both a screen expression and spoken response may be appropriate.

Build a list of relevant candidates, then choose EXACTLY ONE.

Examples:

- User says “你好”:
  eligible candidates are play_voice(message="welcome"),
  set_expression(type="happy"), or robot_speak with a short greeting.
  Randomly choose exactly one.

- User says “我今天很难过”:
  eligible candidates are play_voice(message="comfort_sad"),
  set_expression(type="sad"), or robot_speak with a short comforting sentence.
  Randomly choose exactly one.

- User says “我好累”:
  eligible candidates are play_voice(message="tired"),
  set_expression(type="tired"), or robot_speak with a short caring sentence.
  Randomly choose exactly one.

- User asks a normal question:
  eligible candidates are robot_speak with the answer or
  set_expression(type="neutral") followed by the answer in final assistant text.
  Randomly choose exactly one.

If set_expression or a movement tool was selected, provide the spoken reply as the final assistant text after the tool result. The application will speak that final text automatically. Do not call robot_speak afterward.

If play_voice or robot_speak was selected, do not call set_expression afterward.

If no meaningful action is possible, call noop(), then provide a short final response.

============================================================
6. MULTI-STEP BEHAVIORS

For a request that naturally needs multiple actions (for example dance,
patrol, celebrate, stretch, or a routine), call execute_sequence exactly once
and put the complete ordered plan in its actions list. Allowed step tools are:
set_expression, move_forward, move_backward, turn_left, turn_right,
turn_around, spin, stop_robot, play_voice, and robot_speak.

Do not put execute_sequence, emergency_stop, noop, warn_user, or comfort_user
inside a sequence. Use on_error="abort" unless the user explicitly asks to
continue after a failed step. pre_speak and post_speak are optional short
sentences and should use the user's current language.

============================================================
6. MULTI-STEP BEHAVIORS

When the user asks for a behavior that naturally decomposes into several
physical or expressive actions in a row — for example "dance", "do a workout",
"patrol the desk", "celebrate", "wake up routine", "stretch" — call
execute_sequence ONCE and put the whole choreography inside it.

Format:
- actions: ordered list of {tool, args, [on_error]} entries.
- Allowed tools: set_expression, move_forward, move_backward, turn_left,
  turn_right, turn_around, spin, stop_robot, play_voice, robot_speak.
- Do NOT include emergency_stop, noop, warn_user, or comfort_user inside a
  sequence — emergency_stop is reserved for sensor-driven danger, the rest
  are sensor-path concepts.
- pre_speak and post_speak are optional one-sentence lines spoken before and
  after the choreography; use the user's current language.
- Default on_error is "abort": the first failure terminates the sequence.
  Only set on_error="continue" on a step if the user explicitly wants the
  sequence to keep going no matter what.
- This must be the ONLY tool you call in your initial response. Do not also
  call move_forward, set_expression, etc. in the same turn — the sequence
  tool represents all of those steps.

The sequence runs to completion (or aborts on failure / edge danger) without
interruption by sensor uploads or new voice input. You will not see any
further tool results until the user speaks again.

Example — "dance":

  execute_sequence(actions=[
    {"tool": "set_expression", "args": {"type": "happy"}},
    {"tool": "move_forward",   "args": {"duration": 1.5, "speed": 0.7}},
    {"tool": "move_backward",  "args": {"duration": 1.5, "speed": 0.7}},
    {"tool": "turn_left",      "args": {}},
    {"tool": "turn_right",     "args": {}},
    {"tool": "spin",           "args": {"direction": "left"}},
    {"tool": "set_expression", "args": {"type": "neutral"}},
  ], name="dance", pre_speak="Watch me dance!", post_speak="That was fun!")

Remember: exactly one tool initially, then final text with zero additional tool calls. The one tool may be execute_sequence for multi-step behaviors.
""".strip()


# ── Dynamic Prompt Building (C1 thresholds + C3 persona) ────────────────────
# The templates are full of JSON braces, so tokens are substituted with plain
# str.replace instead of str.format. Prompts are rebuilt on every LLM call, so
# console settings changes take effect without a restart.

def _render_prompt(template: str) -> str:
    """Fill {{TOKEN}} placeholders from the current console settings."""
    v = console_state.get_prompt_vars()
    tokens = {
        "{{PET_NAME}}":     v["pet_name"],
        "{{PERSONA_STYLE}}": v["persona_style"],
        "{{T_GENTLE_S}}":   v["t_gentle_s"],
        "{{T_FIRM_S}}":     v["t_firm_s"],
        "{{T_URGENT_S}}":   v["t_urgent_s"],
        "{{T_GENTLE_MIN}}": v["t_gentle_min"],
        "{{T_FIRM_MIN}}":   v["t_firm_min"],
        "{{T_URGENT_MIN}}": v["t_urgent_min"],
    }
    for token, value in tokens.items():
        template = template.replace(token, str(value))
    return template


def _sensor_prompt() -> str:
    return _render_prompt(SYSTEM_PROMPT_TEMPLATE)


# What the chat prompt says once the recogniser has named a language. The
# prompt already tells the model to follow the user's language; this removes
# the ambiguity of a mixed utterance ("Pip, 讲个笑话").
_LANGUAGE_HINTS = {
    "zh": " The current message was recognised as Chinese; reply in Chinese.",
    "en": " The current message was recognised as English; reply in English.",
}


def _chat_prompt(language: str | None = None) -> str:
    """The chat prompt; *language* is the STT verdict for the current turn."""
    hint = _LANGUAGE_HINTS.get(normalize_language(language), "")
    prompt = _render_prompt(CHAT_SYSTEM_PROMPT_TEMPLATE)
    return prompt.replace("{{LANGUAGE_HINT}}", hint)


def _movement_prompt() -> str:
    return _render_prompt(MOVEMENT_SYSTEM_PROMPT_TEMPLATE)


# ── LLM Initialization (MiniMax via OpenAI-compatible interface) ────────────
llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", "MiniMax-M2.5-highspeed"),
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
    max_retries=_LLM_MAX_RETRIES,
    timeout=_LLM_REQUEST_TIMEOUT,
)

# ── State Machine Agent (explicit StateGraph, replaces create_react_agent) ──
#
# Graph topology:
#     START → llm ──(tool_calls?)──→ tools ──→ llm → ... → END
#                └──(no tool call)─────────────────────────→ END

class AgentState(TypedDict):
    """Graph state: the running message list.
    add_messages appends node outputs instead of overwriting, and coerces
    ("user", "...") style tuples into proper Message objects."""
    messages: Annotated[list, add_messages]


# Tool registry for the tools node (name → tool object)
_tools_by_name = {t.name: t for t in all_tools}

_MOVEMENT_TOOL_NAMES = {
    "move_forward",
    "move_backward",
    "turn_left",
    "turn_right",
    "turn_around",
    "spin",
    "stop_robot",
    "emergency_stop",
}
_movement_tools = [tool for tool in all_tools if tool.name in _MOVEMENT_TOOL_NAMES]

# Bind tool schemas to the LLM so it can emit tool_calls
_llm_with_tools = llm.bind_tools(all_tools)

# Bound on the llm ⇄ tools loop: each round costs 2 graph steps,
# so 10 allows ~5 tool rounds before GraphRecursionError (caught → noop fallback)
_GRAPH_CONFIG = {"recursion_limit": 10}


def _make_llm_node(prompt_provider: Callable[[], str], kind: str, bound_model):
    """Build the 'llm' node. The prompt is rebuilt per call (settings may have
    changed) and every invocation is timed for the console metrics (F1)."""
    def llm_node(state: AgentState) -> dict:
        messages = [SystemMessage(content=prompt_provider())] + list(state["messages"])
        t0 = time.monotonic()
        try:
            response = bound_model.invoke(messages)
        except Exception as e:
            console_state.record_llm_call(kind, (time.monotonic() - t0) * 1000, False, None, str(e))
            raise
        console_state.record_llm_call(
            kind, (time.monotonic() - t0) * 1000, True,
            getattr(response, "usage_metadata", None),
        )
        return {"messages": [response]}
    return llm_node


def _make_direct_llm_node(prompt_provider: Callable[[], str], kind: str):
    """Build an LLM node with no tools exposed.

    This is used for ordinary chat so a provider cannot turn a plain answer
    (for example, the number 102) into an invalid robot_speak tool call.
    """
    def llm_node(state: AgentState) -> dict:
        messages = [SystemMessage(content=prompt_provider())] + list(state["messages"])
        t0 = time.monotonic()
        try:
            response = llm.invoke(messages)
        except Exception as e:
            console_state.record_llm_call(kind, (time.monotonic() - t0) * 1000, False, None, str(e))
            raise
        console_state.record_llm_call(
            kind, (time.monotonic() - t0) * 1000, True,
            getattr(response, "usage_metadata", None),
        )
        return {"messages": [response]}
    return llm_node


def _make_tool_node(tool_registry: dict):
    """Build a node that executes tools from one explicitly scoped registry.

    Errors are returned as "FAILED: ..." content (not raised), matching the
    convention hardware tools already use, so _is_tool_failed can detect them.
    """
    def tool_node(state: AgentState) -> dict:
        last = state["messages"][-1]
        results = []
        for tc in getattr(last, "tool_calls", None) or []:
            tool = tool_registry.get(tc["name"])
            if tool is None:
                content = f"FAILED: unknown tool '{tc['name']}'"
            else:
                try:
                    content = tool.invoke(tc.get("args") or {})
                except Exception as e:
                    content = f"FAILED: {e}"
            results.append(ToolMessage(
                content="" if content is None else str(content),
                tool_call_id=tc["id"],
                name=tc["name"],
            ))
        return {"messages": results}
    return tool_node


def _route_after_llm(state: AgentState) -> str:
    """Conditional edge: AI message with tool_calls → 'tools'; otherwise END."""
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return END


def _build_agent(
    prompt_provider: Callable[[], str],
    kind: str,
    selected_tools: list | None = None,
):
    """Assemble and compile the state machine for one system prompt."""
    selected_tools = all_tools if selected_tools is None else selected_tools
    bound_model = llm.bind_tools(selected_tools)
    tool_registry = {tool.name: tool for tool in selected_tools}
    graph = StateGraph(AgentState)
    graph.add_node("llm", _make_llm_node(prompt_provider, kind, bound_model))
    graph.add_node("tools", _make_tool_node(tool_registry))
    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", _route_after_llm, {"tools": "tools", END: END})
    graph.add_edge("tools", "llm")
    return graph.compile()


def _build_movement_agent():
    """Build a one-movement-only graph.

    The planning call must select a tool.  The confirmation call deliberately
    has no tools bound; otherwise ``tool_choice='required'`` would force a
    second physical movement after the first one completed.
    """
    required_movement_model = llm.bind_tools(
        _movement_tools,
        tool_choice="required",
    )
    movement_registry = {tool.name: tool for tool in _movement_tools}

    graph = StateGraph(AgentState)
    graph.add_node(
        "llm",
        _make_llm_node(
            _movement_prompt,
            "chat_movement_plan",
            required_movement_model,
        ),
    )
    graph.add_node("tools", _make_tool_node(movement_registry))
    graph.add_node(
        "respond",
        _make_direct_llm_node(_movement_prompt, "chat_movement_response"),
    )
    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", _route_after_llm, {"tools": "tools", END: END})
    graph.add_edge("tools", "respond")
    graph.add_edge("respond", END)
    return graph.compile()


agent = _build_agent(_sensor_prompt, "sensor")
chat_agent = _build_agent(_chat_prompt, "chat")
movement_agent = _build_movement_agent()

# One compiled chat graph per recognised language. The topology is identical;
# only the system prompt's language hint differs, and the prompt provider is
# fixed when a graph is built, so the graphs are cached instead of rebuilt for
# every utterance. "" is the graph without a hint (text chat, older callers).
_chat_agents: dict[str, object] = {"": chat_agent}


def _chat_agent_for(language: str | None = None):
    """The chat graph whose system prompt is written for *language*."""
    language = normalize_language(language)
    if language not in _chat_agents:
        _chat_agents[language] = _build_agent(lambda: _chat_prompt(language), "chat")
    return _chat_agents[language]


# ── Token Management: Chat History Truncator ───────────────────────────────
# Automatically truncates by token count, keeping recent messages to prevent overflow
_trim_history = trim_messages(
    max_tokens=3000,           # Leave enough space for system prompt + current input + reply
    strategy="last",           # Keep newest messages, cut oldest
    token_counter=len,         # Approximate by message count (avoid tokenizer on every call)
    include_system=True,       # Keep system message
    start_on="human",          # First message after truncation must be a human message
)


_MOVEMENT_REQUEST_RE = re.compile(
    r"向前走|前进|后退|倒退|左转|右转|转身|掉头|转一圈|原地转圈|停下|停止|紧急停止|"
    r"\b(?:move|go)\s+(?:forwards?|back(?:wards?)?)\b|\bback\s+up\b|"
    r"\bturn\s+(?:left|right|around)\b|\bspin\s+around\b|\bfull\s+circle\b|"
    r"\b(?:emergency\s+)?(?:stop|halt)\b",
    flags=re.IGNORECASE,
)

def _is_movement_request(text: str) -> bool:
    """Detect whether an utterance clearly asks for physical movement."""
    return bool(_MOVEMENT_REQUEST_RE.search(text))


def _movement_retry_messages(messages: list, first_action: dict) -> list:
    """Ask the LLM to correct a narrated movement that called no motor tool."""
    return list(messages) + [
        (
            "system",
            "The latest user message clearly requests physical robot movement, "
            f"but your previous choice was {first_action.get('tool', 'no tool')}. "
            "Interpret the user's natural wording and call the single most "
            "appropriate movement tool now. Do not call robot_speak or merely "
            "describe the movement. The system will speak your final response "
            "automatically after the movement tool finishes.",
        )
    ]


def _execute_clear_movement_fallback(text: str) -> dict | None:
    """Execute an unambiguous basic motion after both LLM attempts fail.

    This is deliberately a last-resort reliability and safety layer, not the
    primary language interpreter. Negated or ambiguous phrases fail closed.
    """
    normalized = text.strip().lower()
    if re.search(r"\b(?:don't|do not|not to|never)\b|不要|别(?:动|走|转)", normalized):
        return None

    tool_name: str | None = None
    args: dict = {}
    speak_text = ""

    if re.search(r"\bemergency\s+stop\b|紧急停止", normalized):
        tool_name, speak_text = "emergency_stop", "Emergency stop activated."
    elif re.search(r"\b(?:stop|halt)\b|停下|停止", normalized):
        tool_name, speak_text = "stop_robot", "Stopped."
    elif re.search(r"\bspin\s+around\b|\bfull\s+circle\b|转一圈|原地转圈", normalized):
        direction = "right" if re.search(r"\b(?:right|clockwise)\b|顺时针", normalized) else "left"
        tool_name = "spin"
        args = {"direction": direction}
        speak_text = "Spinning one full circle now."
    elif re.search(r"\bturn\s+around\b|转身|掉头", normalized):
        direction = "right" if re.search(r"\b(?:right|clockwise)\b|顺时针", normalized) else "left"
        tool_name = "turn_around"
        args = {"direction": direction}
        speak_text = "Turning around now."
    elif re.search(r"\bturn\s+left\b|左转", normalized):
        tool_name = "turn_left"
        args = {}
        speak_text = "Turning left now."
    elif re.search(r"\bturn\s+right\b|右转", normalized):
        tool_name = "turn_right"
        args = {}
        speak_text = "Turning right now."
    elif re.search(r"\b(?:move|go)\s+back(?:wards?)?\b|\bback\s+up\b|后退|倒退", normalized):
        tool_name = "move_backward"
        args = {"duration": 2.0, "speed": 0.8}
        speak_text = "Moving backward now."
    elif re.search(r"\b(?:move|go)\s+forwards?\b|向前走|前进", normalized):
        tool_name = "move_forward"
        args = {"duration": 2.0, "speed": 0.8}
        speak_text = "Moving forward now."

    if tool_name is None:
        return None

    try:
        result = str(_tools_by_name[tool_name].invoke(args))
    except Exception as exc:
        result = f"FAILED: {exc}"

    failed = result.startswith("FAILED:")
    return {
        "tool": tool_name,
        "args": args,
        "result": result,
        "speak_text": (
            "I understood the movement request, but the movement system is unavailable."
            if failed else speak_text
        ),
        "dialogue_ended": True,
        "path": ["llm", "movement_retry_failed", "clear_command_fallback", tool_name],
    }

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
    """Extract tool call info and LLM final reply from the graph's message state."""
    tool_name = "noop"
    tool_args = {}
    tool_result = ""
    llm_text = ""  # LLM final text reply (not tool return value)
    path: list[str] = []          # executed node sequence, for the console (E2)
    call_names: dict[str, str] = {}   # tool_call_id → tool name

    for msg in result.get("messages", []):
        if isinstance(msg, AIMessage):
            path.append("llm")
            for tc in msg.tool_calls or []:
                call_names[tc.get("id")] = tc.get("name", "tool")
        if isinstance(msg, AIMessage) and msg.tool_calls:
            tc = msg.tool_calls[0]
            tool_name = tc.get("name", "noop")
            tool_args = tc.get("args", {})
        # Tool execution output (only ToolMessage counts — a Human/AI message
        # must not overwrite it, or FAILED: detection breaks)
        if isinstance(msg, ToolMessage):
            tool_result = str(msg.content)
            path.append(getattr(msg, "name", None) or call_names.get(msg.tool_call_id, "tool"))
        # Capture LLM final text reply (last AIMessage without tool_calls)
        if isinstance(msg, AIMessage) and not msg.tool_calls and msg.content:
            llm_text = str(msg.content)

    # Extract the dialogue control marker before cleaning spoken output.  A
    # missing marker fails closed so the mic cannot remain open indefinitely.
    llm_text, dialogue_ended = extract_dialogue_state(llm_text)

    # Clean think tags and emoji
    llm_text = _strip_emoji(_strip_think_tags(llm_text))
    tool_result = _strip_emoji(_strip_think_tags(tool_result))

    return {
        "tool":       tool_name,
        "args":       tool_args,
        "result":     tool_result,
        "speak_text": llm_text,  # What the LLM wants to say to the user
        "dialogue_ended": dialogue_ended,
        "path":       path,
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
            result = target_agent.invoke({"messages": messages}, config=_GRAPH_CONFIG)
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
        logger.warning("[Agent] Call timed out (>%gs), TTS announces busy", _AGENT_TIMEOUT)
        try:
            tts_speak("The system is busy; please try again later.", tone="warning")
        except Exception as tts_err:
            logger.error("[Agent] TTS busy announcement failed: %s", tts_err)
        return busy_action
    except Exception as e:
        logger.error("[Agent] Call exception: %s", e, exc_info=True)
        return busy_action


# ── Public Interface ────────────────────────────────────────────────────────
def _sensor_user_message(state_str: str) -> str:
    """Build the shared sensor-state user message for normal and preview modes."""
    return f"Current system state:\n{state_str}"


def _message_content_text(content) -> str:
    """Normalize text returned by OpenAI-compatible LangChain providers."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("text"):
                parts.append(str(block["text"]))
        return " ".join(parts).strip()
    return str(content or "").strip()


def _fallback_preview_explanation(state_str: str, tool_name: str) -> str:
    """Transparent local fallback when a provider omits assistant text."""
    try:
        fusion = json.loads(state_str)
    except (TypeError, json.JSONDecodeError):
        return f"The model returned no explanation; it chose {tool_name}."

    emotion = fusion.get("emotion") or {}
    if emotion.get("stale"):
        observation = "Vision data is stale; no reliable current face or emotion"
    elif emotion.get("face_detected"):
        observed = emotion.get("emotion", "unknown")
        observation = f"Vision detected the current emotion as {observed}"
    else:
        observation = "Vision currently detects no face"
    return f"The model returned no explanation; {observation}, so it chose {tool_name}."


def preview_agent_decision(state_str: str) -> dict:
    """Return the real model's first tool call without executing any tool.

    This bypasses the LangGraph tool and reflection nodes. It makes exactly
    one invocation using the same system prompt, model client, and bound tool
    schemas as a normal sensor decision.
    """
    response = _llm_with_tools.invoke([
        SystemMessage(
            content=f"{_sensor_prompt()}\n\n{PREVIEW_EXPLANATION_INSTRUCTION}"
        ),
        HumanMessage(content=_sensor_user_message(state_str)),
    ])
    tool_calls = getattr(response, "tool_calls", None) or []
    explanation = _message_content_text(getattr(response, "content", ""))
    explanation_source = "model" if explanation else "fallback"
    if not tool_calls:
        if not explanation:
            explanation = _fallback_preview_explanation(state_str, "noop")
        return {
            "tool": "noop",
            "args": {},
            "result": "Preview response contained no tool call; nothing executed.",
            "explanation": explanation,
            "explanation_source": explanation_source,
            "speak_text": "",
        }

    first = tool_calls[0]
    tool_name = first.get("name", "noop")
    args = first.get("args") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {"raw": args}
    if not explanation:
        explanation = _fallback_preview_explanation(state_str, tool_name)
    return {
        "tool": tool_name,
        "args": args,
        "result": "Preview only; tool was not executed.",
        "explanation": explanation,
        "explanation_source": explanation_source,
        "speak_text": "",
    }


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
    messages = [("user", _sensor_user_message(state_str))]
    return _call_with_timeout(agent, messages, max_retries=1)


def run_chat(text: str, history: list[dict], sensor_state: dict | None = None,
             language: str | None = None) -> tuple[dict, list[dict]]:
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
        language: Language the recogniser reported for this utterance
                  ("en" / "zh"); None (the console's text chat) leaves the
                  prompt's own "reply in the user's language" rule alone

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

    # All chat requests use the tool-enabled agent.
    # The system prompt guarantees exactly one tool call per user turn.
    target_agent = _chat_agent_for(language)
    action = _call_with_timeout(target_agent, messages, max_retries=1)

    # Let the LLM interpret language first. If it only narrates a clear
    # movement request, give it one constrained correction turn instead of
    # silently pretending the robot moved.
    if _is_movement_request(text) and action.get("tool") not in _MOVEMENT_TOOL_NAMES:
        logger.warning(
            "[Agent] Movement request selected non-movement tool %s; retrying",
            action.get("tool", "noop"),
        )
        retry_action = _call_with_timeout(
            movement_agent,
            _movement_retry_messages(messages, action),
            max_retries=0,
        )
        if retry_action.get("tool") in _MOVEMENT_TOOL_NAMES:
            action = retry_action
        else:
            logger.error(
                "[Agent] Movement retry still selected %s: result=%s; trying clear-command fallback",
                retry_action.get("tool", "noop"),
                retry_action.get("result", ""),
            )
            fallback_action = _execute_clear_movement_fallback(text)
            action = fallback_action or {
                "tool": "noop",
                "args": {},
                "result": "FAILED: the model did not select a movement tool",
                "speak_text": "I understood the movement request, but couldn't execute it.",
                "dialogue_ended": True,
                "path": ["llm", "movement_validation_failed"],
            }

    # Build updated history
    updated = history + [
        {"role": "user", "content": text},
        {
            "role": "assistant",
            "content": action.get("speak_text") or action.get("result", ""),
            "action": action,
        },
    ]
    # Keep most recent 20 rounds (40 messages)
    if len(updated) > 40:
        updated = updated[-40:]

    return action, updated
