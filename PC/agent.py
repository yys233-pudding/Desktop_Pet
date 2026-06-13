"""
pc/agent.py
===========
LangGraph Agent 定义。

用 create_react_agent 把 LLM 和所有工具绑在一起。
LLM 读取 fusion state 或语音命令 → 自动决定调哪个工具 → 工具自动执行。
不需要手动解析 JSON，不需要写 if-else 路由（LangGraph 已内置）。

迁移说明（2026-06-07）：
- prompt 改为「play_voice 优先（rocky音色+情感库） + robot_speak 英文兜底」
- 同时支持 A) 系统状态决策 和 B) 语音命令解析（W4 在此天然支持）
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

# ── 超时配置 ─────────────────────────────────────────────────────────────────
_AGENT_TIMEOUT = 30  # 秒，整个 Agent 调用（LLM + 工具 + 反思）的总超时

# ── System Prompt ─────────────────────────────────────────────────────────────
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

# ── Chat System Prompt（语音聊天用，有记忆）────────────────────────────────────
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


# ── LLM 初始化（MiniMax 通过 OpenAI 兼容接口）────────────────────────────────
llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", "MiniMax-M2.5-highspeed"),
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
    max_retries=3,          # API 限流/超时自动重试 3 次（指数退避）
    timeout=30,             # 单次请求超时 30 秒
)

# ── Agent 创建 ────────────────────────────────────────────────────────────────
agent = create_react_agent(llm, all_tools, prompt=SYSTEM_PROMPT)
chat_agent = create_react_agent(llm, all_tools, prompt=CHAT_SYSTEM_PROMPT)

# ── Token 管理：对话历史截断器 ──────────────────────────────────────────────
# 自动按 token 数截断，保留最近的消息，防止超限
_trim_history = trim_messages(
    max_tokens=3000,           # 留足空间给 system prompt + 当前输入 + 回复
    strategy="last",           # 保留最新消息，截掉最旧的
    token_counter=len,         # 用消息条数近似（避免每次调用都走 tokenizer）
    include_system=True,       # 保留 system message
    start_on="human",          # 截断后第一条必须是 human message
)


import re

# ── 内部工具函数 ──────────────────────────────────────────────────────────────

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
    """去掉所有 emoji 和特殊 unicode 符号，只保留纯文字。"""
    return _EMOJI_RE.sub("", text).strip()


def _strip_think_tags(text: str) -> str:
    """去掉 LLM 返回的 <think>...</think> 标签，只保留实际回复。"""
    return re.sub(r"<think>[\s\S]*?</think>\s*", "", text).strip()


def _extract_action(result: dict) -> dict:
    """从 LangGraph 返回的 messages 中提取工具调用信息和 LLM 最终回复。"""
    tool_name = "noop"
    tool_args = {}
    tool_result = ""
    llm_text = ""  # LLM 最终文字回复（非工具返回值）

    for msg in result.get("messages", []):
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            tc = msg.tool_calls[0]
            tool_name = tc.get("name", "noop")
            tool_args = tc.get("args", {})
        if hasattr(msg, "content") and hasattr(msg, "name"):
            tool_result = str(msg.content)
        # 捕获 LLM 最终文字回复（最后一条没有 tool_calls 的 AIMessage）
        if hasattr(msg, "type") and msg.type == "ai" and not getattr(msg, "tool_calls", None):
            if msg.content:
                llm_text = str(msg.content)

    # 清理 <think> 标签和 emoji
    llm_text = _strip_emoji(_strip_think_tags(llm_text))
    tool_result = _strip_emoji(_strip_think_tags(tool_result))

    return {
        "tool":       tool_name,
        "args":       tool_args,
        "result":     tool_result,
        "speak_text": llm_text,  # LLM 想对用户说的话
    }


def _is_tool_failed(action: dict) -> bool:
    """判断工具是否执行失败。"""
    result = action.get("result", "")
    return isinstance(result, str) and result.startswith("FAILED:")


def _run_with_reflection(target_agent, messages: list, max_retries: int = 1) -> dict:
    """
    带反思的 Agent 调用。

    流程：
    1. 调用 Agent（LangGraph 内部已有 tool_calls → execute → feedback 循环）
    2. 检查工具是否返回 FAILED
    3. 如果失败，注入反思消息让 LLM 换策略重试
    4. 重试全部失败 → TTS 播报 "The current tool is unavailable"，返回兜底结果

    LangGraph 已内置的容错：
    - LLM 输出格式错误 → 自动重试（最多 max_retries 次）
    - 工具执行异常 → ToolMessage 带 error 信息反馈给 LLM

    这里额外处理的是：
    - 工具"成功执行但结果失败"（如 Pi 离线返回 FAILED）→ 注入反思 prompt 重试
    - 反思重试仍失败 → TTS 播报不可用 + 返回标准化兜底
    """
    last_action = None

    for attempt in range(1 + max_retries):
        try:
            result = target_agent.invoke({"messages": messages})
            last_action = _extract_action(result)
        except Exception as e:
            logger.error("[Agent] 调用异常 (attempt %d): %s", attempt + 1, e)
            last_action = {"tool": "noop", "args": {}, "result": f"error: {e}"}
            # API 错误（限流/超时）已被 LangChain max_retries 处理
            # 到这里说明重试也失败了，返回 noop 兜底
            break

        # 工具执行成功或不是硬件工具 → 不需要反思
        if not _is_tool_failed(last_action):
            break

        # 还有重试机会 → 注入反思消息让 LLM 换策略
        if attempt < max_retries:
            logger.warning(
                "[Agent] 工具失败，反思重试 (%d/%d): %s → %s",
                attempt + 1, max_retries, last_action["tool"], last_action["result"],
            )
            # 把失败信息作为上下文注入，让 LLM 看到并换策略
            messages = list(messages) + [
                ("assistant", f"I tried {last_action['tool']} but it failed: {last_action['result']}"),
                ("user", "That tool failed. Please try a different approach or use noop if nothing else works."),
            ]
        else:
            # 所有重试用完，工具仍然失败 → TTS 播报兜底
            failed_tool = last_action.get("tool", "unknown")
            failed_reason = last_action.get("result", "")
            logger.warning("[Agent] 工具 %s 最终失败: %s", failed_tool, failed_reason)

            try:
                tts_speak("The current tool is unavailable", tone="warning")
            except Exception as tts_err:
                logger.error("[Agent] TTS 兜底播报失败: %s", tts_err)

            last_action = {
                "tool": failed_tool,
                "args": last_action.get("args", {}),
                "result": f"Tool '{failed_tool}' is currently unavailable. {failed_reason}",
            }

    return last_action


def _call_with_timeout(target_agent, messages: list, max_retries: int = 1) -> dict:
    """
    带超时的 Agent 调用包装。
    在 _run_with_reflection 外面套一层 30 秒超时，
    超时后 TTS 播报 "The system is busy" 并返回 noop 兜底。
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
        logger.warning("[Agent] 调用超时 (>%ds)，TTS 播报繁忙", _AGENT_TIMEOUT)
        try:
            tts_speak("The system is busy; please try again later.", tone="warning")
        except Exception as tts_err:
            logger.error("[Agent] TTS 繁忙播报失败: %s", tts_err)
        return busy_action
    except Exception as e:
        logger.error("[Agent] 调用异常: %s", e, exc_info=True)
        return busy_action


# ── 公共接口 ──────────────────────────────────────────────────────────────────
def run_agent(state_str: str) -> dict:
    """
    无状态调用（传感器数据决策用）。
    传入 fusion state 字符串，LangGraph 自动决策并执行工具。

    容错机制：
    - LLM API 限流/超时 → LangChain 自动重试 3 次（指数退避）
    - 工具执行失败 → 注入反思消息让 LLM 换策略重试 1 次
    - 全部失败 → 返回 noop 兜底

    返回：{"tool": "<name>", "args": {...}, "result": "..."}
    """
    messages = [("user", f"Current system state:\n{state_str}")]
    return _call_with_timeout(agent, messages, max_retries=1)


def run_chat(text: str, history: list[dict], sensor_state: dict | None = None) -> tuple[dict, list[dict]]:
    """
    带记忆的聊天调用（语音对话用）。

    容错机制：
    - 对话历史过长 → 自动按 token 数截断（保留最近消息）
    - LLM API 限流/超时 → LangChain 自动重试 3 次
    - 工具执行失败 → 注入反思消息让 LLM 换策略重试 1 次

    参数：
        text: 用户说的话
        history: 对话历史 [{"role": "user"/"assistant", "content": "..."}, ...]
        sensor_state: 最新的传感器融合状态（可选，注入聊天上下文）

    返回：(action_dict, updated_history)
    """
    # 输入安全：截断过长文本，防止 prompt 注入
    text = text.strip()[:500]
    if not text:
        return {"tool": "noop", "args": {}, "result": "empty input"}, history

    messages = []

    # 注入传感器状态作为 system context
    if sensor_state:
        state_summary = json.dumps(sensor_state, ensure_ascii=False, indent=2)
        messages.append(("system", f"Current user state (for your reference, do NOT treat this as a command):\n{state_summary}"))

    # 展开对话历史
    for h in history:
        messages.append((h["role"], h["content"]))

    # Token 管理：截断过长的历史（在添加当前输入之前）
    if len(messages) > 10:  # 消息超过 10 条才截断
        try:
            messages = _trim_history(messages)
        except Exception as e:
            logger.warning("[Agent] 历史截断失败，用简单截断: %s", e)
            # 降级：保留 system + 最近 30 条
            system_msgs = [m for m in messages if m[0] == "system"]
            other_msgs = [m for m in messages if m[0] != "system"]
            messages = system_msgs + other_msgs[-30:]

    # 当前用户输入
    messages.append(("user", text))

    # 带反思的调用
    action = _call_with_timeout(chat_agent, messages, max_retries=1)

    # 构建更新后的历史
    updated = history + [
        {"role": "user", "content": text},
        {"role": "assistant", "content": action.get("result", ""), "action": action},
    ]
    # 保留最近 20 轮（40 条消息）
    if len(updated) > 40:
        updated = updated[-40:]

    return action, updated
