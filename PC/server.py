"""
pc/server.py
============
Desktop Pet LLM — FastAPI 服务器（LangGraph 版）

数据流：
    Pi（每 10 秒）──POST /pi/upload──→ api_server ──融合──→ LLM Agent
    PC（每 10 秒）──POST /pc/upload──↗

融合后的状态格式（给 LLM 用）：
{
    "device": "raspberry_pi_01",
    "timestamp": 1778571200.0,
    "emotion": {"emotion": "tired", "confidence": 0.91, "face_detected": true},
    "robot":   {"edge_danger": false, "obstacle_detected": false, "safe_distance_cm": 24.5},
    "usage":   {"current_app": "VSCode", "continuous_time": 150.0, "today_total": 2700.0},
    "voice":   {"user_speaking": false, "last_command": "move forward"}
}

启动方式（从项目根目录运行）：
    python pc/server.py
    # 或
    uvicorn pc.server:app --host 0.0.0.0 --port 8000 --reload
"""

import json
import logging
import sys
import os
import threading
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, Literal

from pc.agent import run_agent, run_chat
from comm.auth import verify_secret, SECRET_HEADER

# ── 日志 ──────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-20s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

# ── FastAPI ───────────────────────────────────────────────────────────────────
app = FastAPI(title="Desktop Pet LLM Server (LangGraph)", version="3.0.0")


# ── 认证中间件 ───────────────────────────────────────────────────────────────
@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    """所有 POST 请求必须携带 X-Pet-Secret 头。GET / 健康检查放行。"""
    if request.method == "POST":
        secret = request.headers.get(SECRET_HEADER)
        if not verify_secret(secret):
            return JSONResponse(
                status_code=401,
                content={"code": 401, "msg": "Unauthorized: invalid or missing X-Pet-Secret"},
            )
    return await call_next(request)


# =====================================
# Pydantic 数据模型（请求校验）
# =====================================

class EmotionState(BaseModel):
    emotion: Literal["happy", "sad", "neutral", "tired", "angry", "stressed"]
    confidence: float
    face_detected: bool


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


class PiData(BaseModel):
    """树莓派 POST 的数据格式"""
    device: str
    timestamp: float
    emotion: EmotionState
    safety: SafetyState
    voice: VoiceState
    app_usage: Optional[PCAppUsage] = None


class PCData(BaseModel):
    """PC POST 的数据格式"""
    device: str
    timestamp: float
    app_usage: PCAppUsage


# =====================================
# 全局状态存储
# =====================================

_pi_state: dict | None = None      # 最新的 Pi 数据
_pc_state: dict | None = None      # 最新的 PC 数据
_last_fusion: dict | None = None   # 上一次融合状态（用于去重）
_agent_lock = asyncio.Lock()       # 防止并发调用 LLM（传感器用）

# 语音聊天相关
_chat_history: list[dict] = []     # 对话历史
_chat_lock = threading.Lock()      # 保护对话历史（跨线程）
_latest_state: dict | None = None  # 最新融合状态（注入聊天上下文用）

# 对话历史持久化
_HISTORY_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "chat_history.json")


def _load_chat_history() -> list[dict]:
    """从文件加载对话历史（启动时调用）。"""
    try:
        if os.path.exists(_HISTORY_FILE):
            with open(_HISTORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                logger.info("[Server] 加载对话历史: %d 条消息", len(data))
                return data[-40:]  # 最多恢复 20 轮
    except Exception as e:
        logger.warning("[Server] 加载对话历史失败: %s", e)
    return []


def _save_chat_history(history: list[dict]) -> None:
    """保存对话历史到文件（每次聊天后调用）。"""
    try:
        with open(_HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(history[-40:], f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.warning("[Server] 保存对话历史失败: %s", e)


# =====================================
# 数据融合逻辑
# =====================================

def _build_fusion_state() -> dict | None:
    """
    将 Pi 数据和 PC 数据融合为 LLM 期望的统一格式。

    转换说明：
    - Pi 的 safety.edge_detected  → robot.edge_danger
    - PC 的 continuous_time_minutes → usage.continuous_time（转为秒）
    - PC 的 today_total_time_minutes → usage.today_total（转为秒）
    """
    if _pi_state is None:
        return None

    # 基础：直接取 Pi 数据
    emotion = _pi_state.get("emotion", {})
    safety = _pi_state.get("safe", _pi_state.get("safety", {}))
    voice = _pi_state.get("voice", {})

    # 转换 safety → robot
    robot = {
        "edge_danger": safety.get("edge_detected", False),
        "obstacle_detected": safety.get("obstacle_detected", False),
        "safe_distance_cm": safety.get("safe_distance_cm"),
    }

    # 转换 app_usage → usage（分钟 → 秒）
    if _pc_state and "app_usage" in _pc_state:
        app = _pc_state["app_usage"]
    elif "app_usage" in _pi_state and _pi_state["app_usage"]:
        app = _pi_state["app_usage"]
    else:
        app = {}

    usage = {
        "current_app": app.get("current_app", "unknown"),
        "continuous_time": app.get("continuous_time_minutes", 0) * 60,
        "today_total": app.get("today_total_time_minutes", 0) * 60,
    }

    fusion = {
        "device": _pi_state.get("device", "raspberry_pi_01"),
        "timestamp": _pi_state.get("timestamp", 0),
        "emotion": {
            "emotion": emotion.get("emotion", "neutral"),
            "confidence": emotion.get("confidence", 0),
            "face_detected": emotion.get("face_detected", False),
        },
        "robot": robot,
        "usage": usage,
        "voice": {
            "user_speaking": voice.get("user_speaking", False),
            "last_command": voice.get("last_command"),
        },
    }

    return fusion


# ── 健康检查 ──────────────────────────────────────────────────────────────────
@app.get("/")
def health_check():
    return {
        "code": 200,
        "msg": "Desktop Pet LLM Server (LangGraph) is running",
        "pi_connected": _pi_state is not None,
        "pc_connected": _pc_state is not None,
    }


# ── 核心处理逻辑 ──────────────────────────────────────────────────────────────
async def _handle_fusion() -> JSONResponse:
    """融合状态变化时调用 LLM Agent 决策。"""
    global _last_fusion, _latest_state

    fusion = _build_fusion_state()
    if fusion is None:
        return JSONResponse(content={"code": 200, "msg": "等待 Pi 数据..."})

    # 更新最新状态（供语音聊天注入上下文用）
    _latest_state = fusion

    # 状态去重：只有融合状态变化时才触发 LLM
    if fusion == _last_fusion:
        logger.debug("[Server] 融合状态未变化，跳过决策")
        return JSONResponse(content={"code": 200, "msg": "no change"})

    # 加锁：同一时间只允许一个 LLM 调用，后来的请求等锁期间数据会更新，拿到锁后再判断
    async with _agent_lock:
        # 二次去重：等锁期间可能已被上一个请求处理过
        if fusion == _last_fusion:
            logger.debug("[Server] 等锁期间已被处理，跳过")
            return JSONResponse(content={"code": 200, "msg": "no change"})

        _last_fusion = fusion

        state_str = json.dumps(fusion, ensure_ascii=False, indent=2)
        logger.info("[Server] 融合状态:\n%s", state_str)

        try:
            action = run_agent(state_str)
            logger.info("[Server] Agent 决策: %s", action)
        except Exception as e:
            logger.error("[Server] Agent 执行失败: %s", e, exc_info=True)
            action = {"tool": "noop", "args": {}, "result": f"error: {e}"}

    return JSONResponse(content={
        "code": 200,
        "msg": "决策完成",
        "fusion_state": fusion,
        "action": action,
    })


# ── 端点 1：接收树莓派数据 ───────────────────────────────────────────────────
@app.post("/pi/upload")
async def upload_pi_data(data: PiData):
    """接收树莓派每 2 秒推送的状态数据（情绪+安全+语音）"""
    global _pi_state
    _pi_state = data.model_dump()

    logger.info("[Server] 收到 Pi 数据: emotion=%s, edge=%s",
                _pi_state.get("emotion", {}).get("emotion"),
                _pi_state.get("safety", {}).get("edge_detected"))

    return await _handle_fusion()


# ── 端点 2：接收 PC 应用数据 ─────────────────────────────────────────────────
@app.post("/pc/upload")
async def upload_pc_data(data: PCData):
    """接收 PC 每 3 秒推送的应用使用数据"""
    global _pc_state
    _pc_state = data.model_dump()

    logger.info("[Server] 收到 PC 数据: app=%s, continuous=%.1fmin",
                _pc_state.get("app_usage", {}).get("current_app"),
                _pc_state.get("app_usage", {}).get("continuous_time_minutes", 0))

    return await _handle_fusion()


# ── 端点 3：语音聊天 ─────────────────────────────────────────────────────────
@app.post("/voice")
async def voice_command(request: Request):
    """
    接收语音识别文字，传给带记忆的 Chat Agent 处理。
    支持多轮对话，Agent 能记住之前的聊天内容和用户状态。

    Body: {"text": "你好"}
    """
    try:
        body = await request.json()
        text = body.get("text", "").strip()[:500]  # 截断防注入
    except Exception as e:
        return JSONResponse(status_code=400, content={"code": 400, "msg": "Invalid JSON"})

    if not text:
        return JSONResponse(status_code=400, content={"code": 400, "msg": "text 不能为空"})

    logger.info("[Server] 收到语音: %s", text)

    try:
        with _chat_lock:
            current_history = list(_chat_history)
            current_state = _latest_state

        action, updated_history = await asyncio.to_thread(
            run_chat, text, current_history, current_state
        )

        with _chat_lock:
            _chat_history[:] = updated_history
            _save_chat_history(updated_history)

        logger.info("[Server] Chat 回复: %s", action.get("result", ""))
    except Exception as e:
        logger.error("[Server] Chat 执行失败: %s", e, exc_info=True)
        action = {"tool": "noop", "args": {}, "result": f"error: {e}"}

    # 决定播放哪条文字，避免重复：
    # - 如果 LLM 调了语音工具（play_voice/robot_speak）→ 只播工具返回值
    # - 如果 LLM 没调语音工具（纯聊天/noop）→ 播 LLM 自然语言回复
    tool = action.get("tool", "noop")
    tool_result = action.get("result", "")
    llm_reply = action.get("speak_text", "")
    voice_tools = {"play_voice", "robot_speak"}

    if tool in voice_tools:
        speak_text = tool_result
    else:
        speak_text = llm_reply

    logger.info("[Server] speak_text='%s' (tool=%s, tool_result='%s', llm_reply='%s')",
                speak_text, tool, tool_result[:50], llm_reply[:50])

    return JSONResponse(content={
        "code": 200,
        "msg": "chat 完成",
        "speak_text": speak_text,
        "action": action,
    })


# ── 端点 4：语音识别（接收音频，返回文字）────────────────────────────────────
@app.post("/transcribe")
async def transcribe_audio(request: Request):
    """
    接收 Pi 录制的音频（base64 WAV），用 Whisper 识别，返回文字。

    Body: {"audio": "<base64 编码的 WAV 数据>", "sample_rate": 16000}
    返回: {"text": "识别出的文字"}
    """
    import base64
    import tempfile

    try:
        body = await request.json()
        audio_b64 = body.get("audio", "")
    except Exception:
        return JSONResponse(status_code=400, content={"code": 400, "msg": "Invalid JSON"})

    if not audio_b64:
        return JSONResponse(status_code=400, content={"code": 400, "msg": "audio 不能为空"})

    try:
        # base64 → WAV bytes（Pi 发的是完整 WAV，带 header）
        audio_bytes = base64.b64decode(audio_b64)

        # 直接写 WAV 文件给 Whisper（不做 numpy 转换，避免 header 被当数据）
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp_path = f.name
            f.write(audio_bytes)

        # Whisper 识别
        from voice.stt import _load_model
        model = _load_model()
        result = model.transcribe(tmp_path, language="zh", fp16=False)
        text = result["text"].strip()

        # 清理
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

        logger.info("[Server] STT 识别: %s", text)
        return JSONResponse(content={"code": 200, "text": text})

    except Exception as e:
        logger.error("[Server] STT 失败: %s", e, exc_info=True)
        return JSONResponse(status_code=500, content={"code": 500, "msg": f"STT failed: {e}"})


# ── 启动时加载对话历史 ───────────────────────────────────────────────────────
@app.on_event("startup")
async def _on_startup():
    """FastAPI 启动后加载对话历史。"""
    _chat_history[:] = _load_chat_history()
    logger.info("[Server] 对话历史已加载 (%d 条)", len(_chat_history))


# ── 启动入口 ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("   Desktop Pet LLM Server  (LangGraph v3)")
    print(f"   监听: http://0.0.0.0:8001")
    print("   端点: POST /pi/upload    (树莓派数据)")
    print("         POST /pc/upload    (PC 应用数据)")
    print("         POST /voice        (文字聊天)")
    print("         POST /transcribe   (音频→文字)")
    print("   按 Ctrl+C 停止")
    print("=" * 55)
    uvicorn.run("pc.server:app", host="0.0.0.0", port=8001, reload=False)
