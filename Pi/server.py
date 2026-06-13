"""
pi_server.py
============
运行在 Raspberry Pi 上的服务端。
它作为一个执行节点（Hardware Executor），监听 PC 端（通过 mcp/executor.py）发来的 HTTP 指令，
从而控制真实的硬件（如播放声音、控制电机移动、改变屏幕表情等）。

启动方式：
    uvicorn pi_server:app --host 0.0.0.0 --port 8000

TTS 依赖安装（在 Pi 上）：
    # 方案 A：espeak-ng（本地离线，优先推荐，无需网络）
    sudo apt-get install -y espeak-ng

    # 方案 B：edge-tts + mpg123（云端合成，中文效果更好，需要网络）
    pip install edge-tts
    sudo apt-get install -y mpg123
"""

import asyncio
import logging
import os
import subprocess
import tempfile
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Literal

from comm.auth import verify_secret, SECRET_HEADER

# ── 日志配置 ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [Pi] %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── FastAPI 应用 ──────────────────────────────────────────────────────────────
app = FastAPI(title="Pi Hardware Server", version="1.0.0")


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


# ── Request Models（枚举校验 + 参数边界）─────────────────────────────────────
class SpeakRequest(BaseModel):
    text: str
    tone: Literal["normal", "friendly", "warning"] = "normal"

    def __init__(self, **data):
        if "text" in data:
            data["text"] = str(data["text"]).strip()[:500]  # 截断防注入
        super().__init__(**data)

class MoveRequest(BaseModel):
    direction: Literal["forward", "backward", "left", "right"]
    duration: float = 1.0
    speed: float = 0.5

    def __init__(self, **data):
        if "duration" in data:
            data["duration"] = max(0.1, min(float(data["duration"]), 30.0))
        if "speed" in data:
            data["speed"] = max(0.0, min(float(data["speed"]), 1.0))
        super().__init__(**data)

class StopRequest(BaseModel):
    emergency: bool = False

class ExpressionRequest(BaseModel):
    type: Literal["happy", "sad", "angry", "neutral", "tired", "warning"] = "neutral"

class WarnRequest(BaseModel):
    level: Literal["low", "medium", "high"] = "low"

class ComfortRequest(BaseModel):
    emotion: Literal["sad", "stressed"] = "sad"

# ── 路由定义 ──────────────────────────────────────────────────────────────────

@app.get("/")
def health_check():
    """根路径：用于网络存活检测 (如 PC 端 ping_pi)"""
    return {"status": "ok", "msg": "Pi Hardware Server is running"}

# ── TTS 实现 ────────────────────────────────────────────────────────────────

# tone → espeak-ng 语速映射（默认语速 175 wpm）
_ESPEAK_RATE = {"normal": 150, "friendly": 130, "warning": 175}


def _speak_espeak(text: str, tone: str = "normal") -> None:
    """用 espeak-ng 本地合成并播放（离线，最可靠）"""
    rate = _ESPEAK_RATE.get(tone, 150)
    # -v zh    → 中文语音
    # -s <rate> → 语速 (words per minute)
    # -a 180   → 音量 (0-200)
    result = subprocess.run(
        ["espeak-ng", "-v", "zh", "-s", str(rate), "-a", "180", text],
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"espeak-ng 失败: {result.stderr.decode()}")


async def _speak_edge_async(text: str, tone: str = "normal") -> None:
    """用 edge-tts 云端合成 → sox 加呆萌机器人音效 → 播放"""
    import edge_tts  # 仅在需要时导入

    # 模拟《挽救计划》洛基(Rocky)的声音：中性 + 和弦共鸣 + 合成质感
    # 云希(男声)作底，靠 sox 升调中性化 + chorus 制造和弦叠加感
    voice = os.getenv("TTS_VOICE", "zh-CN-YunxiNeural")
    # 语速平稳偏慢（Rocky 说话沉稳）
    rate_map = {"normal": "-8%", "friendly": "-10%", "warning": "+2%"}
    vol_map  = {"normal": "+0%", "friendly": "+0%",  "warning": "+15%"}
    pitch_map = {"normal": "+0Hz", "friendly": "+0Hz", "warning": "+0Hz"}

    communicate = edge_tts.Communicate(
        text=text,
        voice=voice,
        rate=rate_map.get(tone, "+8%"),
        volume=vol_map.get(tone, "+0%"),
        pitch=pitch_map.get(tone, "+15Hz"),
    )

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        tmp_path = f.name
    wav_path = tmp_path.replace(".mp3", ".wav")
    robot_path = tmp_path.replace(".mp3", "_robot.wav")

    try:
        await communicate.save(tmp_path)

        # 用 sox 加呆萌机器人音效：
        #   pitch 250   → 整体升调（更可爱）
        #   echo 0.8 0.7 6 0.4 → 轻微金属回声（机器人感）
        #   treble +3   → 增强高频（更清脆、Q弹）
        has_sox = subprocess.run(
            ["which", "sox"], capture_output=True
        ).returncode == 0

        if has_sox:
            # MP3 → WAV（sox 处理用）
            subprocess.run(
                ["mpg123", "-q", "-w", wav_path, tmp_path],
                check=True, capture_output=True,
            )
            # Rocky 音效链：升调中性化 → chorus(和弦/合唱叠加) → reverb(空间共鸣) → 高频清亮
            subprocess.run(
                ["sox", wav_path, robot_path,
                 "pitch", "150",
                 "chorus", "0.5", "0.9", "50", "0.4", "0.25", "2", "-t",
                           "60", "0.32", "0.4", "1.3", "-s",
                 "reverb", "50",
                 "treble", "+2",
                 "gain", "-n", "-2"],
                check=True, capture_output=True,
            )
            # 播放处理后的音频
            subprocess.run(
                ["aplay", robot_path],
                check=True, capture_output=True,
            )
        else:
            # 没有 sox 就直接播放原始音频
            subprocess.run(
                ["mpg123", "-q", tmp_path],
                check=True, capture_output=True,
            )
    finally:
        for p in (tmp_path, wav_path, robot_path):
            try:
                os.unlink(p)
            except OSError:
                pass


def _tts(text: str, tone: str = "normal") -> dict:
    """
    TTS 调度函数（显式依赖注入策略）：
    1. 优先尝试 edge-tts（中文音质更好，需要网络 + mpg123）
    2. 降级到 espeak-ng（本地离线，Pi 上预装）
    """
    # 方案 A：edge-tts
    try:
        import edge_tts  # noqa: F401
        result = subprocess.run(["which", "mpg123"], capture_output=True)
        if result.returncode == 0:
            # edge-tts 是异步的，在同步路由中用 asyncio.run() 调用
            asyncio.run(_speak_edge_async(text, tone))
            logger.info("[TTS] 使用 edge-tts 播放成功")
            return {"status": "success", "engine": "edge-tts"}
    except ImportError:
        logger.debug("[TTS] edge-tts 未安装，降级到 espeak-ng")
    except Exception as e:
        logger.warning("[TTS] edge-tts 失败（%s），降级到 espeak-ng", e)

    # 方案 B：espeak-ng
    try:
        _speak_espeak(text, tone)
        logger.info("[TTS] 使用 espeak-ng 播放成功")
        return {"status": "success", "engine": "espeak-ng"}
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="TTS 引擎不可用：请在 Pi 上安装 espeak-ng（sudo apt-get install -y espeak-ng）",
        )
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=f"espeak-ng 错误: {e}")


@app.post("/speak")
def handle_speak(req: SpeakRequest):
    logger.info(f"🔊 执行语音播报 [{req.tone}]: {req.text}")
    result = _tts(req.text, req.tone)
    return {"action": "speak", **result}

@app.post("/move")
def handle_move(req: MoveRequest):
    logger.info(f"🤖 执行移动: 方向={req.direction}, 持续时间={req.duration}s, 速度={req.speed}")
    # TODO: 在此处调用 Pi 上的电机驱动 GPIO 控制代码
    return {"status": "success", "action": "move"}

@app.post("/stop")
def handle_stop(req: StopRequest):
    logger.info(f"⏹ 执行停止: 紧急={req.emergency}")
    # TODO: 在此处调用电机刹车/停止逻辑
    return {"status": "success", "action": "stop"}

@app.post("/set_expression")
def handle_expression(req: ExpressionRequest):
    logger.info(f"😀 设置表情: {req.type}")
    # TODO: 在此处控制 Pi 上的屏幕（如 LCD/OLED/HDMI输出）切换表情图片
    return {"status": "success", "action": "set_expression"}

@app.post("/warn")
def handle_warn(req: WarnRequest):
    logger.info(f"⚠️ 发出警告: 等级={req.level}")
    # TODO: 播放警报音效或红灯闪烁
    return {"status": "success", "action": "warn"}

@app.post("/comfort")
def handle_comfort(req: ComfortRequest):
    logger.info(f"💙 安抚用户: 对应情绪={req.emotion}")
    # TODO: 播放柔和动画或治愈音效
    return {"status": "success", "action": "comfort"}

if __name__ == "__main__":
    import uvicorn
    # 注意：监听 0.0.0.0 以允许局域网/Tailscale访问，不能是 127.0.0.1
    # 端口保持 8000，与 PC 端的 PI_ADDRESS 对应
    port = int(os.getenv("PORT", 8000))
    logger.info(f"Starting Pi Hardware Server on 0.0.0.0:{port}...")
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=True)
