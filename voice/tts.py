"""
voice/tts.py
============
文字转语音（TTS）模块。

优先使用 edge-tts（微软 Azure 云端合成，中文效果好）。
无网络时自动降级到 pyttsx3（本地离线合成）。

使用方式：
    from voice.tts import speak
    speak("你好，我是你的桌面宠物！")
    speak("注意休息", tone="warning")

安装依赖：
    pip install edge-tts pyttsx3
"""

import asyncio
import logging
import os
import tempfile

logger = logging.getLogger(__name__)

# ── 语音配置 ──────────────────────────────────────────────────────────────────
# edge-tts 中文声音选项：
#   zh-CN-XiaoxiaoNeural  — 女声，温柔自然（推荐）
#   zh-CN-YunxiNeural     — 男声，清晰沉稳
#   zh-CN-XiaoyiNeural    — 女声，活泼可爱
EDGE_TTS_VOICE = os.getenv("TTS_VOICE", "zh-CN-XiaoxiaoNeural")

# tone → 语速和音量映射
TONE_SETTINGS = {
    "normal":   {"rate": "+0%",   "volume": "+0%"},
    "friendly": {"rate": "-5%",   "volume": "+5%"},   # 稍慢，温柔
    "warning":  {"rate": "+10%",  "volume": "+15%"},  # 稍快，响亮
}


# ── edge-tts 异步实现 ─────────────────────────────────────────────────────────

async def _speak_edge_async(text: str, tone: str = "normal") -> None:
    """用 edge-tts 合成并播放语音（异步）"""
    try:
        import edge_tts
        import subprocess
    except ImportError:
        raise ImportError("请安装 edge-tts：pip install edge-tts")

    settings = TONE_SETTINGS.get(tone, TONE_SETTINGS["normal"])

    communicate = edge_tts.Communicate(
        text=text,
        voice=EDGE_TTS_VOICE,
        rate=settings["rate"],
        volume=settings["volume"],
    )

    # 保存到临时文件再播放（比流式更稳定）
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        tmp_path = f.name

    try:
        await communicate.save(tmp_path)
        # 跨平台播放：macOS 用 afplay，Windows 用 start，Linux 用 mpg123/ffplay
        import platform
        system = platform.system()
        if system == "Darwin":
            subprocess.run(["afplay", tmp_path], check=True, capture_output=True)
        elif system == "Windows":
            os.startfile(tmp_path)
        else:
            # Linux：优先 mpg123，没有则用 ffplay
            for player in ["mpg123", "ffplay"]:
                result = subprocess.run(
                    ["which", player], capture_output=True
                )
                if result.returncode == 0:
                    subprocess.run(
                        [player, "-nodisp", "-autoexit", tmp_path]
                        if player == "ffplay"
                        else [player, "-q", tmp_path],
                        check=True, capture_output=True,
                    )
                    break
            else:
                logger.warning("[TTS] 未找到音频播放器（mpg123/ffplay），跳过播放")
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# ── pyttsx3 本地降级实现 ───────────────────────────────────────────────────────

def _speak_pyttsx3(text: str, tone: str = "normal") -> None:
    """用 pyttsx3 本地合成并播放语音（同步，离线）"""
    try:
        import pyttsx3
    except ImportError:
        raise ImportError("请安装 pyttsx3：pip install pyttsx3")

    engine = pyttsx3.init()

    # tone → 语速映射（pyttsx3 默认约 200 wpm）
    rate_map = {"normal": 180, "friendly": 160, "warning": 210}
    engine.setProperty("rate", rate_map.get(tone, 180))
    engine.setProperty("volume", 1.0)

    engine.say(text)
    engine.runAndWait()
    engine.stop()


# ── 公共接口 ──────────────────────────────────────────────────────────────────

def speak(text: str, tone: str = "normal") -> None:
    """
    让机器人说话。

    参数：
        text (str): 要说的内容
        tone (str): 语气 — normal | friendly | warning

    优先使用 edge-tts（需要网络），失败时降级到 pyttsx3（本地离线）。
    两者都不可用时打印文字并记录警告。
    """
    if not text:
        return

    logger.info("[TTS] 播报 [%s]: %s", tone, text)
    print(f"  🔊 TTS [{tone}]: 「{text}」")

    # 尝试 edge-tts
    try:
        import edge_tts  # noqa: F401（只是检查是否安装）
        # 如果当前在 async 上下文里，用 asyncio.create_task 或直接 await
        # 这里用同步方式包装异步调用
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # FastAPI 等已有事件循环的场景：在线程池里跑
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as pool:
                    future = pool.submit(
                        asyncio.run, _speak_edge_async(text, tone)
                    )
                    future.result(timeout=15)
            else:
                loop.run_until_complete(_speak_edge_async(text, tone))
        except RuntimeError:
            asyncio.run(_speak_edge_async(text, tone))
        return

    except ImportError:
        logger.debug("[TTS] edge-tts 未安装，降级到 pyttsx3")
    except Exception as e:
        logger.warning("[TTS] edge-tts 失败（%s），降级到 pyttsx3", e)

    # 降级到 pyttsx3
    try:
        _speak_pyttsx3(text, tone)
        return
    except ImportError:
        logger.debug("[TTS] pyttsx3 未安装")
    except Exception as e:
        logger.warning("[TTS] pyttsx3 失败: %s", e)

    # 两者都失败，仅打印
    logger.warning("[TTS] 无可用 TTS 引擎，仅打印文字")
