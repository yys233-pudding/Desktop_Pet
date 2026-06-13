"""
voice/pet_speaker.py — 桌宠语音输出（混合策略）
============================================================
两条路：
  1. play_library(key)  → 播放 Pi 上预生成的库音频（CosyVoice rocky音色+情感，秒播）
  2. rocky_speak(text)  → 库里没有时，用 rocky-tts 实时生成英文（rocky音色，不过 CosyVoice，较快）

架构：本模块在 PC(Mac) 上运行，通过 SSH/scp 驱动 Pi 播放（蓝牙耳机）。
依赖：Mac 已配 SSH 免密到 Pi；Pi 上 ~/pet_voice/ 有库音频；conda 'rocky' 环境装好 rocky-tts。
"""
import os
import shlex
import logging
import subprocess
import tempfile

logger = logging.getLogger(__name__)

# ── 配置（可用环境变量覆盖）──────────────────────────────────────────────────
PI_HOST   = os.getenv("PI_HOST", "pi@10.21.31.23")
CONDA     = os.getenv("CONDA_BIN", "/opt/anaconda3/bin/conda")
ROCKY_DIR = os.path.expanduser(os.getenv("ROCKY_DIR", "~/rocky-tts"))
LIB_DIR   = os.getenv("PI_LIB_DIR", "~/pet_voice")       # Pi 上的库目录
SPEED     = os.getenv("ROCKY_SPEED", "1.2")
_PI_ENV   = "export XDG_RUNTIME_DIR=/run/user/$(id -u)"  # Pi 上 PulseAudio 需要

# 预生成库的 12 个 key（与 ~/pet_voice/manifest.json 对应）
LIBRARY_KEYS = frozenset({
    "welcome", "sit_30", "sit_60", "sit_90",
    "comfort_sad", "comfort_stress", "tired", "eye_care",
    "drink_water", "late_night", "encourage", "happy_hi",
})


def play_library(key: str) -> bool:
    """播放 Pi 上预生成的库音频（秒播）。key 不在库中返回 False。"""
    if key not in LIBRARY_KEYS:
        logger.warning("[PetSpeaker] 库中无此 key: %s", key)
        return False
    try:
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", PI_HOST,
             f"{_PI_ENV}; paplay {LIB_DIR}/{key}.wav"],
            capture_output=True, timeout=30,
        )
        if r.returncode == 0:
            logger.info("[PetSpeaker] 播放库音频: %s", key)
            return True
        logger.error("[PetSpeaker] 播放失败 %s: %s", key, r.stderr.decode()[-200:])
        return False
    except subprocess.TimeoutExpired:
        logger.error("[PetSpeaker] 播放超时: %s", key)
        return False


def rocky_speak(text: str) -> bool:
    """库里没有时的兜底：用 rocky-tts(YourTTS) 实时生成英文 → 传 Pi 播放。"""
    # 安全文本：截断 + 去除首尾空白，防止 CLI 注入
    text = text.strip()[:500]
    if not text:
        return False
    try:
        local = tempfile.mktemp(suffix=".wav", prefix="rocky_rt_")
        # 1) Mac 上用 rocky-tts 生成（--raw 不掉语法，-s 1.2 语速）
        #    "--" 分隔符防止 text 以 "-" 开头被当成 flag
        subprocess.run(
            [CONDA, "run", "-n", "rocky", "python", "rocky_say.py",
             "--raw", "-s", SPEED, "-o", local, "--", text],
            cwd=ROCKY_DIR, capture_output=True, timeout=90,
        )
        if not os.path.exists(local):
            logger.error("[PetSpeaker] rocky 生成失败: %s", text)
            return False
        # 2) 传 Pi（用 shlex.quote 防路径注入）
        safe_local = shlex.quote(local)
        subprocess.run(
            ["scp", "-o", "BatchMode=yes", local, f"{PI_HOST}:/tmp/rocky_rt.wav"],
            capture_output=True, timeout=20,
        )
        # 3) Pi 蓝牙播放
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", PI_HOST,
             f"{_PI_ENV}; paplay /tmp/rocky_rt.wav"],
            capture_output=True, timeout=30,
        )
        logger.info("[PetSpeaker] rocky 实时播放: %s", text)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        logger.error("[PetSpeaker] rocky 实时超时: %s", text)
        return False
    finally:
        # 清理本地临时文件
        try:
            if 'local' in dir() and os.path.exists(local):
                os.remove(local)
        except OSError:
            pass


def speak(message: str = None, text: str = None) -> bool:
    """统一入口：优先库（message=key），库里没有则用 text 实时 rocky 生成。"""
    if message and message in LIBRARY_KEYS:
        return play_library(message)
    if text:
        return rocky_speak(text)
    logger.warning("[PetSpeaker] speak 无有效输入 (message=%s, text=%s)", message, text)
    return False
