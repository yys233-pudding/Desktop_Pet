"""
voice/stt.py
============
语音转文字（STT）模块，使用 OpenAI Whisper 本地推理。

支持两种录音模式：
    1. 手动模式：按 Enter 开始/停止（原有功能）
    2. VAD 自动模式：检测到语音自动开始，静默超时自动停止（新增）

使用方式：
    from voice.stt import record_and_transcribe

    # 手动模式（按 Enter 控制）
    text = record_and_transcribe()

    # VAD 自动模式（说话自动录音，停顿自动停止）
    text = record_and_transcribe(mode="vad")

    # 固定时长模式
    text = record_and_transcribe(duration=5.0)

依赖安装：
    pip install openai-whisper sounddevice soundfile numpy
    # 首次运行会自动下载 Whisper 模型（base 约 140MB）
"""

import os
import logging
import tempfile
import threading
import time
import numpy as np

logger = logging.getLogger(__name__)

# Whisper 模型大小（可通过环境变量调整）
# tiny=39MB 最快  |  base=140MB 推荐  |  small=460MB 更准
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")

# ── VAD 配置（可通过环境变量微调）──────────────────────────────────────────────
# 音量阈值：高于此值视为"正在说话"（RMS 能量值，float32 范围 0~1）
VAD_ENERGY_THRESHOLD = float(os.getenv("VAD_ENERGY_THRESHOLD", "0.02"))
# 静默超时：连续多少秒无语音则自动停止录音
VAD_SILENCE_TIMEOUT = float(os.getenv("VAD_SILENCE_TIMEOUT", "1.5"))
# 语音前缀时间：检测到语音前保留多少秒的缓冲（避免截掉开头）
VAD_PRE_SPEECH_BUFFER = float(os.getenv("VAD_PRE_SPEECH_BUFFER", "0.5"))
# 最长录音时间：防止无限录音（秒）
VAD_MAX_DURATION = float(os.getenv("VAD_MAX_DURATION", "30.0"))

_whisper_model = None   # 懒加载，第一次调用时才加载模型


def _load_model():
    """懒加载 Whisper 模型（只加载一次）"""
    global _whisper_model
    if _whisper_model is None:
        print(f"  🔄 正在加载 Whisper {WHISPER_MODEL} 模型（首次需要片刻）...")
        try:
            import whisper
            _whisper_model = whisper.load_model(WHISPER_MODEL)
            print(f"  ✅ Whisper {WHISPER_MODEL} 加载完成")
        except ImportError:
            raise ImportError("请安装 openai-whisper：pip install openai-whisper")
    return _whisper_model


def _compute_rms(audio_chunk: np.ndarray) -> float:
    """
    计算音频片段的 RMS（Root Mean Square，均方根能量）。

    RMS 是衡量音频信号响度的标准方法。值越大说明声音越响。
    float32 音频数据的 RMS 通常在 0.0 ~ 1.0 之间。
    """
    if len(audio_chunk) == 0:
        return 0.0
    return float(np.sqrt(np.mean(audio_chunk ** 2)))


def record_audio(duration: float = 5.0, sample_rate: int = 16000) -> np.ndarray:
    """
    录制固定时长的音频。

    参数：
        duration: 录音时长（秒）
        sample_rate: 采样率（Whisper 需要 16000Hz）

    返回：
        np.ndarray: 音频数据
    """
    try:
        import sounddevice as sd
    except ImportError:
        raise ImportError("请安装 sounddevice：pip install sounddevice")

    print(f"  🎙  录音中（{duration}秒）...")
    audio = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
    )
    sd.wait()  # 等待录音结束
    print("  ✅ 录音完成")
    return audio.flatten()


def record_until_enter(sample_rate: int = 16000) -> np.ndarray:
    """
    按 Enter 开始录音，再按 Enter 停止（不限时长）。

    返回：
        np.ndarray: 音频数据
    """
    try:
        import sounddevice as sd
    except ImportError:
        raise ImportError("请安装 sounddevice：pip install sounddevice")

    print("  🎙  按 Enter 开始录音...")
    input()

    frames = []
    stop_flag = threading.Event()

    def callback(indata, frame_count, time_info, status):
        if not stop_flag.is_set():
            frames.append(indata.copy())

    print("  🔴 录音中... 按 Enter 停止")
    with sd.InputStream(samplerate=sample_rate, channels=1,
                        dtype="float32", callback=callback):
        input()  # 等待第二次 Enter
        stop_flag.set()

    print("  ✅ 录音停止")
    if not frames:
        return np.array([], dtype="float32")
    return np.concatenate(frames, axis=0).flatten()


def record_with_vad(
    sample_rate: int = 16000,
    energy_threshold: float = VAD_ENERGY_THRESHOLD,
    silence_timeout: float = VAD_SILENCE_TIMEOUT,
    pre_speech_buffer: float = VAD_PRE_SPEECH_BUFFER,
    max_duration: float = VAD_MAX_DURATION,
) -> np.ndarray:
    """
    基于 VAD（Voice Activity Detection，语音活动检测）的自动录音。

    工作原理：
    1. 持续监听麦克风输入
    2. 当音量超过阈值（energy_threshold）时，判定"用户开始说话"
    3. 当音量连续低于阈值超过 silence_timeout 秒时，判定"用户说完了"
    4. 自动停止录音并返回音频数据

    参数：
        sample_rate: 采样率（Whisper 需要 16000Hz）
        energy_threshold: 音量阈值，RMS 能量高于此值视为"有语音"
        silence_timeout: 静默超时（秒），连续静默这么久则自动停止
        pre_speech_buffer: 语音前缓冲（秒），保留开始说话前的音频
        max_duration: 最长录音时间（秒），防止无限录音

    返回：
        np.ndarray: 音频数据（float32, 16kHz）
    """
    try:
        import sounddevice as sd
    except ImportError:
        raise ImportError("请安装 sounddevice：pip install sounddevice")

    # 每帧持续时间（100ms 一帧，平衡实时性和计算开销）
    frame_duration = 0.1  # 秒
    frame_size = int(sample_rate * frame_duration)

    # 前缀缓冲：保留最近 N 帧，避免截掉说话开头
    buffer_frames = int(pre_speech_buffer / frame_duration)
    ring_buffer: list[np.ndarray] = []

    # 录音状态
    speech_frames: list[np.ndarray] = []
    is_speaking = False
    silence_start_time = 0.0
    record_start_time = 0.0

    stop_flag = threading.Event()

    def callback(indata, frame_count, time_info, status):
        nonlocal is_speaking, silence_start_time, record_start_time

        if stop_flag.is_set():
            return

        chunk = indata[:, 0].copy()  # 取单声道
        rms = _compute_rms(chunk)
        current_time = time.time()

        if not is_speaking:
            # 等待语音开始：维护环形缓冲区
            ring_buffer.append(chunk)
            if len(ring_buffer) > buffer_frames:
                ring_buffer.pop(0)

            if rms > energy_threshold:
                # 检测到语音开始！
                is_speaking = True
                record_start_time = current_time
                silence_start_time = 0.0
                # 把缓冲区的前缀音频也加入
                speech_frames.extend(ring_buffer)
                ring_buffer.clear()
                print("  🔴 检测到语音，正在录音...")
                logger.info("[VAD] 检测到语音开始 (RMS=%.4f > %.4f)", rms, energy_threshold)
        else:
            # 正在录音：收集音频
            speech_frames.append(chunk)

            if rms > energy_threshold:
                # 还在说话，重置静默计时
                silence_start_time = 0.0
            else:
                # 静默中
                if silence_start_time == 0.0:
                    silence_start_time = current_time
                elif current_time - silence_start_time > silence_timeout:
                    # 静默超时，停止录音
                    logger.info("[VAD] 静默超时 (%.1fs)，停止录音", silence_timeout)
                    stop_flag.set()

            # 检查最大录音时间
            if current_time - record_start_time > max_duration:
                logger.info("[VAD] 达到最大录音时长 (%.0fs)，停止录音", max_duration)
                stop_flag.set()

    print(f"  🎙  等待语音... (阈值={energy_threshold}, 超时={silence_timeout}s)")

    with sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        blocksize=frame_size,
        callback=callback,
    ):
        # 等待 VAD 完成或超时
        timeout_for_start = max_duration + 60  # 等待开始说话的超时
        start_wait = time.time()

        while not stop_flag.is_set():
            time.sleep(0.1)
            # 如果长时间没检测到语音，给用户提示
            elapsed = time.time() - start_wait
            if not is_speaking and elapsed > 10.0:
                # 每 10 秒提示一次
                start_wait = time.time()
                print("  ⏳ 仍在等待语音...")

            if elapsed > timeout_for_start:
                logger.warning("[VAD] 等待语音超时")
                break

    if not speech_frames:
        print("  ⚠️  未检测到语音")
        return np.array([], dtype="float32")

    duration_recorded = len(speech_frames) * frame_duration
    print(f"  ✅ 录音完成 ({duration_recorded:.1f}秒)")
    return np.concatenate(speech_frames, axis=0).flatten()


def transcribe(audio: np.ndarray, sample_rate: int = 16000,
               language: str = "zh") -> str:
    """
    用 Whisper 将音频转为文字。

    参数：
        audio: 音频数据（float32 numpy array）
        sample_rate: 采样率
        language: 语言代码（"zh"=中文，"en"=英文，None=自动检测）

    返回：
        str: 识别出的文字
    """
    if len(audio) == 0:
        return ""

    model = _load_model()

    # 保存为临时 WAV 文件（Whisper 接受文件路径）
    try:
        import soundfile as sf
    except ImportError:
        raise ImportError("请安装 soundfile：pip install soundfile")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        tmp_path = f.name

    try:
        sf.write(tmp_path, audio, sample_rate)
        result = model.transcribe(
            tmp_path,
            language=language,
            fp16=False,   # CPU 推理时设为 False
        )
        text = result["text"].strip()
        logger.info("[STT] 识别结果: %s", text)
        return text
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def record_and_transcribe(
    duration: float | None = None,
    language: str = "zh",
    mode: str = "manual",
) -> str:
    """
    一键录音 + 转文字。

    参数：
        duration: 录音时长（秒）。仅 mode="fixed" 时使用
        language: 语言代码
        mode: 录音模式
            - "manual"（默认）：按 Enter 控制开始/停止
            - "vad"：自动检测语音开始/结束（推荐）
            - "fixed"：固定时长录音（需指定 duration）

    返回：
        str: 识别出的文字，识别失败时返回 ""
    """
    try:
        if mode == "fixed" and duration is not None:
            audio = record_audio(duration=duration)
        elif mode == "vad":
            audio = record_with_vad()
        else:
            # 默认手动模式
            if duration is not None:
                audio = record_audio(duration=duration)
            else:
                audio = record_until_enter()

        if len(audio) == 0:
            return ""

        print("  ⏳ 识别中...")
        text = transcribe(audio, language=language)
        print(f"  💬 识别结果: 「{text}」")
        return text

    except Exception as e:
        logger.error("[STT] 录音或识别失败: %s", e)
        print(f"  ❌ STT 失败: {e}")
        return ""


# ── 独立测试入口 ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "vad"

    print(f"=== Whisper STT 测试 (模式: {mode}) ===")
    if mode == "vad":
        print("  说话即自动录音，停顿自动结束")
    elif mode == "manual":
        print("  按 Enter 开始/停止")

    text = record_and_transcribe(mode=mode)
    if text:
        print(f"\n最终识别文字：{text}")
    else:
        print("\n未识别到内容")
