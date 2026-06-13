"""
pi/voice_loop.py
================
Pi 端语音交互循环 — 麦克风录音 → PC Whisper 识别 → PC LLM 决策 → Pi 本地播报。

流程：
    1. VAD 检测用户说话 → 录音
    2. 音频 base64 编码 → POST PC /transcribe → 拿到文字
    3. 文字 → POST PC /voice → 拿到 LLM 回复
    4. 回复文字 → POST Pi localhost:8000/speak → 本地 TTS 播放

用法：
    python pi/voice_loop.py
"""

import base64
import os
import sys
import time
import struct
import tempfile
import subprocess
import threading
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from comm.auth import get_secret_headers

# ── 配置 ──────────────────────────────────────────────────────────────────────
PC_BASE_URL = os.getenv("PC_BASE_URL", "http://10.21.31.87:8001")
PI_BASE_URL = os.getenv("PI_BASE_URL", "http://localhost:8000")
TRANSCRIBE_URL = f"{PC_BASE_URL}/transcribe"
VOICE_URL = f"{PC_BASE_URL}/voice"
SPEAK_URL = f"{PI_BASE_URL}/speak"

SAMPLE_RATE = 16000
VAD_ENERGY_THRESHOLD = float(os.getenv("VAD_ENERGY_THRESHOLD", "0.02"))
VAD_SILENCE_TIMEOUT = float(os.getenv("VAD_SILENCE_TIMEOUT", "3.0"))
VAD_MAX_DURATION = float(os.getenv("VAD_MAX_DURATION", "15.0"))
SERVICE_RETRY_INTERVAL = float(os.getenv("SERVICE_RETRY_INTERVAL", "5.0"))
DEBUG_MODE = os.getenv("DEBUG_MODE", "0") == "1"  # 设置 DEBUG_MODE=1 保存音频
DEBUG_DIR = "/tmp/pet_pi_audio_debug"  # 保存位置
VOICE_INPUT_DEVICE = os.getenv("VOICE_INPUT_DEVICE", "").strip()

# 播放 TTS 时暂停录音，防止回声
_tts_playing = threading.Event()


def wait_for_service(url: str, label: str) -> None:
    """持续等待服务可用，不因为一次超时就退出。"""
    while True:
        try:
            r = requests.get(url, timeout=5)
            print(f"  ✅ {label} 在线: {r.json().get('msg', '')}")
            return
        except Exception as e:
            print(f"  ⏳ {label} 不可达: {e}")
            print(f"  将在 {SERVICE_RETRY_INTERVAL:.0f}s 后重试...")
            time.sleep(SERVICE_RETRY_INTERVAL)


def _print_audio_devices(sd) -> None:
    """打印可用输入设备，方便排查麦克风是否选对。"""
    try:
        print(f"  🎚 默认音频设备: {sd.default.device}")
        print("  🎛 可用输入设备:")
        for idx, device in enumerate(sd.query_devices()):
            if device.get("max_input_channels", 0) > 0:
                print(
                    f"    [{idx}] {device['name']} | inputs={device['max_input_channels']} | sr={device['default_samplerate']}"
                )
        if VOICE_INPUT_DEVICE:
            print(f"  🎤 指定输入设备: {VOICE_INPUT_DEVICE}")
    except Exception as e:
        print(f"  ⚠️ 读取音频设备失败: {e}")


def record_with_vad() -> bytes:
    """
    用 VAD 录音（检测到说话开始，静默超时结束）。
    返回 WAV 格式的 bytes。
    """
    try:
        import sounddevice as sd
        import numpy as np
    except ImportError:
        print("  ❌ 需要安装 sounddevice: pip install sounddevice numpy")
        return b""

    _print_audio_devices(sd)

    frame_duration = 0.1
    frame_size = int(SAMPLE_RATE * frame_duration)

    speech_frames = []
    is_speaking = False
    silence_start = 0.0
    record_start = 0.0

    import threading
    stop_flag = threading.Event()

    def callback(indata, frame_count, time_info, status):
        nonlocal is_speaking, silence_start, record_start
        if stop_flag.is_set() or _tts_playing.is_set():
            return

        chunk = indata[:, 0].copy()
        # 改进能量计算：使用 RMS 而不是简单的平均
        rms = float(np.sqrt(np.mean(chunk ** 2)))
        
        now = time.time()

        if not is_speaking:
            if rms > VAD_ENERGY_THRESHOLD:
                is_speaking = True
                record_start = now
                silence_start = 0.0
                speech_frames.append(chunk)
                print(f"  🔴 检测到语音（能量={rms:.4f}，阈值={VAD_ENERGY_THRESHOLD}），录音中...")
        else:
            speech_frames.append(chunk)
            if rms > VAD_ENERGY_THRESHOLD:
                silence_start = 0.0
            else:
                if silence_start == 0.0:
                    silence_start = now
                elif now - silence_start > VAD_SILENCE_TIMEOUT:
                    print(f"  ⏸ 检测到静默 {VAD_SILENCE_TIMEOUT:.1f}s，录音结束")
                    stop_flag.set()
            if now - record_start > VAD_MAX_DURATION:
                print(f"  ⏱ 达到最大录音时长 {VAD_MAX_DURATION:.1f}s，结束")
                stop_flag.set()

    print(f"  🎙 等待语音 (阈值={VAD_ENERGY_THRESHOLD}, 超时={VAD_SILENCE_TIMEOUT:.1f}s)")
    if DEBUG_MODE:
        print(f"  🔍 调试模式开启，音频将保存到 {DEBUG_DIR}")
    print(f"  💡 如果识别不了，试试: VAD_ENERGY_THRESHOLD=0.01 python voice_loop.py")

    input_stream_kwargs = {
        "samplerate": SAMPLE_RATE,
        "channels": 1,
        "dtype": "float32",
        "blocksize": frame_size,
        "callback": callback,
    }
    if VOICE_INPUT_DEVICE:
        input_stream_kwargs["device"] = VOICE_INPUT_DEVICE

    with sd.InputStream(**input_stream_kwargs):
        start_wait = time.time()
        while not stop_flag.is_set():
            time.sleep(0.1)
            if not is_speaking and time.time() - start_wait > 30:
                print("  ⏳ 仍在等待语音...")
                start_wait = time.time()

    if not speech_frames:
        print("  ⚠️ 未检测到语音")
        return b""

    audio = np.concatenate(speech_frames, axis=0).flatten()
    duration = len(audio) / SAMPLE_RATE
    print(f"  ✅ 录音完成 ({duration:.1f}s)")

    # 转 WAV bytes
    wav_bytes = _numpy_to_wav(audio, SAMPLE_RATE)
    return wav_bytes


def _numpy_to_wav(audio, sample_rate) -> bytes:
    """numpy float32 array → WAV bytes，并应用自适应增益。"""
    import io
    import numpy as np

    # 计算音频幅度
    rms = float(np.sqrt(np.mean(audio ** 2)))
    peak = float(np.abs(audio).max())
    
    # 自适应增益：如果音量太小，自动增大
    if rms > 0:
        # 目标 RMS = 0.1（相对于 [-1, 1] 范围）
        target_rms = 0.1
        gain = target_rms / (rms + 1e-8)
        gain = min(gain, 10.0)  # 限制最大增益为 10x
        audio = audio * gain
    
    # 规范化到 [-1, 1]
    peak_norm = float(np.abs(audio).max())
    if peak_norm > 1.0:
        audio = audio / peak_norm
    
    # 转 int16
    audio_int16 = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    
    buffer = io.BytesIO()
    num_samples = len(audio_int16)
    data_size = num_samples * 2
    buffer.write(b"RIFF")
    buffer.write(struct.pack("<I", 36 + data_size))
    buffer.write(b"WAVE")
    buffer.write(b"fmt ")
    buffer.write(struct.pack("<IHHIIHH", 16, 1, 1, sample_rate,
                             sample_rate * 2, 2, 16))
    buffer.write(b"data")
    buffer.write(struct.pack("<I", data_size))
    buffer.write(audio_int16.tobytes())
    
    result = buffer.getvalue()
    print(f"  📊 音频处理: RMS={rms:.4f} → 增益x{gain:.1f}, Peak={peak_norm:.3f}, 时长={len(audio_int16)/sample_rate:.2f}s")
    
    # 调试模式：保存音频
    if DEBUG_MODE:
        os.makedirs(DEBUG_DIR, exist_ok=True)
        import time as time_module
        timestamp = int(time_module.time() * 1000) % 100000
        debug_path = f"{DEBUG_DIR}/audio_{timestamp}.wav"
        with open(debug_path, "wb") as f:
            f.write(result)
        print(f"  💾 已保存音频到 {debug_path}")
    
    return result


def transcribe(wav_bytes: bytes) -> str:
    """发送音频到 PC 服务器识别，返回文字。"""
    audio_b64 = base64.b64encode(wav_bytes).decode("utf-8")
    try:
        print(f"  📤 上传 {len(audio_b64)/1024:.1f}KB 音频到 {TRANSCRIBE_URL}")
        resp = requests.post(
            TRANSCRIBE_URL,
            json={"audio": audio_b64, "sample_rate": SAMPLE_RATE},
            headers=get_secret_headers(),
            timeout=30,
        )
        if resp.status_code == 200:
            result = resp.json()
            text = result.get("text", "")
            if not text:
                print(f"  ⚠️ STT 返回空: 完整响应={result}")
            else:
                print(f"  ✅ STT 识别成功: {text}")
            return text
        print(f"  ❌ STT 错误 HTTP {resp.status_code}: {resp.text[:100]}")
        return ""
    except requests.RequestException as e:
        print(f"  ❌ STT 请求失败: {e}")
        return ""


def chat(text: str) -> str:
    """发送文字到 PC 服务器的 LLM，返回要播放的文字。"""
    try:
        resp = requests.post(
            VOICE_URL,
            json={"text": text},
            headers=get_secret_headers(),
            timeout=60,
        )
        if resp.status_code == 200:
            data = resp.json()
            # 优先用 speak_text（LLM 想说的话），避免和工具返回值重复
            speak_text = data.get("speak_text", "")
            if not speak_text:
                speak_text = data.get("action", {}).get("result", "")
            return speak_text
        print(f"  ❌ Chat 错误 HTTP {resp.status_code}: {resp.text[:100]}")
        return ""
    except requests.RequestException as e:
        print(f"  ❌ Chat 请求失败: {e}")
        return ""


def speak(text: str) -> bool:
    """调用 Pi 本地 /speak 端点播放语音。播放期间暂停录音防回声。"""
    _tts_playing.set()  # 暂停录音
    try:
        resp = requests.post(
            SPEAK_URL,
            json={"text": text, "tone": "friendly"},
            headers=get_secret_headers(),
            timeout=30,
        )
        return resp.status_code == 200
    except requests.RequestException as e:
        print(f"  ❌ TTS 播放失败: {e}")
        return False
    finally:
        time.sleep(0.5)  # 等喇叭余音消散
        _tts_playing.clear()  # 恢复录音


def main():
    print("=" * 50)
    print("  🎙 Desktop Pet — Pi 语音交互")
    print(f"  PC 服务器:  {PC_BASE_URL}")
    print(f"  Pi TTS:     {SPEAK_URL}")
    print("=" * 50)
    print(f"  📋 当前参数:")
    print(f"    VAD_ENERGY_THRESHOLD={VAD_ENERGY_THRESHOLD} (越小越灵敏)")
    print(f"    VAD_SILENCE_TIMEOUT={VAD_SILENCE_TIMEOUT}s (静默超时)")
    print(f"    DEBUG_MODE={'开启' if DEBUG_MODE else '关闭'}")
    print("=" * 50)

    # 检查连通性，但不要因为一次超时就退出
    wait_for_service(f"{PC_BASE_URL}/", "PC 服务器")
    print("  ℹ️ Pi TTS 仅在播报时使用，不阻塞语音检测；如果未启动，播报会自动失败并跳过。")

    print("-" * 50)

    while True:
        try:
            # 1. 录音
            wav_bytes = record_with_vad()
            if not wav_bytes:
                continue

            # 2. 识别
            print(f"  ⏳ 识别中 (上传 {len(wav_bytes)/1024:.1f}KB 音频)...")
            text = transcribe(wav_bytes)
            if not text:
                print("  ⚠️ 未识别到内容")
                print(f"  💡 诊断: 检查 PC 端 {TRANSCRIBE_URL} 是否在线；或尝试 VAD_ENERGY_THRESHOLD=0.03 python voice_loop.py")
                speak("Sorry, I didn't catch that.")
                continue
            print(f"  🗣 用户: {text}")

            # 3. LLM 决策
            print("  ⏳ 思考中...")
            reply = chat(text)
            if not reply:
                print("  ⚠️ LLM 无回复")
                speak("Sorry, I didn't understand that.")
                continue
            print(f"  💬 Pip: {reply}")

            # 4. 播放
            speak(reply)

        except KeyboardInterrupt:
            print("\n👋 退出语音模式")
            break
        except Exception as e:
            print(f"  ❌ 异常: {e}")
            speak("Something went wrong. Please try again.")
            continue


if __name__ == "__main__":
    main()
