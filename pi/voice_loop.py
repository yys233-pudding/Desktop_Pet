"""
pi/voice_loop.py
================
Pi-side voice interaction loop — mic recording → PC Whisper recognition → PC LLM decision → Pi local playback.

Flow:
    1. VAD detects user speaking → record
    2. Audio base64 encode → POST PC /transcribe → get text
    3. Text → POST PC /voice → get LLM reply
    4. Reply text → POST Pi localhost:8000/speak → local TTS playback

Usage:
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
from voice.dialogue import (
    DIALOGUE_IDLE_TIMEOUT,
    WAKE_PREFIX,
    normalize_language,
    phrase,
    split_wake_prefix,
    text_language,
)

# ── Configuration ───────────────────────────────────────────────────────────
PC_BASE_URL = os.getenv("PC_BASE_URL", "").strip()
PI_BASE_URL = os.getenv("PI_BASE_URL", "http://localhost:8000")
TRANSCRIBE_URL = f"{PC_BASE_URL}/transcribe"
VOICE_URL = f"{PC_BASE_URL}/voice"
SPEAK_URL = f"{PI_BASE_URL}/speak"

SAMPLE_RATE = int(os.getenv("VOICE_SAMPLE_RATE", "48000"))
# Whisper works at 16 kHz: downsampling here is a third of the upload and saves
# the PC a resample. 0 uploads the microphone's native rate instead.
UPLOAD_RATE = int(os.getenv("VOICE_UPLOAD_RATE", "16000"))
# Removes fan/desk rumble below this before the clip is normalised; 0 = off.
HIGHPASS_HZ = float(os.getenv("VOICE_HIGHPASS_HZ", "80"))
VAD_ENERGY_THRESHOLD = float(os.getenv("VAD_ENERGY_THRESHOLD", "0.03"))
VAD_SILENCE_TIMEOUT = float(os.getenv("VAD_SILENCE_TIMEOUT", "1.0"))
VAD_MAX_DURATION = float(os.getenv("VAD_MAX_DURATION", "15.0"))
VAD_PRE_SPEECH_BUFFER = float(os.getenv("VAD_PRE_SPEECH_BUFFER", "0.5"))
SERVICE_RETRY_INTERVAL = float(os.getenv("SERVICE_RETRY_INTERVAL", "5.0"))
DEBUG_MODE = os.getenv("DEBUG_MODE", "0") == "1"  # Set DEBUG_MODE=1 to save audio
DEBUG_DIR = "/tmp/pet_pi_audio_debug"  # Save location
VOICE_INPUT_DEVICE = os.getenv("VOICE_INPUT_DEVICE", "").strip()
if VOICE_INPUT_DEVICE == "" or VOICE_INPUT_DEVICE.lower() in ("default", "none"):
    VOICE_INPUT_DEVICE = None
elif VOICE_INPUT_DEVICE.lstrip('-').isdigit():
    VOICE_INPUT_DEVICE = int(VOICE_INPUT_DEVICE)

# Pause recording during TTS playback to prevent echo
_tts_playing = threading.Event()
_remote_tts_playing = threading.Event()


def _watch_playback():
    """PC sequences speak directly to Pi, outside this process's local flag."""
    url = SPEAK_URL.rsplit('/', 1)[0] + '/speech/status'
    last_playing = 0.0
    while True:
        try:
            response = requests.get(url, timeout=1)
            response.raise_for_status()
            if response.json().get('playing'):
                last_playing = time.monotonic()
        except (requests.RequestException, ValueError):
            pass  # Older Pi servers have no status route; local flag still works.
        if time.monotonic() - last_playing < .3:
            _remote_tts_playing.set()
        else:
            _remote_tts_playing.clear()
        time.sleep(.1)

# Console-selected TTS voice/rate, refreshed from every /voice reply so the
# short acknowledgements ("Yes?") use the same voice as the replies.
_last_tts: dict = {}


def wait_for_service(url: str, label: str) -> None:
    """Keep waiting for service to become available, don't exit on a single timeout."""
    while True:
        try:
            r = requests.get(url, timeout=5)
            print(f"  ✅ {label} online: {r.json().get('msg', '')}")
            return
        except Exception as e:
            print(f"  ⏳ {label} unreachable: {e}")
            print(f"  Retrying in {SERVICE_RETRY_INTERVAL:.0f}s...")
            time.sleep(SERVICE_RETRY_INTERVAL)


def _print_audio_devices(sd) -> None:
    """Print available input devices for troubleshooting microphone selection."""
    try:
        print(f"  🎚 Default audio device: {sd.default.device}")
        print("  🎛 Available input devices:")
        for idx, device in enumerate(sd.query_devices()):
            if device.get("max_input_channels", 0) > 0:
                print(
                    f"    [{idx}] {device['name']} | inputs={device['max_input_channels']} | sr={device['default_samplerate']}"
                )
        if VOICE_INPUT_DEVICE:
            print(f"  🎤 Specified input device: {VOICE_INPUT_DEVICE}")
    except Exception as e:
        print(f"  ⚠️ Failed to read audio devices: {e}")


def record_with_vad(speech_wait_timeout: float | None = None) -> tuple[bytes, int]:
    """
    Record with VAD (detect speech start, silence timeout to end).
    Returns (WAV bytes, sample rate of those bytes) — the microphone records at
    SAMPLE_RATE but the clip is uploaded at UPLOAD_RATE.
    """
    try:
        import sounddevice as sd
        import numpy as np

        from voice.audio import prepare_for_upload
    except ImportError:
        print("  ❌ Need to install sounddevice: pip install sounddevice numpy")
        return b"", SAMPLE_RATE

    _print_audio_devices(sd)

    frame_duration = 0.1
    frame_size = int(SAMPLE_RATE * frame_duration)

    speech_frames = []
    pre_speech_frames = []
    pre_speech_frame_count = max(1, int(VAD_PRE_SPEECH_BUFFER / frame_duration))
    is_speaking = False
    silence_start = 0.0
    record_start = 0.0

    import threading
    stop_flag = threading.Event()

    def callback(indata, frame_count, time_info, status):
        nonlocal is_speaking, silence_start, record_start
        if stop_flag.is_set():
            return
        if _tts_playing.is_set() or _remote_tts_playing.is_set():
            speech_frames.clear()
            pre_speech_frames.clear()
            is_speaking = False
            silence_start = 0.0
            return

        chunk = indata[:, 0].copy()
        # Improved energy calculation: use RMS instead of simple average
        rms = float(np.sqrt(np.mean(chunk ** 2)))

        now = time.time()

        if not is_speaking:
            pre_speech_frames.append(chunk)
            if len(pre_speech_frames) > pre_speech_frame_count:
                pre_speech_frames.pop(0)
            if rms > VAD_ENERGY_THRESHOLD:
                is_speaking = True
                record_start = now
                silence_start = 0.0
                speech_frames.extend(pre_speech_frames)
                pre_speech_frames.clear()
                print(f"  🔴 Speech detected (energy={rms:.4f}, threshold={VAD_ENERGY_THRESHOLD}), recording...")
        else:
            speech_frames.append(chunk)
            if rms > VAD_ENERGY_THRESHOLD:
                silence_start = 0.0
            else:
                if silence_start == 0.0:
                    silence_start = now
                elif now - silence_start > VAD_SILENCE_TIMEOUT:
                    print(f"  ⏸ Silence detected for {VAD_SILENCE_TIMEOUT:.1f}s, recording ended")
                    stop_flag.set()
            if now - record_start > VAD_MAX_DURATION:
                print(f"  ⏱ Max recording duration {VAD_MAX_DURATION:.1f}s reached, ending")
                stop_flag.set()

    print(f"  🎙 Waiting for speech (threshold={VAD_ENERGY_THRESHOLD}, timeout={VAD_SILENCE_TIMEOUT:.1f}s)")
    if DEBUG_MODE:
        print(f"  🔍 Debug mode enabled, audio will be saved to {DEBUG_DIR}")
    print(f"  💡 If recognition fails, try: VAD_ENERGY_THRESHOLD=0.01 python voice_loop.py")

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
        start_wait = time.monotonic()
        last_prompt = start_wait
        while not stop_flag.is_set():
            time.sleep(0.1)
            now = time.monotonic()
            if not is_speaking and speech_wait_timeout is not None:
                if now - start_wait >= speech_wait_timeout:
                    print(f"  ⏱ No follow-up speech for {speech_wait_timeout:.1f}s")
                    break
            if not is_speaking and now - last_prompt > 30:
                print("  ⏳ Still waiting for speech...")
                last_prompt = now

    if not speech_frames:
        print("  ⚠️ No speech detected")
        return b"", SAMPLE_RATE

    audio = np.concatenate(speech_frames, axis=0).flatten()
    duration = len(audio) / SAMPLE_RATE
    print(f"  ✅ Recording complete ({duration:.1f}s)")

    # Downsample to what Whisper wants and drop the rumble, then WAV bytes
    audio, upload_rate = prepare_for_upload(audio, SAMPLE_RATE, UPLOAD_RATE, HIGHPASS_HZ)
    wav_bytes = _numpy_to_wav(audio, upload_rate)
    return wav_bytes, upload_rate


def _numpy_to_wav(audio, sample_rate) -> bytes:
    """numpy float32 array → WAV bytes, with adaptive gain applied."""
    import io
    import numpy as np

    # Calculate audio amplitude
    rms = float(np.sqrt(np.mean(audio ** 2)))
    peak = float(np.abs(audio).max())

    # Adaptive gain: automatically increase if volume is too low
    gain = 1.0
    if rms > 0:
        # Target RMS = 0.1 (relative to [-1, 1] range)
        target_rms = 0.1
        gain = target_rms / (rms + 1e-8)
        gain = min(gain, 10.0)  # Limit max gain to 10x
        audio = audio * gain

    # Normalize to [-1, 1]
    peak_norm = float(np.abs(audio).max())
    if peak_norm > 1.0:
        audio = audio / peak_norm

    # Convert to int16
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
    print(f"  📊 Audio processing: RMS={rms:.4f} → gain x{gain:.1f}, Peak={peak_norm:.3f}, duration={len(audio_int16)/sample_rate:.2f}s")

    # Debug mode: save audio
    if DEBUG_MODE:
        os.makedirs(DEBUG_DIR, exist_ok=True)
        import time as time_module
        timestamp = int(time_module.time() * 1000) % 100000
        debug_path = f"{DEBUG_DIR}/audio_{timestamp}.wav"
        with open(debug_path, "wb") as f:
            f.write(result)
        print(f"  💾 Audio saved to {debug_path}")

    return result


def transcribe(wav_bytes: bytes, sample_rate: int = SAMPLE_RATE) -> dict:
    """Send audio to PC server for recognition.

    Returns ``{"text", "language", "rejected"}``; ``text`` is empty when the PC
    dropped the clip and ``rejected`` says why ("no_speech" / "low_confidence").
    An empty dict means the request itself failed, which is not the user's fault.
    """
    audio_b64 = base64.b64encode(wav_bytes).decode("utf-8")
    try:
        print(f"  📤 Uploading {len(audio_b64)/1024:.1f}KB audio to {TRANSCRIBE_URL}")
        resp = requests.post(
            TRANSCRIBE_URL,
            json={"audio": audio_b64, "sample_rate": sample_rate},
            headers=get_secret_headers(),
            timeout=30,
        )
        if resp.status_code == 200:
            result = resp.json()
            text = result.get("text") or ""
            rejected = result.get("rejected") or ""
            if not text:
                print(f"  ⚠️ STT returned empty ({rejected or 'no reason given'}): full response={result}")
            else:
                print(f"  ✅ STT recognized: {text}")
            return {
                "text": text,
                # "" when detection failed; the caller keeps the last language.
                "language": normalize_language(result.get("language")),
                "rejected": rejected,
            }
        if resp.status_code == 423:
            print("  ⏳ Robot is busy running a sequence; voice input skipped")
            return {"text": "", "language": "", "rejected": "sequence_active"}
        print(f"  ❌ STT error HTTP {resp.status_code}: {resp.text[:100]}")
        return {}
    except requests.RequestException as e:
        print(f"  ❌ STT request failed: {e}")
        return {}


def chat(text: str, language: str = "") -> dict:
    """Send text to the PC LLM and return reply, dialogue state and voice hints.

    ``language`` is what the recogniser heard, so the LLM answers in it; the
    reply carries its own language back, which decides the speaking voice.
    """
    try:
        resp = requests.post(
            VOICE_URL,
            json={"text": text, "language": language},
            headers=get_secret_headers(),
            timeout=60,
        )
        if resp.status_code == 200:
            data = resp.json()
            # Prefer speak_text (what LLM wants to say), avoid duplication with tool result
            speak_text = data.get("speak_text", "")
            if not speak_text and data.get('action', {}).get('tool') != 'execute_sequence':
                speak_text = data.get("action", {}).get("result", "")
            tts = data.get("tts") or {}
            _last_tts.clear()
            _last_tts.update(tts)
            return {
                "reply": speak_text,
                "dialogue_ended": bool(data.get("dialogue_ended", True)),
                "tts": tts,
                # Older PC builds send neither field: read the reply instead.
                "language": normalize_language(data.get("language")) or text_language(speak_text),
                "voice_key": str(data.get("voice_key") or ""),
            }
        if resp.status_code == 202:
            print("  ⏳ Input queued; the robot will respond after its current sequence")
            return {"reply": "", "dialogue_ended": True}
        if resp.status_code == 423:
            print("  ⏳ Robot is busy running a sequence; chat skipped")
            return {"reply": "", "dialogue_ended": True}
        print(f"  ❌ Chat error HTTP {resp.status_code}: {resp.text[:100]}")
        return {}
    except requests.RequestException as e:
        print(f"  ❌ Chat request failed: {e}")
        return {}


def speak(text: str, tts: "dict | None" = None, language: str | None = None,
          voice_key: str = "") -> bool:
    """Call Pi local /speak endpoint to play voice. Pause recording during playback to prevent echo.

    ``tts`` carries the console's voice/rate preference (from the /voice reply);
    when omitted the last received preference is reused.  ``language`` picks the
    profile voice that can pronounce the text (inferred from it when omitted),
    and ``voice_key`` lets the Pi play a pre-rendered clip for that key.
    """
    payload = {
        "text": text,
        "tone": "friendly",
        "language": normalize_language(language) or text_language(text),
    }
    if voice_key:
        payload["voice_key"] = voice_key
    prefs = _last_tts if tts is None else tts
    for key in ("voice", "rate"):
        if prefs.get(key):
            payload[key] = prefs[key]
    _tts_playing.set()  # Pause recording
    try:
        resp = requests.post(
            SPEAK_URL,
            json=payload,
            headers=get_secret_headers(),
            timeout=30,
        )
        return resp.status_code == 200
    except requests.RequestException as e:
        print(f"  ❌ TTS playback failed: {e}")
        return False
    finally:
        time.sleep(0.5)  # Wait for speaker echo to dissipate
        _tts_playing.clear()  # Resume recording


def main():
    if not PC_BASE_URL:
        print("  ❌ PC_BASE_URL is required.")
        print("  Add PC_BASE_URL=http://<pc-ip>:8001 to the repository-root .env file.")
        sys.exit(2)

    print("=" * 50)
    print("  🎙 Desktop Pet — Pi Voice Interaction")
    print(f"  PC server:  {PC_BASE_URL}")
    print(f"  Pi TTS:     {SPEAK_URL}")
    print("=" * 50)
    print(f"  📋 Current parameters:")
    print(f"    VAD_ENERGY_THRESHOLD={VAD_ENERGY_THRESHOLD} (lower = more sensitive)")
    print(f"    VAD_SILENCE_TIMEOUT={VAD_SILENCE_TIMEOUT}s (silence timeout)")
    print(f"    VAD_PRE_SPEECH_BUFFER={VAD_PRE_SPEECH_BUFFER}s")
    print(f"    VOICE_SAMPLE_RATE={SAMPLE_RATE}Hz → upload {UPLOAD_RATE or SAMPLE_RATE}Hz, high-pass {HIGHPASS_HZ:.0f}Hz")
    print(f"    VOICE_WAKE_PREFIX={WAKE_PREFIX!r}")
    print(f"    DIALOGUE_IDLE_TIMEOUT={DIALOGUE_IDLE_TIMEOUT}s")
    print(f"    DEBUG_MODE={'ON' if DEBUG_MODE else 'OFF'}")
    print("=" * 50)

    # Check connectivity, but don't exit on a single timeout
    wait_for_service(f"{PC_BASE_URL}/", "PC Server")
    threading.Thread(target=_watch_playback, daemon=True, name='playback-monitor').start()
    print("  ℹ️ Pi TTS is only used for playback, does not block voice detection; if not started, playback will auto-fail and skip.")

    print("-" * 50)

    dialogue_active = False
    # The language of the last thing the user said: what the canned phrases are
    # spoken in until the recogniser reports something else.
    last_language = "en"

    while True:
        try:
            # Dormant mode listens for the wake prefix.  An active dialogue
            # accepts follow-ups for a bounded time without requiring it again.
            wait_timeout = DIALOGUE_IDLE_TIMEOUT if dialogue_active else None
            wav_bytes, upload_rate = record_with_vad(speech_wait_timeout=wait_timeout)
            if not wav_bytes:
                if dialogue_active:
                    dialogue_active = False
                    print(f"  🔒 Dialogue closed after {DIALOGUE_IDLE_TIMEOUT:.1f}s of silence; say {WAKE_PREFIX!r} again")
                continue

            # 2. Recognize
            print(f"  ⏳ Recognizing (uploading {len(wav_bytes)/1024:.1f}KB audio)...")
            heard = transcribe(wav_bytes, upload_rate)
            last_language = heard.get("language") or last_language
            text = heard.get("text", "")
            if not text:
                rejected = heard.get("rejected", "")
                print(f"  ⚠️ No content recognized ({rejected or 'no reply from the PC'})")
                # Somebody spoke but Whisper was unsure: worth asking again.
                # Silence and noise stay silent, so the pet is not chatty.
                if dialogue_active and rejected == "low_confidence":
                    speak(phrase("not_caught", last_language), language=last_language)
                continue

            if not dialogue_active:
                awakened, command = split_wake_prefix(text)
                if not awakened:
                    print(f"  💤 Ignored; say {WAKE_PREFIX!r} first: {text}")
                    continue
                dialogue_active = True
                if not command:
                    print("  ✅ Wake prefix detected; dialogue opened")
                    speak(phrase("wake_ack", last_language), language=last_language)
                    continue
                text = command
            else:
                # Repeating the name during a session is harmless.
                awakened, command = split_wake_prefix(text)
                if awakened:
                    if not command:
                        speak(phrase("wake_ack", last_language), language=last_language)
                        continue
                    text = command

            print(f"  🗣 User: {text}")

            # 3. LLM decision
            print("  ⏳ Thinking...")
            result = chat(text, last_language)
            if not result:
                print("  ⚠️ LLM no reply")
                speak(phrase("not_understood", last_language), language=last_language)
                dialogue_active = False
                continue
            reply = str(result.get("reply", ""))
            print(f"  💬 {WAKE_PREFIX}: {reply}")

            # 4. Play (in the reply's own language, with the console's
            # voice/rate and the pre-rendered clip key, if any)
            if reply:
                speak(reply, result["tts"], result["language"], result["voice_key"])

            dialogue_active = not bool(result.get("dialogue_ended", True))
            if dialogue_active:
                print(f"  🔓 Dialogue continues; listening for {DIALOGUE_IDLE_TIMEOUT:.1f}s")
            else:
                print(f"  🔒 Dialogue ended; say {WAKE_PREFIX!r} to start again")

        except KeyboardInterrupt:
            print("\n👋 Exiting voice mode")
            break
        except Exception as e:
            print(f"  ❌ Exception: {e}")
            speak(phrase("error", last_language), language=last_language)
            continue


if __name__ == "__main__":
    main()
