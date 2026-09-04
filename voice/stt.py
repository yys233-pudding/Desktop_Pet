"""
voice/stt.py
============
Speech-to-Text (STT) module using OpenAI Whisper local inference.

Supports two recording modes:
    1. Manual mode: press Enter to start/stop
    2. VAD auto mode: detects speech automatically, stops on silence timeout

Usage:
    from voice.stt import record_and_transcribe

    # Manual mode (press Enter to control)
    text = record_and_transcribe()

    # VAD auto mode (speaking auto-records, pausing auto-stops)
    text = record_and_transcribe(mode="vad")

    # Fixed duration mode
    text = record_and_transcribe(duration=5.0)

Dependencies:
    pip install openai-whisper sounddevice soundfile numpy
    # First run will auto-download Whisper model (small ~460MB)
"""

from __future__ import annotations

import difflib
import os
import logging
import re
import tempfile
import threading
import time
import numpy as np

from voice.dialogue import wake_name

logger = logging.getLogger(__name__)

# Whisper model size (adjustable via environment variable)
# tiny=39MB fastest | base=140MB recommended | small=460MB more accurate
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")

# Language policy.
#   "en" / "zh"  force one language
#   "auto"       detect the language of each utterance, but only among
#                STT_LANGUAGES, so a one-second clip can never be mis-detected
#                as some unrelated language and come back as garbage.
STT_LANGUAGE = os.getenv("STT_LANGUAGE", "en").strip().lower() or "en"
STT_LANGUAGES = tuple(
    code.strip().lower()
    for code in os.getenv("STT_LANGUAGES", "en,zh").split(",")
    if code.strip()
) or ("en", "zh")

# Beam-search width. 5 is what the whisper CLI uses by default and is clearly
# more accurate than greedy decoding on short far-field commands; 0/1 = greedy.
STT_BEAM_SIZE = max(0, int(os.getenv("STT_BEAM_SIZE", "5") or 0))

# An explicit STT_INITIAL_PROMPT always wins; otherwise a short prompt in the
# language being decoded biases Whisper toward the pet's name.  The default is
# rebuilt from the live wake name on every call, so renaming the pet in the web
# console reaches Whisper without a restart.  STT_INITIAL_PROMPT stays a
# module-level attribute because tests reference it via monkeypatch.setattr.
_STT_INITIAL_PROMPT_OVERRIDE = os.getenv("STT_INITIAL_PROMPT", "").strip()


def _default_prompt(language: str | None) -> str:
    """Per-language default prompt, rebuilt from the live wake name(s)."""
    en_name = wake_name("en")
    zh_name = wake_name("zh")
    if language == "zh":
        # Both spellings when the pet has a Chinese alias, so Whisper keeps the
        # name intact whichever script it writes.  Plain commas only: Whisper
        # copies the prompt's punctuation into its output.
        if zh_name != en_name:
            return f"桌面宠物的名字是{zh_name}，也叫 {en_name}。"
        return f"桌面宠物的名字是{zh_name}。"
    return f"The desktop pet's name is {en_name}."


_DEFAULT_PROMPT_AT_LOAD = _default_prompt("en")
STT_INITIAL_PROMPT = _STT_INITIAL_PROMPT_OVERRIDE or _DEFAULT_PROMPT_AT_LOAD

# ── Confidence gating ───────────────────────────────────────────────────────
# Whisper happily invents text for silence or room noise.  A clip is dropped
# when it is probably not speech at all, or when the decoder was unsure.
# no_speech_prob above this is "nobody spoke".
STT_NO_SPEECH_THRESHOLD = float(os.getenv("STT_NO_SPEECH_THRESHOLD", "0.6"))
# Mean per-token log probability below this is a guess, not a transcription.
STT_LOGPROB_THRESHOLD = float(os.getenv("STT_LOGPROB_THRESHOLD", "-1.0"))
# gzip compression ratio above this means repeated text ("thank you thank you...").
STT_COMPRESSION_RATIO_THRESHOLD = float(os.getenv("STT_COMPRESSION_RATIO_THRESHOLD", "2.4"))

# ── VAD Configuration (fine-tunable via environment variables) ──────────────
# Volume threshold: above this value is considered "speaking" (RMS energy value, float32 range 0~1)
VAD_ENERGY_THRESHOLD = float(os.getenv("VAD_ENERGY_THRESHOLD", "0.02"))
# Silence timeout: how many seconds of continuous silence before auto-stopping recording
VAD_SILENCE_TIMEOUT = float(os.getenv("VAD_SILENCE_TIMEOUT", "1.5"))
# Pre-speech buffer: how many seconds of buffer to keep before speech detection (avoid cutting off beginning)
VAD_PRE_SPEECH_BUFFER = float(os.getenv("VAD_PRE_SPEECH_BUFFER", "0.5"))
# Max recording duration: prevent infinite recording (seconds)
VAD_MAX_DURATION = float(os.getenv("VAD_MAX_DURATION", "30.0"))

_whisper_model = None   # Lazy loaded, model loaded on first call


def _pick_language(probs: dict, allowed=None) -> str:
    """Return the most probable language among ``allowed`` (never outside it)."""
    allowed = tuple(allowed or STT_LANGUAGES)
    scores = {code: float(probs.get(code, 0.0)) for code in allowed}
    return max(scores, key=scores.get)


def detect_language(model, audio_path: str, allowed=None) -> str:
    """Whisper language detection restricted to the allowed language codes."""
    import whisper

    audio = whisper.pad_or_trim(whisper.load_audio(audio_path))
    n_mels = getattr(getattr(model, "dims", None), "n_mels", 80)
    mel = whisper.log_mel_spectrogram(audio, n_mels=n_mels).to(model.device)
    _, probs = model.detect_language(mel)
    return _pick_language(probs, allowed)


def resolve_language(model, audio_path: str, requested: str | None = None) -> str | None:
    """Turn the configured policy into a concrete language code for one clip.

    Returns None only if detection itself failed, in which case Whisper's own
    unrestricted detection is the fallback.
    """
    requested = (requested if requested is not None else STT_LANGUAGE).strip().lower()
    if requested not in ("", "auto"):
        return requested
    try:
        return detect_language(model, audio_path)
    except Exception as exc:  # noqa: BLE001 - detection must never break STT
        logger.warning("[STT] language detection failed (%s); letting Whisper decide", exc)
        return None


def initial_prompt_for(language: str | None) -> str:
    """The initial prompt for one clip: explicit value, else per-language default.

    Priority:
    1. ``STT_INITIAL_PROMPT`` env var (highest — captured once at boot).
    2. Anything monkey-patched onto ``STT_INITIAL_PROMPT`` after import
       (used by tests to inject a controlled value).
    3. The per-language default rebuilt from the live wake name, so persona
       changes from the web console propagate to Whisper on the next call.
    """
    if _STT_INITIAL_PROMPT_OVERRIDE:
        return _STT_INITIAL_PROMPT_OVERRIDE
    if STT_INITIAL_PROMPT and STT_INITIAL_PROMPT != _DEFAULT_PROMPT_AT_LOAD:
        return STT_INITIAL_PROMPT
    return _default_prompt(language)


def transcribe_options(language: str | None) -> dict:
    """Decoding options shared by the PC-side STT and the /transcribe endpoint."""
    options = {
        "language": language,
        "fp16": False,
        "condition_on_previous_text": False,
    }
    if STT_BEAM_SIZE > 1:
        options["beam_size"] = STT_BEAM_SIZE
    prompt = initial_prompt_for(language)
    if prompt:
        options["initial_prompt"] = prompt
    return options


def assess_result(result: dict) -> dict:
    """Score one Whisper result and decide whether it may reach the LLM.

    Pure (no model, no I/O).  Segment values are weighted by segment duration so
    a long confident sentence is not dropped because of one short noisy segment.
    ``rejected`` is ``None``, ``"no_speech"`` or ``"low_confidence"``.
    """
    segments = result.get("segments") or []
    text = (result.get("text") or "").strip()

    no_speech_prob, avg_logprob, compression_ratio = 1.0, float("-inf"), 1.0
    if segments:
        weights = [
            max(float(seg.get("end", 0.0)) - float(seg.get("start", 0.0)), 1e-3)
            for seg in segments
        ]
        total = sum(weights)
        no_speech_prob = sum(
            w * float(seg.get("no_speech_prob", 0.0)) for w, seg in zip(weights, segments)
        ) / total
        avg_logprob = sum(
            w * float(seg.get("avg_logprob", 0.0)) for w, seg in zip(weights, segments)
        ) / total
        compression_ratio = max(float(seg.get("compression_ratio", 1.0)) for seg in segments)

    rejected = None
    if not text or no_speech_prob > STT_NO_SPEECH_THRESHOLD:
        rejected = "no_speech"
    elif (avg_logprob < STT_LOGPROB_THRESHOLD
            or compression_ratio > STT_COMPRESSION_RATIO_THRESHOLD):
        rejected = "low_confidence"

    return {
        "no_speech_prob": round(no_speech_prob, 3),
        # -inf is not valid JSON; -99.0 says "no segment scored this clip".
        "avg_logprob": -99.0 if avg_logprob == float("-inf") else round(avg_logprob, 3),
        "compression_ratio": round(compression_ratio, 3),
        "rejected": rejected,
    }


_COMPARE_STRIP_RE = re.compile(r"[\W_]+", re.UNICODE)


def _comparable(text: str) -> str:
    """Lower-case letters, digits and ideographs only, for fuzzy comparisons."""
    return _COMPARE_STRIP_RE.sub("", (text or "").lower())


def echoes_prompt(text: str, prompt: str) -> bool:
    """True when the transcript is the initial prompt read back (once or repeated).

    Whisper's best-known hallucination: given silence or faint noise it recites
    the prompt it was primed with, and does so with a no_speech_prob that can
    stay under the threshold.  A genuine short utterance such as the pet's name
    is only a small part of the prompt and is not treated as an echo.
    """
    transcript, primed = _comparable(text), _comparable(prompt)
    if not transcript or not primed:
        return False
    if primed in transcript:
        return True
    return difflib.SequenceMatcher(None, transcript, primed).ratio() >= 0.8


def transcribe_file(model, audio_path: str, requested: str | None = None) -> dict:
    """Transcribe one audio file: the single path used by every caller.

    Returns ``{"text", "raw_text", "language", "confidence", "rejected"}``.
    ``text`` is empty when the clip was rejected (``raw_text`` keeps what Whisper
    wrote, for logs and the check script).
    """
    language = resolve_language(model, audio_path, requested)
    options = transcribe_options(language)
    result = model.transcribe(audio_path, **options)
    text = (result.get("text") or "").strip()
    detected = result.get("language") or language

    confidence = assess_result(result)
    rejected = confidence.pop("rejected")
    if rejected is None and echoes_prompt(text, options.get("initial_prompt", "")):
        rejected = "no_speech"   # the prompt read back = nobody spoke
    logger.info("[STT] Recognition result (%s, rejected=%s): %s",
                detected, rejected or "no", text)
    return {
        "text": "" if rejected else text,
        "raw_text": text,
        "language": detected,
        "confidence": confidence,
        "rejected": rejected,
    }


def _load_model():
    """Lazy load Whisper model (loaded only once)"""
    global _whisper_model
    if _whisper_model is None:
        print(f"  🔄 Loading Whisper {WHISPER_MODEL} model (first time takes a moment)...")
        try:
            import whisper
            _whisper_model = whisper.load_model(WHISPER_MODEL)
            print(f"  ✅ Whisper {WHISPER_MODEL} loaded")
        except ImportError:
            raise ImportError("Please install openai-whisper: pip install openai-whisper")
    return _whisper_model


def _compute_rms(audio_chunk: np.ndarray) -> float:
    """
    Calculate the RMS (Root Mean Square) energy of an audio chunk.

    RMS is the standard method for measuring audio signal loudness. Higher values mean louder sound.
    RMS of float32 audio data is typically between 0.0 and 1.0.
    """
    if len(audio_chunk) == 0:
        return 0.0
    return float(np.sqrt(np.mean(audio_chunk ** 2)))


def record_audio(duration: float = 5.0, sample_rate: int = 16000) -> np.ndarray:
    """
    Record audio for a fixed duration.

    Parameters:
        duration: Recording duration in seconds
        sample_rate: Sample rate (Whisper needs 16000Hz)

    Returns:
        np.ndarray: Audio data
    """
    try:
        import sounddevice as sd
    except ImportError:
        raise ImportError("Please install sounddevice: pip install sounddevice")

    print(f"  🎙  Recording ({duration}s)...")
    audio = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
    )
    sd.wait()  # Wait for recording to finish
    print("  ✅ Recording complete")
    return audio.flatten()


def record_until_enter(sample_rate: int = 16000) -> np.ndarray:
    """
    Press Enter to start recording, press Enter again to stop (unlimited duration).

    Returns:
        np.ndarray: Audio data
    """
    try:
        import sounddevice as sd
    except ImportError:
        raise ImportError("Please install sounddevice: pip install sounddevice")

    print("  🎙  Press Enter to start recording...")
    input()

    frames = []
    stop_flag = threading.Event()

    def callback(indata, frame_count, time_info, status):
        if not stop_flag.is_set():
            frames.append(indata.copy())

    print("  🔴 Recording... Press Enter to stop")
    with sd.InputStream(samplerate=sample_rate, channels=1,
                        dtype="float32", callback=callback):
        input()  # Wait for second Enter
        stop_flag.set()

    print("  ✅ Recording stopped")
    if not frames:
        return np.array([], dtype="float32")
    return np.concatenate(frames, axis=0).flatten()


def record_with_vad(
    sample_rate: int = 16000,
    energy_threshold: float = VAD_ENERGY_THRESHOLD,
    silence_timeout: float = VAD_SILENCE_TIMEOUT,
    pre_speech_buffer: float = VAD_PRE_SPEECH_BUFFER,
    max_duration: float = VAD_MAX_DURATION,
    speech_wait_timeout: float | None = None,
) -> np.ndarray:
    """
    Automatic recording based on VAD (Voice Activity Detection).

    How it works:
    1. Continuously monitors microphone input
    2. When the volume exceeds the threshold (energy_threshold), the user is considered to have started speaking
    3. When the volume stays below the threshold for longer than silence_timeout seconds, the user is considered to have finished speaking
    4. Automatically stops recording and returns audio data

    Parameters:
        sample_rate: Sample rate (Whisper needs 16000Hz)
        energy_threshold: Volume threshold, RMS energy above this value is considered "has speech"
        silence_timeout: Silence timeout (seconds), auto-stop after this duration of continuous silence
        pre_speech_buffer: Pre-speech buffer (seconds), keep audio before speech starts
        max_duration: Max recording duration (seconds), prevent infinite recording
        speech_wait_timeout: Return empty if speech does not begin within this many seconds

    Returns:
        np.ndarray: Audio data (float32, 16kHz)
    """
    try:
        import sounddevice as sd
    except ImportError:
        raise ImportError("Please install sounddevice: pip install sounddevice")

    # Frame duration (100ms per frame, balancing real-time and computation cost)
    frame_duration = 0.1  # seconds
    frame_size = int(sample_rate * frame_duration)

    # Pre-speech buffer: keep last N frames to avoid cutting off speech beginning
    buffer_frames = int(pre_speech_buffer / frame_duration)
    ring_buffer: list[np.ndarray] = []

    # Recording state
    speech_frames: list[np.ndarray] = []
    is_speaking = False
    silence_start_time = 0.0
    record_start_time = 0.0

    stop_flag = threading.Event()

    def callback(indata, frame_count, time_info, status):
        nonlocal is_speaking, silence_start_time, record_start_time

        if stop_flag.is_set():
            return

        chunk = indata[:, 0].copy()  # Take mono channel
        rms = _compute_rms(chunk)
        current_time = time.time()

        if not is_speaking:
            # Waiting for speech to start: maintain ring buffer
            ring_buffer.append(chunk)
            if len(ring_buffer) > buffer_frames:
                ring_buffer.pop(0)

            if rms > energy_threshold:
                # Speech detected!
                is_speaking = True
                record_start_time = current_time
                silence_start_time = 0.0
                # Add pre-speech buffer audio
                speech_frames.extend(ring_buffer)
                ring_buffer.clear()
                print("  🔴 Speech detected, recording...")
                logger.info("[VAD] Speech start detected (RMS=%.4f > %.4f)", rms, energy_threshold)
        else:
            # Recording: collect audio
            speech_frames.append(chunk)

            if rms > energy_threshold:
                # Still speaking, reset silence timer
                silence_start_time = 0.0
            else:
                # Silent
                if silence_start_time == 0.0:
                    silence_start_time = current_time
                elif current_time - silence_start_time > silence_timeout:
                    # Silence timeout, stop recording
                    logger.info("[VAD] Silence timeout (%.1fs), stopping recording", silence_timeout)
                    stop_flag.set()

            # Check max recording duration
            if current_time - record_start_time > max_duration:
                logger.info("[VAD] Max recording duration reached (%.0fs), stopping recording", max_duration)
                stop_flag.set()

    print(f"  🎙  Waiting for speech... (threshold={energy_threshold}, timeout={silence_timeout}s)")

    with sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        blocksize=frame_size,
        callback=callback,
    ):
        # Wait for VAD to complete or timeout
        timeout_for_start = max_duration + 60  # Timeout for waiting to start speaking
        start_wait = time.monotonic()
        last_prompt = start_wait

        while not stop_flag.is_set():
            time.sleep(0.1)
            now = time.monotonic()
            elapsed = now - start_wait
            if not is_speaking and speech_wait_timeout is not None and elapsed >= speech_wait_timeout:
                logger.info("[VAD] Speech wait timeout (%.1fs)", speech_wait_timeout)
                break
            if not is_speaking and now - last_prompt > 10.0:
                last_prompt = now
                print("  ⏳ Still waiting for speech...")

            if elapsed > timeout_for_start:
                logger.warning("[VAD] Speech wait timeout")
                break

    if not speech_frames:
        print("  ⚠️  No speech detected")
        return np.array([], dtype="float32")

    duration_recorded = len(speech_frames) * frame_duration
    print(f"  ✅ Recording complete ({duration_recorded:.1f}s)")
    return np.concatenate(speech_frames, axis=0).flatten()


def transcribe(audio: np.ndarray, sample_rate: int = 16000,
               language: str | None = None) -> str:
    """
    Convert audio to text using Whisper.

    Parameters:
        audio: Audio data (float32 numpy array)
        sample_rate: Sample rate
        language: "en" / "zh" force a language; "auto" detects it among
                  STT_LANGUAGES; None (default) reads STT_LANGUAGE when called

    Returns:
        str: Recognized text ("" when the clip was rejected as noise)
    """
    if len(audio) == 0:
        return ""

    model = _load_model()

    # Save as temporary WAV file (Whisper accepts file paths)
    try:
        import soundfile as sf
    except ImportError:
        raise ImportError("Please install soundfile: pip install soundfile")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        tmp_path = f.name

    try:
        sf.write(tmp_path, audio, sample_rate)
        # Route through transcribe_file so every clip gets the language policy,
        # confidence gating and the prompt-echo guard.
        return transcribe_file(model, tmp_path, language)["text"]
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def record_and_transcribe(
    duration: float | None = None,
    language: str | None = None,
    mode: str = "manual",
    speech_wait_timeout: float | None = None,
) -> str:
    """
    One-click record + transcribe.

    Parameters:
        duration: Recording duration in seconds. Only used when mode="fixed"
        language: Language code; None (default) reads STT_LANGUAGE when called
        mode: Recording mode
            - "manual" (default): press Enter to start/stop
            - "vad": auto-detect speech start/end (recommended)
            - "fixed": fixed duration recording (requires duration)

    Returns:
        str: Recognized text, returns "" on recognition failure
    """
    try:
        if mode == "fixed" and duration is not None:
            audio = record_audio(duration=duration)
        elif mode == "vad":
            audio = record_with_vad(speech_wait_timeout=speech_wait_timeout)
        else:
            # Default manual mode
            if duration is not None:
                audio = record_audio(duration=duration)
            else:
                audio = record_until_enter()

        if len(audio) == 0:
            return ""

        print("  ⏳ Recognizing...")
        text = transcribe(audio, language=language)
        print(f"  💬 Recognition result: 「{text}」")
        return text

    except Exception as e:
        logger.error("[STT] Recording or recognition failed: %s", e)
        print(f"  ❌ STT failed: {e}")
        return ""


# ── Standalone Test Entry ───────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "vad"

    print(f"=== Whisper STT Test (mode: {mode}) ===")
    if mode == "vad":
        print("  Speaking auto-records, pausing auto-stops")
    elif mode == "manual":
        print("  Press Enter to start/stop")

    text = record_and_transcribe(mode=mode)
    if text:
        print(f"\nFinal recognized text: {text}")
    else:
        print("\nNo content recognized")
