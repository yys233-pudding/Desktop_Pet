"""
voice/tts.py
============
Text-to-Speech (TTS) module.

Prefers edge-tts (Microsoft Azure cloud synthesis, good quality).
Automatically falls back to pyttsx3 (local offline synthesis) when no network is available.

The language of the notice is read off the text itself, so a Chinese sentence is
spoken by the profile's Chinese voice instead of an English one.

Usage:
    from voice.tts import speak
    speak("Hello, I'm your desktop pet!")
    speak("Take a break", tone="warning")

Dependencies:
    pip install edge-tts pyttsx3
"""

import asyncio
import logging
import os
import tempfile

logger = logging.getLogger(__name__)

# ── Voice Configuration ─────────────────────────────────────────────────────
# The neural voice and per-tone rate/volume/pitch come from the active
# TTS_PROFILE (voice/profiles.py) — the same recipe the Pi uses — so the PC-side
# fallback notices sound like the robot.
from voice.dialogue import text_language
from voice.profiles import active_profile, edge_params


def edge_kwargs(tone: str = "normal", language: str = "en") -> dict:
    """edge-tts parameters for a PC-side notice: the active profile's voice and pacing.

    ``language`` ("en" / "zh") picks the profile's voice for that language.
    """
    return edge_params(active_profile(), tone, language=language)


# ── edge-tts Async Implementation ───────────────────────────────────────────

async def _speak_edge_async(text: str, tone: str = "normal", language: str = "") -> None:
    """Synthesize and play speech with edge-tts (async).

    ``language`` defaults to the language of *text*, so callers never have to
    think about it.
    """
    try:
        import edge_tts
        import subprocess
    except ImportError:
        raise ImportError("Please install edge-tts: pip install edge-tts")

    communicate = edge_tts.Communicate(text=text, **edge_kwargs(tone, language or text_language(text)))

    # Save to temp file then play (more stable than streaming)
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        tmp_path = f.name

    try:
        await communicate.save(tmp_path)
        # Cross-platform playback: macOS uses afplay, Windows uses start, Linux uses mpg123/ffplay
        import platform
        system = platform.system()
        if system == "Darwin":
            subprocess.run(["afplay", tmp_path], check=True, capture_output=True)
        elif system == "Windows":
            os.startfile(tmp_path)
        else:
            # Linux: prefer mpg123, fall back to ffplay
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
                logger.warning("[TTS] No audio player found (mpg123/ffplay), skipping playback")
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# ── pyttsx3 Local Fallback Implementation ───────────────────────────────────

def _speak_pyttsx3(text: str, tone: str = "normal") -> None:
    """Synthesize and play speech with pyttsx3 (sync, offline)"""
    try:
        import pyttsx3
    except ImportError:
        raise ImportError("Please install pyttsx3: pip install pyttsx3")

    engine = pyttsx3.init()

    # tone → speed mapping (pyttsx3 default is about 200 wpm)
    rate_map = {"normal": 180, "friendly": 160, "warning": 210}
    engine.setProperty("rate", rate_map.get(tone, 180))
    engine.setProperty("volume", 1.0)

    engine.say(text)
    engine.runAndWait()
    engine.stop()


# ── Public Interface ────────────────────────────────────────────────────────

def speak(text: str, tone: str = "normal") -> None:
    """
    Make the robot speak.

    Parameters:
        text (str): What to say
        tone (str): Tone of voice — normal | friendly | warning

    Prefers edge-tts (needs network); falls back to pyttsx3 (local offline) on failure.
    If both are unavailable, prints text and logs a warning.
    The voice follows the language of *text* (see voice/profiles.py).
    """
    if not text:
        return

    language = text_language(text)
    logger.info("[TTS] Speaking [%s/%s]: %s", tone, language, text)
    print(f"  🔊 TTS [{tone}]: 「{text}」")

    # Try edge-tts
    try:
        import edge_tts  # noqa: F401 (just checking if installed)
        # If currently in an async context, use asyncio.create_task or direct await
        # Here we wrap async call in sync way
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # Scenarios with existing event loop like FastAPI: run in thread pool
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as pool:
                    future = pool.submit(
                        asyncio.run, _speak_edge_async(text, tone, language)
                    )
                    future.result(timeout=15)
            else:
                loop.run_until_complete(_speak_edge_async(text, tone, language))
        except RuntimeError:
            asyncio.run(_speak_edge_async(text, tone, language))
        return

    except ImportError:
        logger.debug("[TTS] edge-tts not installed, falling back to pyttsx3")
    except Exception as e:
        logger.warning("[TTS] edge-tts failed (%s), falling back to pyttsx3", e)

    # Fall back to pyttsx3
    try:
        _speak_pyttsx3(text, tone)
        return
    except ImportError:
        logger.debug("[TTS] pyttsx3 not installed")
    except Exception as e:
        logger.warning("[TTS] pyttsx3 failed: %s", e)

    # Both failed, only print
    logger.warning("[TTS] No TTS engine available, only printing text")
