"""
voice/pet_speaker.py — Pet Voice Output (Hybrid Strategy)
============================================================
Two paths:
  1. play_library(key)  → Play pre-generated library audio on Pi (CosyVoice rocky voice + emotion, instant)
  2. rocky_speak(text)  → Fallback when not in library: real-time generate English with rocky-tts (rocky voice, bypasses CosyVoice, faster)

Architecture: This module runs on PC(Mac), drives Pi playback via SSH/scp (Bluetooth headset).
Dependencies: Mac has passwordless SSH to Pi; Pi has ~/pet_voice/ with library audio; conda 'rocky' environment has rocky-tts installed.
"""
import os
import shlex
import logging
import subprocess
import tempfile

logger = logging.getLogger(__name__)

# ── Configuration (overridable via environment variables) ───────────────────
PI_HOST   = os.getenv("PI_HOST", "pi@10.21.31.23")
CONDA     = os.getenv("CONDA_BIN", "/opt/anaconda3/bin/conda")
ROCKY_DIR = os.path.expanduser(os.getenv("ROCKY_DIR", "~/rocky-tts"))
LIB_DIR   = os.getenv("PI_LIB_DIR", "~/pet_voice")       # Library directory on Pi
SPEED     = os.getenv("ROCKY_SPEED", "1.2")
_PI_ENV   = "export XDG_RUNTIME_DIR=/run/user/$(id -u)"  # Pi PulseAudio needs this

# 12 keys for the pre-generated library (corresponds to ~/pet_voice/manifest.json)
LIBRARY_KEYS = frozenset({
    "welcome", "sit_30", "sit_60", "sit_90",
    "comfort_sad", "comfort_stress", "tired", "eye_care",
    "drink_water", "late_night", "encourage", "happy_hi",
})


def play_library(key: str) -> bool:
    """Play pre-generated library audio on Pi (instant). Returns False if key not in library."""
    if key not in LIBRARY_KEYS:
        logger.warning("[PetSpeaker] Key not in library: %s", key)
        return False
    try:
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", PI_HOST,
             f"{_PI_ENV}; paplay {LIB_DIR}/{key}.wav"],
            capture_output=True, timeout=30,
        )
        if r.returncode == 0:
            logger.info("[PetSpeaker] Playing library audio: %s", key)
            return True
        logger.error("[PetSpeaker] Playback failed %s: %s", key, r.stderr.decode()[-200:])
        return False
    except subprocess.TimeoutExpired:
        logger.error("[PetSpeaker] Playback timeout: %s", key)
        return False


def rocky_speak(text: str) -> bool:
    """Fallback when not in library: real-time generate English with rocky-tts(YourTTS) → send to Pi for playback."""
    # Safe text: truncate + strip whitespace to prevent CLI injection
    text = text.strip()[:500]
    if not text:
        return False
    try:
        local = tempfile.mktemp(suffix=".wav", prefix="rocky_rt_")
        # 1) Generate on Mac with rocky-tts (--raw preserves grammar, -s 1.2 speed)
        #    "--" separator prevents text starting with "-" from being treated as flag
        subprocess.run(
            [CONDA, "run", "-n", "rocky", "python", "rocky_say.py",
             "--raw", "-s", SPEED, "-o", local, "--", text],
            cwd=ROCKY_DIR, capture_output=True, timeout=90,
        )
        if not os.path.exists(local):
            logger.error("[PetSpeaker] Rocky generation failed: %s", text)
            return False
        # 2) Send to Pi (use shlex.quote to prevent path injection)
        safe_local = shlex.quote(local)
        subprocess.run(
            ["scp", "-o", "BatchMode=yes", local, f"{PI_HOST}:/tmp/rocky_rt.wav"],
            capture_output=True, timeout=20,
        )
        # 3) Pi Bluetooth playback
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", PI_HOST,
             f"{_PI_ENV}; paplay /tmp/rocky_rt.wav"],
            capture_output=True, timeout=30,
        )
        logger.info("[PetSpeaker] Rocky real-time playback: %s", text)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        logger.error("[PetSpeaker] Rocky real-time timeout: %s", text)
        return False
    finally:
        # Clean up local temp file
        try:
            if 'local' in dir() and os.path.exists(local):
                os.remove(local)
        except OSError:
            pass


def speak(message: str = None, text: str = None) -> bool:
    """Unified entry: prefer library (message=key), fall back to real-time rocky generation with text if not in library."""
    if message and message in LIBRARY_KEYS:
        return play_library(message)
    if text:
        return rocky_speak(text)
    logger.warning("[PetSpeaker] speak has no valid input (message=%s, text=%s)", message, text)
    return False
