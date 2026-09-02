"""TTS voice profiles — one recipe per character voice.

A profile bundles everything that makes the pet sound like itself:

* the edge-tts neural voice and the per-tone rate / volume / pitch,
* the sox post-processing chain applied on the Pi,
* the espeak-ng offline-fallback speed and pitch.

The Pi speaker (pi/server.py), the PC-side fallback notices (voice/tts.py) and
the offline clip builder (scripts/build_voice_library.py) all read the same
profile, so live speech and pre-rendered clips sound alike.

Select with ``TTS_PROFILE``:

* ``baymax`` — the default: a calm, slow, warm *sound-alike* of Baymax (a soft
  neural voice, slower pacing, slightly lower pitch, no chorus, light reverb).
  It imitates the character's manner, not a specific actor's voice.
* ``rocky``  — the voice the team used before (pitch-up + chorus "small robot"
  chain); set ``TTS_PROFILE=rocky`` to get it back.

Precedence for the neural voice: an explicit request ``voice`` (console B8)
> ``TTS_VOICE`` environment override > the profile's voice.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class VoiceProfile:
    name: str
    edge_voice: str
    rate: dict            # tone → edge-tts rate, e.g. "-10%"
    volume: dict          # tone → edge-tts volume, e.g. "+5%"
    pitch: dict           # tone → edge-tts pitch, e.g. "-5Hz"
    sox_effects: tuple    # sox effect chain applied to the synthesized WAV
    espeak_rate: dict     # tone → espeak-ng words per minute
    espeak_pitch: int     # espeak-ng -p (0-99, default 50)


PROFILES = {
    "rocky": VoiceProfile(
        name="rocky",
        edge_voice="en-US-GuyNeural",
        rate={"normal": "-8%", "friendly": "-10%", "warning": "+2%"},
        volume={"normal": "+0%", "friendly": "+0%", "warning": "+15%"},
        pitch={"normal": "+0Hz", "friendly": "+0Hz", "warning": "+0Hz"},
        # pitch shift → chorus (chord layering) → reverb → high-frequency clarity → normalize
        sox_effects=(
            "pitch", "150",
            "chorus", "0.5", "0.9", "50", "0.4", "0.25", "2", "-t",
            "60", "0.32", "0.4", "1.3", "-s",
            "reverb", "50",
            "treble", "+2",
            "gain", "-n", "-2",
        ),
        espeak_rate={"normal": 150, "friendly": 130, "warning": 175},
        espeak_pitch=50,
    ),
    "baymax": VoiceProfile(
        name="baymax",
        edge_voice="en-US-AndrewNeural",
        # Baymax speaks slowly even when the message is urgent.  Andrew's natural pace is
        # brisk, so these rates sit well below what a News-style voice would need.
        rate={"normal": "-32%", "friendly": "-30%", "warning": "-24%"},
        volume={"normal": "+0%", "friendly": "+0%", "warning": "+5%"},
        pitch={"normal": "-5Hz", "friendly": "-8Hz", "warning": "+0Hz"},
        # slight pitch drop → soft high-frequency roll-off → warmth → light body resonance → normalize
        sox_effects=(
            "pitch", "-50",
            "lowpass", "4500",
            "bass", "+2",
            "reverb", "15",
            "gain", "-n", "-2",
        ),
        espeak_rate={"normal": 130, "friendly": 115, "warning": 150},
        espeak_pitch=35,
    ),
}

DEFAULT_PROFILE = "baymax"


def active_profile(name: str | None = None) -> VoiceProfile:
    """The profile selected by ``name`` or ``TTS_PROFILE``; unknown names fall back to the default."""
    key = (name if name is not None else os.getenv("TTS_PROFILE", DEFAULT_PROFILE)).strip().lower()
    return PROFILES.get(key, PROFILES[DEFAULT_PROFILE])


def edge_params(profile: VoiceProfile, tone: str = "normal", voice: str = "", rate: str = "") -> dict:
    """Keyword arguments for ``edge_tts.Communicate`` for one utterance.

    ``voice`` / ``rate`` are per-request overrides (the console's B8 settings);
    empty values keep the profile's defaults.
    """
    tone = tone if tone in profile.rate else "normal"
    return {
        "voice": voice or os.getenv("TTS_VOICE", "").strip() or profile.edge_voice,
        "rate": rate or profile.rate[tone],
        "volume": profile.volume.get(tone, "+0%"),
        "pitch": profile.pitch.get(tone, "+0Hz"),
    }


def sox_command(profile: VoiceProfile, src: str, dst: str) -> list:
    """The sox command that turns the raw synthesized WAV into the character voice."""
    return ["sox", src, dst, *profile.sox_effects]


def espeak_command(profile: VoiceProfile, text: str, tone: str = "normal", rate: str = "") -> list:
    """The espeak-ng command for the offline fallback.

    ``rate`` is a signed percentage (already validated by the caller) applied on
    top of the profile's base speed for the tone, e.g. "+10%" on 150 wpm → 165 wpm.
    """
    base = profile.espeak_rate.get(tone, profile.espeak_rate["normal"])
    speed = base
    if rate:
        pct = int(rate[:-1])  # strip the trailing '%'; the sign is preserved
        speed = max(1, round(base * (1 + pct / 100)))
    # -v en-us → English voice · -s → words per minute · -p → pitch (0-99) · -a → volume (0-200)
    return ["espeak-ng", "-v", "en-us", "-s", str(speed), "-p", str(profile.espeak_pitch), "-a", "180", text]
