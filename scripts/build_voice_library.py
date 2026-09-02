"""Render the pet's fixed reminder lines once, for the Pi's voice library.

The Pi's ``/speak`` endpoint plays a pre-rendered clip when the request carries a
``voice_key`` whose recorded text matches the text being spoken and the clip was
rendered with the same tone and the active ``TTS_PROFILE``; otherwise it synthesizes
live as before.
Pre-rendered clips remove the edge-tts network round-trip for the 12 ``play_voice``
reminders (and any extra lines you add), which keeps demos snappy and offline-safe.

Run on the PC (edge-tts needs the network; ffmpeg or mpg123 and, optionally, sox):

    python scripts/build_voice_library.py --out build/voices --profile baymax
    scp -r build/voices/* pi@<pi-ip>:~/pet_pi/pi/voices/

Re-run it whenever the sitting thresholds change (the sit_* wording follows the
console settings) or the profile changes — a clip whose text or profile no longer
matches is simply skipped by the Pi, never played with stale wording.

    --extra extra.txt   additional lines, one per line as  key=Text to speak
    --list              print the keys and texts that would be rendered, then exit
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from voice.profiles import PROFILES, VoiceProfile, active_profile, edge_params, sox_command  # noqa: E402

VOICE_KEY_RE = re.compile(r"^[a-z0-9_]{1,32}$")
MANIFEST_NAME = "manifest.json"


def collect_texts(extra_path: str | None = None) -> dict:
    """The 12 play_voice reminder texts (sit_* follow the console thresholds) plus extras."""
    from pc import console_state
    from pc.tools import _VOICE_KEYS, _VOICE_TEXT

    texts = {
        key: (console_state.sit_voice_text(key) or _VOICE_TEXT[key])
        for key in sorted(_VOICE_KEYS)
    }
    if extra_path:
        with open(extra_path, encoding="utf-8") as fh:
            for lineno, raw in enumerate(fh, 1):
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" not in line:
                    raise ValueError(f"{extra_path}:{lineno}: expected key=text")
                key, text = (part.strip() for part in line.split("=", 1))
                if not VOICE_KEY_RE.match(key):
                    raise ValueError(f"{extra_path}:{lineno}: invalid key {key!r} (a-z, 0-9, _ only)")
                if not text:
                    raise ValueError(f"{extra_path}:{lineno}: empty text for {key!r}")
                texts[key] = text
    return texts


def write_manifest(out_dir: str, profile_name: str, tone: str, clips: dict) -> str:
    """Write manifest.json; ``clips`` maps key → text of the rendered WAV."""
    manifest = {
        "profile": profile_name,
        "tone": tone,
        "clips": {key: {"text": text, "file": f"{key}.wav"} for key, text in clips.items()},
    }
    path = os.path.join(out_dir, MANIFEST_NAME)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    return path


def _mp3_to_wav(mp3_path: str, wav_path: str) -> None:
    if shutil.which("ffmpeg"):
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", mp3_path, "-ar", "24000", "-ac", "1", wav_path],
            check=True,
        )
    elif shutil.which("mpg123"):
        subprocess.run(["mpg123", "-q", "-w", wav_path, mp3_path], check=True)
    else:
        raise RuntimeError("need ffmpeg or mpg123 to convert edge-tts mp3 output to wav")


def render_clip(profile: VoiceProfile, text: str, tone: str, wav_path: str, use_sox: bool) -> None:
    import edge_tts

    raw_mp3 = wav_path + ".raw.mp3"
    raw_wav = wav_path + ".raw.wav"
    try:
        asyncio.run(edge_tts.Communicate(text=text, **edge_params(profile, tone)).save(raw_mp3))
        _mp3_to_wav(raw_mp3, raw_wav)
        if use_sox and shutil.which("sox"):
            subprocess.run(sox_command(profile, raw_wav, wav_path), check=True, capture_output=True)
        else:
            shutil.move(raw_wav, wav_path)
    finally:
        for tmp in (raw_mp3, raw_wav):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="build/voices", help="output directory (default: build/voices)")
    parser.add_argument("--profile", default=None, help="voice profile (default: TTS_PROFILE or baymax)")
    parser.add_argument("--tone", default="friendly", choices=["normal", "friendly", "warning"],
                        help="tone used for every clip (the sensor path speaks reminders as friendly)")
    parser.add_argument("--extra", default=None, help="file with extra key=text lines")
    parser.add_argument("--no-sox", action="store_true", help="skip the sox post-processing chain")
    parser.add_argument("--list", action="store_true", help="print keys and texts, render nothing")
    args = parser.parse_args(argv)

    if args.profile and args.profile.strip().lower() not in PROFILES:
        parser.error(f"unknown profile {args.profile!r}; choices: {sorted(PROFILES)}")
    profile = active_profile(args.profile)
    texts = collect_texts(args.extra)

    if args.list:
        print(f"profile: {profile.name}   tone: {args.tone}")
        for key, text in texts.items():
            print(f"{key:16s} {text}")
        return 0

    os.makedirs(args.out, exist_ok=True)
    rendered = {}
    for key, text in texts.items():
        wav_path = os.path.join(args.out, f"{key}.wav")
        print(f"rendering {key:16s} {text}")
        render_clip(profile, text, args.tone, wav_path, use_sox=not args.no_sox)
        rendered[key] = text
    manifest = write_manifest(args.out, profile.name, args.tone, rendered)
    print(f"\n{len(rendered)} clips + {manifest}")
    print("Copy the directory contents to the Pi's voice library (default pi/voices/, or PET_VOICE_LIBRARY).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
