"""Listen to the pet's voice profiles on your own computer (no Pi needed).

Renders one sentence with each profile through the same edge-tts + sox recipe the
Pi uses (voice/profiles.py) and plays the result, so rocky vs. baymax — or several
candidate neural voices — can be compared side by side before touching the robot.

    python scripts/preview_voice.py                       # rocky, then baymax
    python scripts/preview_voice.py --profile baymax --tone warning
    python scripts/preview_voice.py --profile baymax \\
        --voice en-US-AndrewNeural --voice en-US-ChristopherNeural --voice en-GB-RyanNeural
    python scripts/preview_voice.py --text "Hello. I am your personal healthcare companion."
    python scripts/preview_voice.py --keep build/preview   # keep the rendered files

Requirements on macOS:  pip install edge-tts   and   brew install sox ffmpeg
(sox applies the profile's effect chain; without it you hear the raw neural voice,
which is still enough to compare voices, pacing and pitch).  Playback uses afplay
on macOS, aplay/mpg123 on Linux.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import platform
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from voice.profiles import PROFILES, VoiceProfile, active_profile, edge_params, sox_command  # noqa: E402

DEFAULT_TEXT = (
    "Hello, I am Pip. You have been sitting for sixty minutes. "
    "Please stand up and stretch for a moment."
)


def render_plan(profiles: list, voices: list) -> list:
    """(profile, voice_override) pairs to render, in listening order."""
    plan = []
    for name in profiles:
        profile = active_profile(name)
        for voice in (voices or [""]):
            plan.append((profile, voice))
    return plan


def playback_command(path: str, system: str | None = None) -> list | None:
    """Player command for one file, or None when nothing suitable is installed."""
    system = system or platform.system()
    if system == "Darwin":
        return ["afplay", path]
    if system == "Linux":
        if path.endswith(".wav") and shutil.which("aplay"):
            return ["aplay", "-q", path]
        if shutil.which("mpg123"):
            return ["mpg123", "-q", path]
        if shutil.which("ffplay"):
            return ["ffplay", "-nodisp", "-autoexit", "-loglevel", "error", path]
        return None
    return None


def _mp3_to_wav(mp3_path: str, wav_path: str) -> bool:
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp3_path, wav_path], check=True)
        return True
    if shutil.which("mpg123"):
        subprocess.run(["mpg123", "-q", "-w", wav_path, mp3_path], check=True)
        return True
    return False


def render(profile: VoiceProfile, voice: str, tone: str, text: str, out_dir: str) -> str:
    """Render one sample; returns the path of the file to play (wav with sox, else mp3)."""
    import edge_tts

    params = edge_params(profile, tone, voice=voice)
    stem = f"{profile.name}_{params['voice']}_{tone}"
    mp3_path = os.path.join(out_dir, stem + ".raw.mp3")
    print(f"\n▶ {profile.name:6s} voice={params['voice']} rate={params['rate']} "
          f"volume={params['volume']} pitch={params['pitch']}")
    asyncio.run(edge_tts.Communicate(text=text, **params).save(mp3_path))

    if not shutil.which("sox"):
        print("  (sox not installed: playing the raw neural voice; brew install sox ffmpeg for the full chain)")
        return mp3_path
    raw_wav = os.path.join(out_dir, stem + ".raw.wav")
    if not _mp3_to_wav(mp3_path, raw_wav):
        print("  (ffmpeg/mpg123 not installed: cannot feed sox; playing the raw neural voice)")
        return mp3_path
    final_wav = os.path.join(out_dir, stem + ".wav")
    cmd = sox_command(profile, raw_wav, final_wav)
    print("  sox " + " ".join(cmd[3:]))
    subprocess.run(cmd, check=True, capture_output=True)
    return final_wav


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", action="append", choices=sorted(PROFILES),
                        help="profile(s) to render; repeatable (default: rocky and baymax)")
    parser.add_argument("--voice", action="append", default=[],
                        help="edge-tts voice(s) to try instead of the profile's own; repeatable")
    parser.add_argument("--tone", default="friendly", choices=["normal", "friendly", "warning"])
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument("--keep", metavar="DIR", default=None, help="keep the rendered files in DIR")
    parser.add_argument("--no-play", action="store_true", help="render only")
    args = parser.parse_args(argv)

    plan = render_plan(args.profile or ["rocky", "baymax"], args.voice)
    out_dir = args.keep or tempfile.mkdtemp(prefix="pet_voice_preview_")
    os.makedirs(out_dir, exist_ok=True)
    print(f"text: {args.text}\ntone: {args.tone}\nfiles: {out_dir}")

    for profile, voice in plan:
        path = render(profile, voice, args.tone, args.text, out_dir)
        if args.no_play:
            continue
        cmd = playback_command(path)
        if cmd is None:
            print(f"  no audio player found for {path}; open it manually")
            continue
        subprocess.run(cmd, check=False)
    if not args.keep:
        print("\n(files are in a temp dir; pass --keep DIR to keep them)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
