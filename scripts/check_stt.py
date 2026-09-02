"""Check speech recognition on real audio: language, confidence gate, wake word.

Runs the same code path as the server (voice/stt.py ``transcribe_file``) over a
few clips and prints what the Pi would have received, so accuracy regressions
show up before the robot does something silly.

    python scripts/check_stt.py --synth                 # render reference clips first
    python scripts/check_stt.py --synth --model small   # pick the Whisper model
    python scripts/check_stt.py recordings/*.wav        # your own clips
    python scripts/check_stt.py --synth --server http://pc-host:8001

``--synth`` writes English and Chinese sentences (edge-tts), two seconds of
digital silence and two seconds of quiet noise into ``build/stt_check/``; the
silent and noisy clips must come back rejected.  ``--server`` uploads each clip
to a running PC server (``X-Pet-Secret`` from ``PET_SECRET``) instead of
transcribing locally.  Needs edge-tts and ffmpeg for ``--synth`` only.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from voice import stt  # noqa: E402
from voice.dialogue import split_wake_prefix  # noqa: E402

SYNTH_DIR = os.path.join("build", "stt_check")
SAMPLE_RATE = 16000
# (stem, sentence, edge-tts voice) — one English and two Chinese utterances.
SENTENCES = (
    ("en_wake", "Pip, turn left.", "en-US-AndrewNeural"),
    ("zh_wake", "皮普，向前走。", "zh-CN-XiaoxiaoNeural"),
    ("zh_plain", "小派你好", "zh-CN-XiaoxiaoNeural"),
)


def _write_wav(path: str, audio: np.ndarray) -> str:
    import soundfile as sf

    sf.write(path, audio.astype(np.float32), SAMPLE_RATE)
    return path


def _render_sentence(text: str, voice: str, out_dir: str, stem: str) -> str:
    """edge-tts → mp3 → 16 kHz mono wav (what the Pi uploads)."""
    import edge_tts

    mp3_path = os.path.join(out_dir, stem + ".mp3")
    wav_path = os.path.join(out_dir, stem + ".wav")
    asyncio.run(edge_tts.Communicate(text=text, voice=voice).save(mp3_path))
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", mp3_path,
         "-ar", str(SAMPLE_RATE), "-ac", "1", wav_path],
        check=True,
    )
    return wav_path


def synth_clips(out_dir: str = SYNTH_DIR) -> list[str]:
    """Render the reference clips; returns their paths in listening order."""
    os.makedirs(out_dir, exist_ok=True)
    paths = [_render_sentence(text, voice, out_dir, stem) for stem, text, voice in SENTENCES]

    silence = np.zeros(2 * SAMPLE_RATE, dtype=np.float32)
    noise = np.random.default_rng(0).normal(0.0, 0.005, 2 * SAMPLE_RATE).astype(np.float32)
    paths.append(_write_wav(os.path.join(out_dir, "silence.wav"), silence))
    paths.append(_write_wav(os.path.join(out_dir, "noise.wav"), noise))
    return paths


def check_local(model, path: str) -> dict:
    """Transcribe one clip with the local Whisper model."""
    return stt.transcribe_file(model, path)


def check_server(base_url: str, path: str) -> dict:
    """Upload one clip to a running PC server's /transcribe."""
    import requests

    from comm.auth import get_secret_headers

    with open(path, "rb") as handle:
        payload = base64.b64encode(handle.read()).decode("ascii")
    response = requests.post(
        base_url.rstrip("/") + "/transcribe",
        json={"audio": payload, "sample_rate": SAMPLE_RATE},
        headers=get_secret_headers(),
        timeout=120,
    )
    response.raise_for_status()
    body = response.json()
    return {
        "text": body.get("text", ""),
        "raw_text": body.get("text", ""),
        "language": body.get("language"),
        "confidence": body.get("confidence") or {},
        "rejected": body.get("rejected"),
    }


def report(path: str, result: dict) -> None:
    """One block per clip: what the Pi would see, plus the wake-word decision."""
    confidence = result.get("confidence") or {}
    text = result.get("text") or ""
    woken, command = split_wake_prefix(text)
    print(f"\n{os.path.basename(path)}")
    print(f"  language={result.get('language') or '?'}  "
          f"rejected={result.get('rejected') or 'no'}  "
          f"no_speech_prob={confidence.get('no_speech_prob', '?')}  "
          f"avg_logprob={confidence.get('avg_logprob', '?')}")
    print(f"  text: {text!r}" + ("" if text else f"  (dropped: {result.get('raw_text', '')!r})"))
    print(f"  wake: {'matched' if woken else 'no'}  command={command!r}")


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clips", nargs="*", help="audio files to check")
    parser.add_argument("--synth", action="store_true",
                        help=f"render reference clips into {SYNTH_DIR} and check those too")
    parser.add_argument("--model", default=stt.WHISPER_MODEL,
                        help="Whisper model for local inference (default: %(default)s)")
    parser.add_argument("--server", default="", metavar="URL",
                        help="POST the clips to this PC server instead of transcribing locally")
    args = parser.parse_args(argv)

    clips = list(args.clips)
    if args.synth:
        clips = synth_clips() + clips
    if not clips:
        parser.error("give at least one audio file, or --synth")

    model = None
    if not args.server:
        stt.WHISPER_MODEL = args.model
        model = stt._load_model()
    print(f"model: {args.model if not args.server else args.server}  clips: {len(clips)}")

    for path in clips:
        try:
            result = (check_server(args.server, path) if args.server
                      else check_local(model, path))
        except Exception as exc:  # noqa: BLE001 - one bad clip must not stop the run
            print(f"\n{os.path.basename(path)}\n  failed: {exc}")
            continue
        report(path, result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
