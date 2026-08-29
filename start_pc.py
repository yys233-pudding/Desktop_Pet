"""
start_pc.py
===========
PC one-click startup script — launches the complete PC-side sensor pipeline.

Startup contents:
    1. pc/server.py          → FastAPI server (LLM decision + STT recognition)
    2. pc/comm/pc_client.py  → Screen usage data collection every 10 seconds
    3. pc/vision/emotion_detector.py → PC camera + DeepFace snapshot worker
    4. pc/vision/vision_adapter.py   → Snapshot upload to /vision/upload

Voice interaction runs on the Pi (pi/voice_loop.py), not on the PC.

Usage:
    venv\\Scripts\\activate
    python start_pc.py

Press Ctrl+C to stop all processes.
"""

import os
import sys
import signal
import subprocess
import time

# ── Process Management ──────────────────────────────────────────────────────
processes: list[subprocess.Popen] = []

PROCESS_SPECS = (
    (
        "server.py",
        "pc/server.py",
        "FastAPI fusion + LLM endpoints",
    ),
    (
        "pc_client.py",
        "pc/comm/pc_client.py",
        "PC usage monitor -> POST /pc/upload",
    ),
    (
        "emotion_detector.py",
        "pc/vision/emotion_detector.py",
        "PC camera + DeepFace -> latest_emotion.json",
    ),
    (
        "vision_adapter.py",
        "pc/vision/vision_adapter.py",
        "Vision snapshot -> POST /vision/upload",
    ),
)


def build_process_commands() -> list[tuple[str, list[str], str]]:
    """Return child commands separately so launcher coverage stays lightweight."""
    return [
        (name, [sys.executable, script], description)
        for name, script, description in PROCESS_SPECS
    ]


def cleanup(sig=None, frame=None):
    """Stop all child processes."""
    print("\n[PC Start] Stopping all processes...")
    for p in processes:
        if p.poll() is None:
            p.terminate()
    for p in processes:
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
    print("[PC Start] Stopped.")
    sys.exit(0)


def main():
    project_root = os.path.dirname(os.path.abspath(__file__))
    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)

    print("=" * 50)
    print("  Desktop Pet — PC One-Click Startup")
    print("  Console: http://localhost:8001/app")
    print("=" * 50)

    commands = build_process_commands()
    for index, (name, command, description) in enumerate(commands, start=1):
        print(f"\n[{index}/{len(commands)}] Starting {name}...")
        print(f"      -> {description}")
        process = subprocess.Popen(command, cwd=project_root)
        processes.append(process)
        if index == 1:
            time.sleep(2)  # Let FastAPI bind before either uploader starts.

    print("\n[PC Start] Four PC-side processes started")
    print("[PC Start] Child logs share this terminal; focus on [Fusion]/[Decision]/LLM blocks")
    print("[PC Start] Pi microphone remains a separate Pi-side pipeline")
    print("[PC Start] Press Ctrl+C to stop everything")
    print("-" * 50)

    # Wait for any process to exit
    while True:
        for i, p in enumerate(processes):
            ret = p.poll()
            if ret is not None:
                name = commands[i][0]
                print(f"\n[PC Start] {name} exited (code={ret})")
                cleanup()
        time.sleep(1)


if __name__ == "__main__":
    main()
