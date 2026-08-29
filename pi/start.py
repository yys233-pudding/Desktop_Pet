"""
pi/start.py
===========
Pi one-click startup script — hardware server + sensor push + voice interaction.

Startup contents:
    1. pi/server.py        - Hardware execution server (TTS, motors, expressions)
    2. pi/comm/pi_post.py  - Sensor data push to PC
    3. pi/voice_loop.py    - Mic recording → PC recognition → PC LLM → Pi playback

Usage:
    cd ~/Desktop_Pet
    python pi/start.py

    # Or specify PC address
    PC_BASE_URL=http://<pc-ip>:8001 python pi/start.py

Press Ctrl+C to stop all processes.
"""

import os
import sys
import signal
import subprocess
import time
from dotenv import load_dotenv

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
REPOSITORY_ROOT = os.path.dirname(PROJECT_ROOT)

# Always load the repository-root .env, regardless of the caller's cwd.
load_dotenv(os.path.join(REPOSITORY_ROOT, ".env"))

PC_BASE_URL = os.getenv("PC_BASE_URL", "").strip()
PI_PORT = os.getenv("PORT", "8000")
PET_SECRET = os.getenv("PET_SECRET", "desktop-pet-dev-secret-2026")

processes: list[subprocess.Popen] = []


def cleanup(sig=None, frame=None):
    print("\n[Pi Start] Stopping all processes...")
    for p in processes:
        if p.poll() is None:
            p.terminate()
    for p in processes:
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
    print("[Pi Start] Stopped.")
    sys.exit(0)


signal.signal(signal.SIGINT, cleanup)
signal.signal(signal.SIGTERM, cleanup)


def main():
    if not PC_BASE_URL:
        print("[Pi Start] ERROR: PC_BASE_URL is required.")
        print("Add PC_BASE_URL=http://<pc-ip>:8001 to the repository-root .env file.")
        sys.exit(2)

    print("=" * 50)
    print("  Desktop Pet — Pi One-Click Startup")
    print(f"  PC address:  {PC_BASE_URL}")
    print(f"  Pi port:     {PI_PORT}")
    print("=" * 50)

    env = os.environ.copy()
    env["PC_BASE_URL"] = PC_BASE_URL
    env["PORT"] = PI_PORT
    env["PET_SECRET"] = PET_SECRET
    env["PYTHONPATH"] = PROJECT_ROOT

    # 1. Hardware server
    print("\n[1/3] Starting hardware server (server.py)...")
    p_server = subprocess.Popen(
        [sys.executable, "server.py"],
        env=env, cwd=PROJECT_ROOT,
    )
    processes.append(p_server)
    time.sleep(2)

    # 2. Sensor data push
    print("[2/3] Starting sensor push (comm/pi_post.py)...")
    p_post = subprocess.Popen(
        [sys.executable, "comm/pi_post.py"],
        env=env, cwd=PROJECT_ROOT,
    )
    processes.append(p_post)

    # 3. Voice interaction loop
    print("[3/3] Starting voice interaction (voice_loop.py)...")
    p_voice = subprocess.Popen(
        [sys.executable, "voice_loop.py"],
        env=env, cwd=PROJECT_ROOT,
    )
    processes.append(p_voice)

    print("\n[Pi Start] Three processes started, press Ctrl+C to stop")
    print("-" * 50)

    while True:
        for i, p in enumerate(processes):
            ret = p.poll()
            if ret is not None:
                name = ["server.py", "pi_post.py", "voice_loop.py"][i]
                print(f"\n[Pi Start] {name} exited (code={ret})")
                cleanup()
        time.sleep(1)


if __name__ == "__main__":
    main()
