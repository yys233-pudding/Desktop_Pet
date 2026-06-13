"""
start_pc.py
===========
PC one-click startup script — launches the main server + screen usage monitor.

Startup contents:
    1. pc/server.py          → FastAPI server (LLM decision + STT recognition)
    2. pc/comm/pc_client.py  → Screen usage data collection every 10 seconds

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


signal.signal(signal.SIGINT, cleanup)
signal.signal(signal.SIGTERM, cleanup)


def main():
    project_root = os.path.dirname(os.path.abspath(__file__))

    print("=" * 50)
    print("  Desktop Pet — PC One-Click Startup")
    print("=" * 50)

    # ── 1. Start main server (pc/server.py) ──
    # server.py startup event automatically launches voice_loop in background thread
    print("\n[1/2] Starting main server (pc/server.py)...")
    print("      → FastAPI server")
    print("      → Voice chat loop (VAD auto mode)")
    p_server = subprocess.Popen(
        [sys.executable, "pc/server.py"],
        cwd=project_root,
    )
    processes.append(p_server)
    time.sleep(2)  # Wait for server to start first

    # ── 2. Start screen monitor (pc/comm/pc_client.py) ──
    print("[2/2] Starting screen monitor (pc/comm/pc_client.py)...")
    print("      → Collect current app + usage duration every 10s")
    p_client = subprocess.Popen(
        [sys.executable, "pc/comm/pc_client.py"],
        cwd=project_root,
    )
    processes.append(p_client)

    print("\n[PC Start] Two processes started, press Ctrl+C to stop")
    print("-" * 50)

    # Wait for any process to exit
    while True:
        for i, p in enumerate(processes):
            ret = p.poll()
            if ret is not None:
                name = ["server.py", "pc_client.py"][i]
                print(f"\n[PC Start] {name} exited (code={ret})")
                cleanup()
        time.sleep(1)


if __name__ == "__main__":
    main()
