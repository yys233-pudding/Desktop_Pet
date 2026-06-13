"""
pi/start.py
===========
Pi 一键启动脚本 — 硬件服务器 + 传感器推送 + 语音交互。

启动内容：
    1. pi/server.py        - 硬件执行服务器（TTS、电机、表情）
    2. pi/comm/pi_post.py  - 传感器数据推送到 PC
    3. pi/voice_loop.py    - 麦克风录音 → PC 识别 → PC LLM → Pi 播放

用法：
    cd ~/pet_pi
    python start.py

    # 或指定 PC 地址
    PC_BASE_URL=http://10.21.31.87:8001 python start.py

按 Ctrl+C 同时停止所有进程。
"""

import os
import sys
import signal
import subprocess
import time

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

PC_BASE_URL = os.getenv("PC_BASE_URL", "http://10.21.31.87:8001")
PI_PORT = os.getenv("PORT", "8000")
PET_SECRET = os.getenv("PET_SECRET", "desktop-pet-dev-secret-2026")

processes: list[subprocess.Popen] = []


def cleanup(sig=None, frame=None):
    print("\n[Pi Start] 正在停止所有进程...")
    for p in processes:
        if p.poll() is None:
            p.terminate()
    for p in processes:
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
    print("[Pi Start] 已停止。")
    sys.exit(0)


signal.signal(signal.SIGINT, cleanup)
signal.signal(signal.SIGTERM, cleanup)


def main():
    print("=" * 50)
    print("  Desktop Pet — Pi 一键启动")
    print(f"  PC 地址:  {PC_BASE_URL}")
    print(f"  Pi 端口:  {PI_PORT}")
    print("=" * 50)

    env = os.environ.copy()
    env["PC_BASE_URL"] = PC_BASE_URL
    env["PORT"] = PI_PORT
    env["PET_SECRET"] = PET_SECRET
    env["PYTHONPATH"] = PROJECT_ROOT

    # 1. 硬件服务器
    print("\n[1/3] 启动硬件服务器 (server.py)...")
    p_server = subprocess.Popen(
        [sys.executable, "server.py"],
        env=env, cwd=PROJECT_ROOT,
    )
    processes.append(p_server)
    time.sleep(2)

    # 2. 传感器数据推送
    print("[2/3] 启动传感器推送 (comm/pi_post.py)...")
    p_post = subprocess.Popen(
        [sys.executable, "comm/pi_post.py"],
        env=env, cwd=PROJECT_ROOT,
    )
    processes.append(p_post)

    # 3. 语音交互循环
    print("[3/3] 启动语音交互 (voice_loop.py)...")
    p_voice = subprocess.Popen(
        [sys.executable, "voice_loop.py"],
        env=env, cwd=PROJECT_ROOT,
    )
    processes.append(p_voice)

    print("\n[Pi Start] 三个进程已启动，按 Ctrl+C 停止")
    print("-" * 50)

    while True:
        for i, p in enumerate(processes):
            ret = p.poll()
            if ret is not None:
                name = ["server.py", "pi_post.py", "voice_loop.py"][i]
                print(f"\n[Pi Start] {name} 退出 (code={ret})")
                cleanup()
        time.sleep(1)


if __name__ == "__main__":
    main()
