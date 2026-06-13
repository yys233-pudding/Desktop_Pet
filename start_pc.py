"""
start_pc.py
===========
PC 一键启动脚本 — 同时启动主服务器 + 屏幕使用监控。

启动内容：
    1. pc/server.py          → FastAPI 服务器（LLM 决策 + STT 识别）
    2. pc/comm/pc_client.py  → 每 10 秒采集屏幕使用数据

语音交互在 Pi 上运行（pi/voice_loop.py），不在 PC 上。

用法：
    venv\\Scripts\\activate
    python start_pc.py

按 Ctrl+C 同时停止。
"""

import os
import sys
import signal
import subprocess
import time

# ── 进程管理 ──────────────────────────────────────────────────────────────────
processes: list[subprocess.Popen] = []


def cleanup(sig=None, frame=None):
    """停止所有子进程。"""
    print("\n[PC Start] 正在停止所有进程...")
    for p in processes:
        if p.poll() is None:
            p.terminate()
    for p in processes:
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
    print("[PC Start] 已停止。")
    sys.exit(0)


signal.signal(signal.SIGINT, cleanup)
signal.signal(signal.SIGTERM, cleanup)


def main():
    project_root = os.path.dirname(os.path.abspath(__file__))

    print("=" * 50)
    print("  Desktop Pet — PC 一键启动")
    print("=" * 50)

    # ── 1. 启动主服务器 (pc/server.py) ──
    # server.py 的 startup 事件会自动拉起 voice_loop 后台线程
    print("\n[1/2] 启动主服务器 (pc/server.py)...")
    print("      → FastAPI 服务器")
    print("      → 语音聊天循环 (VAD 自动模式)")
    p_server = subprocess.Popen(
        [sys.executable, "pc/server.py"],
        cwd=project_root,
    )
    processes.append(p_server)
    time.sleep(2)  # 等服务器先启动

    # ── 2. 启动屏幕监控 (pc/comm/pc_client.py) ──
    print("[2/2] 启动屏幕监控 (pc/comm/pc_client.py)...")
    print("      → 每 10 秒采集当前应用 + 使用时长")
    p_client = subprocess.Popen(
        [sys.executable, "pc/comm/pc_client.py"],
        cwd=project_root,
    )
    processes.append(p_client)

    print("\n[PC Start] 两个进程已启动，按 Ctrl+C 停止")
    print("-" * 50)

    # 等待任一进程退出
    while True:
        for i, p in enumerate(processes):
            ret = p.poll()
            if ret is not None:
                name = ["server.py", "pc_client.py"][i]
                print(f"\n[PC Start] {name} 退出 (code={ret})")
                cleanup()
        time.sleep(1)


if __name__ == "__main__":
    main()
