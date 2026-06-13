"""
pi/comm/pi_post.py
==================
树莓派端数据推送脚本（运行在 Pi 上）。

每隔 N 秒向 PC 的 api_server POST 一次状态数据，
包含：情绪识别、安全检测、语音状态。

数据格式与 pc/server.py 中的 PiData Pydantic 模型完全对应：
    {
        "device": str,
        "timestamp": float,
        "emotion": {"emotion": str, "confidence": float, "face_detected": bool},
        "safety":  {"edge_detected": bool, "obstacle_detected": bool, "safe_distance_cm": float},
        "voice":   {"user_speaking": bool, "last_command": str | null}
    }

启动方式：
    python pi/comm/pi_post.py

配置：
    修改 PC_BASE_URL 为你的 PC 地址（Tailscale IP 或局域网 IP + 端口）。
"""

import os
import sys
import time
import requests
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from comm.auth import get_secret_headers

# ── 配置 ──────────────────────────────────────────────────────────────────────
PC_BASE_URL = os.getenv("PC_BASE_URL", "http://10.21.31.87:8000")
UPLOAD_URL = f"{PC_BASE_URL}/pi/upload"
SEND_INTERVAL = 10  # 每 N 秒发送一次（与 LLM 决策周期匹配）


def build_sensor_data() -> dict:
    """
    采集传感器数据并返回符合 PiData 格式的 dict。
    当前为模拟数据，后续替换为真实传感器读取（摄像头情绪、超声波、麦克风等）。
    """
    return {
        "device": "raspberry_pi_01",
        "timestamp": time.time(),

        # 情绪识别（来自 Vision 组的摄像头模块）
        "emotion": {
            "emotion": "tired",       # happy | sad | neutral | tired | angry | stressed
            "confidence": 0.91,
            "face_detected": True,
        },

        # 安全检测（来自超声波/红外传感器）
        "safety": {
            "edge_detected": False,
            "obstacle_detected": False,
            "safe_distance_cm": 24.5,
        },

        # 语音状态（来自麦克风模块）
        "voice": {
            "user_speaking": False,
            "last_command": "move forward",
        },
    }


def main():
    print(f"[Pi Post] 启动数据推送 → {UPLOAD_URL}")
    print(f"[Pi Post] 发送间隔: {SEND_INTERVAL}s")
    print("[Pi Post] 按 Ctrl+C 停止")
    print("-" * 45)

    while True:
        try:
            data = build_sensor_data()
            res = requests.post(UPLOAD_URL, json=data, headers=get_secret_headers(), timeout=30)
            result = res.json()

            emotion = data["emotion"]["emotion"]
            edge = data["safety"]["edge_detected"]
            print(f"✅ 已发送 | emotion={emotion}, edge={edge} | 响应: {result}")

        except requests.RequestException as e:
            print(f"❌ 发送失败: {e}")

        time.sleep(SEND_INTERVAL)


if __name__ == "__main__":
    main()
