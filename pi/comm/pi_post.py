"""
pi/comm/pi_post.py
==================
Raspberry Pi-side data push script (runs on Pi).

Posts status data to PC's api_server every N seconds,
containing: emotion recognition, safety detection, voice state.

Data format corresponds exactly to the PiData Pydantic model in pc/server.py:
    {
        "device": str,
        "timestamp": float,
        "emotion": {"emotion": str, "confidence": float, "face_detected": bool},
        "safety":  {"edge_detected": bool, "obstacle_detected": bool, "safe_distance_cm": float},
        "voice":   {"user_speaking": bool, "last_command": str | null}
    }

How to start:
    python pi/comm/pi_post.py

Configuration:
    Change PC_BASE_URL to your PC address (Tailscale IP or LAN IP + port).
"""

import os
import sys
import time
import requests
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from comm.auth import get_secret_headers

# ── Configuration ───────────────────────────────────────────────────────────
PC_BASE_URL = os.getenv("PC_BASE_URL", "http://10.21.31.87:8001")  # PC server listens on 8001
UPLOAD_URL = f"{PC_BASE_URL}/pi/upload"
SEND_INTERVAL = 10  # Send every N seconds (matches LLM decision cycle)


def build_sensor_data() -> dict:
    """
    Collect sensor data and return a dict conforming to PiData format.
    Currently using mock data; replace with real sensor readings later
    (camera emotion, ultrasonic, microphone, etc.).
    """
    return {
        "device": "raspberry_pi_01",
        "timestamp": time.time(),

        # Emotion recognition (from Vision group's camera module)
        "emotion": {
            "emotion": "sad",         # happy | sad | angry | neutral | fear | disgust | surprise (DeepFace)
            "confidence": 0.91,
            "face_detected": True,
        },

        # Safety detection (from ultrasonic/infrared sensor)
        "safety": {
            "edge_detected": False,
            "obstacle_detected": False,
            "safe_distance_cm": 24.5,
        },

        # Voice state (from microphone module)
        "voice": {
            "user_speaking": False,
            "last_command": "move forward",
        },
    }


def main():
    print(f"[Pi Post] Starting data push → {UPLOAD_URL}")
    print(f"[Pi Post] Send interval: {SEND_INTERVAL}s")
    print("[Pi Post] Press Ctrl+C to stop")
    print("-" * 45)

    while True:
        try:
            data = build_sensor_data()
            res = requests.post(UPLOAD_URL, json=data, headers=get_secret_headers(), timeout=30)
            result = res.json()

            emotion = data["emotion"]["emotion"]
            edge = data["safety"]["edge_detected"]
            print(f"✅ Sent | emotion={emotion}, edge={edge} | response: {result}")

        except requests.RequestException as e:
            print(f"❌ Send failed: {e}")

        time.sleep(SEND_INTERVAL)


if __name__ == "__main__":
    main()
