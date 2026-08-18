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
    PC_BASE_URL: PC address (Tailscale IP or LAN IP + port).
    VISION_JSON_PATH: live JSON written by the DeepFace detector.
    VISION_MAX_AGE_SECONDS: reject camera results older than this (default 30).
"""

import json
import math
import os
import sys
import time
import requests

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from comm.auth import get_secret_headers

# ── Configuration ───────────────────────────────────────────────────────────
PC_BASE_URL = os.getenv("PC_BASE_URL", "").strip()  # PC server listens on 8001
UPLOAD_URL = f"{PC_BASE_URL}/pi/upload"
SEND_INTERVAL = 10  # Send every N seconds (matches LLM decision cycle)
VISION_JSON_PATH = os.getenv(
    "VISION_JSON_PATH",
    os.path.join(PROJECT_ROOT, "pc", "vision", "latest_emotion.json"),
)
VISION_MAX_AGE_SECONDS = float(os.getenv("VISION_MAX_AGE_SECONDS", "30"))

DEEPFACE_EMOTIONS = {
    "happy", "sad", "angry", "neutral", "fear", "disgust", "surprise",
}


def _empty_emotion_state() -> dict:
    """Safe fallback used before Vision has produced a fresh result."""
    return {
        "emotion": "neutral",
        "confidence": 0.0,
        "face_detected": False,
    }


def load_emotion_state(
    vision_json_path: str = VISION_JSON_PATH,
    max_age_seconds: float = VISION_MAX_AGE_SECONDS,
) -> dict:
    """Read the latest DeepFace result and convert it to ``EmotionState``.

    The preferred file is the single-record ``latest_emotion.json`` written
    atomically by ``pc/vision/emotion_detector.py``. For compatibility with
    the detector's historical ``detections.json``, a JSON list is also
    accepted and its last record is used.

    Missing, malformed, stale, or unsupported data safely becomes neutral
    with ``face_detected=False`` so an old camera result cannot trigger the
    LLM indefinitely.
    """
    fallback = _empty_emotion_state()

    try:
        with open(vision_json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError):
        return fallback

    if isinstance(payload, list):
        if not payload:
            return fallback
        payload = payload[-1]
    if not isinstance(payload, dict):
        return fallback

    try:
        captured_at = float(payload.get("timestamp", 0) or 0)
    except (TypeError, ValueError):
        return fallback
    if not math.isfinite(captured_at):
        return fallback
    if (
        max_age_seconds > 0
        and captured_at > 0
        and time.time() - captured_at > max_age_seconds
    ):
        return fallback

    dominant = payload.get("dominant_emotion")
    if dominant is None and isinstance(payload.get("emotion"), str):
        dominant = payload["emotion"]
    if not isinstance(dominant, str):
        return fallback
    dominant = dominant.strip().lower()
    if dominant not in DEEPFACE_EMOTIONS:
        return fallback

    emotions = payload.get("emotions", {})
    raw_confidence = payload.get("confidence")
    if raw_confidence is None and isinstance(emotions, dict):
        raw_confidence = emotions.get(dominant, 0.0)
    try:
        confidence = float(raw_confidence or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    if not math.isfinite(confidence):
        confidence = 0.0
    # DeepFace scores are percentages. Already-normalized input is accepted
    # too, which makes manual testing easier.
    if confidence > 1.0:
        confidence /= 100.0
    confidence = max(0.0, min(confidence, 1.0))

    face_detected = payload.get("face_detected")
    if face_detected is None:
        face_confidence = payload.get("face_confidence")
        if face_confidence is None:
            # New writer output contains the flag. Historical DeepFace records
            # did not, so a valid historical record is treated as a face.
            face_detected = True
        else:
            try:
                face_detected = float(face_confidence) > 0
            except (TypeError, ValueError):
                face_detected = False
    face_detected = bool(face_detected)
    if not face_detected:
        return fallback

    return {
        "emotion": dominant,
        "confidence": confidence,
        "face_detected": True,
    }


def build_sensor_data(vision_json_path: str = VISION_JSON_PATH) -> dict:
    """
    Collect sensor data and return a dict conforming to PiData format.

    Emotion comes from the latest JSON file produced by the camera/DeepFace
    process. Safety and voice remain placeholders until their hardware
    modules are connected.
    """
    emotion = load_emotion_state(vision_json_path)

    return {
        "device": "raspberry_pi_01",
        "timestamp": time.time(),

        # Emotion recognition (from Vision group's camera module)
        "emotion": emotion,

        # Safety detection (from ultrasonic/infrared sensor)
        "safety": {
            "edge_detected": False,
            "obstacle_detected": False,
            "safe_distance_cm": 24.5,
        },

        # Voice state (from microphone module)
        "voice": {
            "user_speaking": False,
            "last_command": None,
        },
    }


def main():
    if not PC_BASE_URL:
        print("[Pi Post] ERROR: PC_BASE_URL is required.")
        print("Add PC_BASE_URL=http://<pc-ip>:8001 to the repository-root .env file.")
        sys.exit(2)

    print(f"[Pi Post] Starting data push → {UPLOAD_URL}")
    print(f"[Pi Post] Send interval: {SEND_INTERVAL}s")
    print(f"[Pi Post] Vision JSON: {VISION_JSON_PATH}")
    print(f"[Pi Post] Vision max age: {VISION_MAX_AGE_SECONDS:g}s")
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
