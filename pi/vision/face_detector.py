"""
pi/vision/face_detector.py
==========================
Pi-side lightweight DeepFace worker — the "search" camera of the dual-camera
failover design.

Same detection logic as the PC worker (pc/vision/emotion_detector.py —
DeepFace emotion analysis + rolling smoother + VisionSnapshotWriter), but
tuned for the Pi:

- lightweight detector backend (default ``opencv``; ``yunet`` also works well),
- one frame analysed every 2 seconds,
- headless (no cv2.imshow — the Pi runs without a display),
- standby-gated: it polls the PC server's ``GET /vision/active`` arbiter and
  keeps the camera CLOSED while ``pc_camera`` is the active source, so exactly
  one camera runs at any time and the Pi idles at ~zero cost. If the PC is
  unreachable the worker stays inactive (fail-closed): the PC camera is the
  preferred source and the arbiter cannot confirm a switch anyway.

Output contract is identical to the PC worker: the live snapshot
``latest_emotion.json`` (source="pi_camera") is picked up by
pc/vision/vision_adapter.py running on the Pi and uploaded to the PC server
every 2 seconds.

How to start (usually via pi/start.py):
    python pi/vision/face_detector.py

Configuration (.env at the repository root):
    PC_BASE_URL                          PC server address (required)
    PI_CAMERA_INDEX=0                    USB camera index on the Pi
    PI_VISION_ANALYSIS_INTERVAL_SECONDS=2
    PI_VISION_OBSERVATION_WINDOW_SECONDS=5
    PI_VISION_DETECTOR_BACKEND=opencv
    PI_VISION_ACTIVE_POLL_SECONDS=2
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import requests
from dotenv import load_dotenv

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))          # pi/vision
REPOSITORY_ROOT = os.path.dirname(os.path.dirname(PROJECT_ROOT))   # repo root
sys.path.insert(0, REPOSITORY_ROOT)
load_dotenv(os.path.join(REPOSITORY_ROOT, ".env"))

from comm.vision_state import VisionSnapshotWriter
# Reuse the PC worker's exact detection logic (smoother + analyze_frame).
from pc.vision.emotion_detector import EmotionSmoother, analyze_frame

SOURCE_ID = "pi_camera"

DEFAULT_INTERVAL_SECONDS = max(
    0.5, float(os.getenv("PI_VISION_ANALYSIS_INTERVAL_SECONDS", "2.0"))
)
DEFAULT_OBSERVATION_WINDOW_SECONDS = max(
    0.0, float(os.getenv("PI_VISION_OBSERVATION_WINDOW_SECONDS", "5"))
)
DEFAULT_DETECTOR_BACKEND = (
    os.getenv("PI_VISION_DETECTOR_BACKEND", "opencv").strip() or "opencv"
)
ACTIVE_POLL_SECONDS = max(0.5, float(os.getenv("PI_VISION_ACTIVE_POLL_SECONDS", "2.0")))
PC_BASE_URL = os.getenv("PC_BASE_URL", "").strip().rstrip("/")


def is_pi_active(pc_base_url: str) -> bool:
    """Ask the PC arbiter whether the Pi camera is the trusted source.

    Fail-closed: any error (PC down, timeout, bad payload) keeps the Pi
    camera off, so the PC camera — the preferred source — keeps working.
    """
    if not pc_base_url:
        # No arbiter configured: standalone mode, always active.
        return True
    try:
        resp = requests.get(f"{pc_base_url}/vision/active", timeout=3)
        return resp.json().get("active_source") == SOURCE_ID
    except Exception:
        return False


def _json_default(obj):
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _json_default(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_default(v) for v in obj]
    return obj


def main():
    parser = argparse.ArgumentParser(description="Pi lightweight face/emotion detector (failover search camera)")
    parser.add_argument(
        "--camera", type=int,
        default=int(os.getenv("PI_CAMERA_INDEX", "0")),
        help="USB camera index on the Pi (default: env PI_CAMERA_INDEX or 0)",
    )
    parser.add_argument(
        "--interval", type=float, default=DEFAULT_INTERVAL_SECONDS,
        help="Analysis interval in seconds (default: env or 2.0)",
    )
    parser.add_argument(
        "--observation-window", type=float, default=DEFAULT_OBSERVATION_WINDOW_SECONDS,
        help="Rolling emotion averaging window in seconds (default: env or 5)",
    )
    parser.add_argument(
        "--detector-backend", type=str, default=DEFAULT_DETECTOR_BACKEND,
        help="DeepFace detector backend (default: env PI_VISION_DETECTOR_BACKEND or opencv)",
    )
    parser.add_argument(
        "--output", type=str,
        default=os.path.join(PROJECT_ROOT, "detections.json"),
        help="Session-history JSON output file",
    )
    parser.add_argument(
        "--latest-output", type=str,
        default=os.path.join(PROJECT_ROOT, "latest_emotion.json"),
        help="Single-record live Vision snapshot",
    )
    parser.add_argument(
        "--pc-base-url", type=str, default=PC_BASE_URL,
        help="PC server base URL for the /vision/active standby poll",
    )
    args = parser.parse_args()

    snapshot_writer = VisionSnapshotWriter(
        args.latest_output,
        source=SOURCE_ID,
        observation_window_s=args.observation_window,
    )
    smoother = EmotionSmoother(args.observation_window)

    print("=" * 55)
    print("  Desktop Pet — Pi Lightweight Detector (Group 15)")
    print("=" * 55)
    print(f"  Camera: {args.camera}  (source id: {SOURCE_ID})")
    print(f"  Detector backend: {args.detector_backend}")
    print(f"  Analysis interval: {args.interval}s")
    print(f"  Observation window: {args.observation_window}s")
    print(f"  Arbiter: {args.pc_base_url + '/vision/active' if args.pc_base_url else '(none — always active)'}")
    print(f"  Latest snapshot: {args.latest_output}")
    print("  Standby until the PC arbiter switches to pi_camera.")
    print("=" * 55)

    capture = None
    out_data = []
    last_analysis_at = 0.0
    standby_announced = False

    try:
        while True:
            if not is_pi_active(args.pc_base_url):
                if capture is not None:
                    capture.release()
                    capture = None
                    smoother.clear()
                    print("[Pi Vision] standby: PC camera is active; camera released")
                elif not standby_announced:
                    print("[Pi Vision] standby: waiting for the arbiter to switch to pi_camera")
                standby_announced = True
                time.sleep(ACTIVE_POLL_SECONDS)
                continue

            if standby_announced:
                print("[Pi Vision] active: this camera is now the trusted source")
                standby_announced = False

            if capture is None:
                capture = cv2.VideoCapture(args.camera)
                if not capture.isOpened():
                    capture.release()
                    capture = None
                    snapshot_writer.write(
                        detector_status="camera_error",
                        face_detected=False,
                        error_message=f"Cannot open camera {args.camera}",
                    )
                    print(f"[WARN] Cannot open camera {args.camera}; retrying")
                    time.sleep(2)
                    continue
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                smoother.clear()

            ret, frame = capture.read()
            if not ret:
                snapshot_writer.write(
                    detector_status="camera_error",
                    face_detected=False,
                    error_message="Failed to read frame",
                )
                print("[WARN] Failed to read frame; reopening camera")
                capture.release()
                capture = None
                time.sleep(1)
                continue

            now = time.time()
            if now - last_analysis_at < args.interval:
                time.sleep(0.05)
                continue
            last_analysis_at = now

            captured_at = time.time()
            status, result, error_message = analyze_frame(frame, args.detector_backend)

            if status == "ok" and result is not None:
                dominant, confidence, smoothed_emotions = smoother.add(
                    captured_at, result.get("emotion", {})
                )
                if dominant is None:
                    status = "detector_error"
                    error_message = "DeepFace returned no valid emotion scores"
                    smoother.clear()
                else:
                    snapshot_writer.write(
                        captured_at=captured_at,
                        detector_status="ok",
                        face_detected=True,
                        dominant_emotion=dominant,
                        confidence=confidence,
                        emotions=smoothed_emotions,
                    )
                    out_data.append({
                        "timestamp": captured_at,
                        "dominant_emotion": result.get("dominant_emotion"),
                        "emotions": result.get("emotion", {}),
                    })
                    print(f"[{len(out_data):03d}] {dominant:>8s}  |  conf={confidence:.2f}")

            if status != "ok":
                smoother.clear()
                snapshot_writer.write(
                    captured_at=captured_at,
                    detector_status=status,
                    face_detected=False,
                    error_message=error_message,
                )
                if status != "no_face":
                    detail = f": {error_message}" if error_message else ""
                    print(f"[Pi Vision] status={status}{detail}")

    except KeyboardInterrupt:
        print("\n[Pi Vision] Interrupted by user")
    finally:
        if capture is not None:
            capture.release()
        if out_data:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(_json_default(out_data), f, indent=2, ensure_ascii=False)
            print(f"[Pi Vision] Saved {len(out_data)} records to {args.output}")
        else:
            print("[Pi Vision] No emotion data captured")


if __name__ == "__main__":
    main()
