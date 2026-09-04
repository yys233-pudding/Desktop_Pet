from deepface import DeepFace
import cv2
import json
import argparse
import time
import numpy as np
import os
import sys
import threading
import copy
import requests
from collections import deque
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

DEFAULT_ANALYSIS_INTERVAL_SECONDS = max(
    0.0, float(os.getenv("VISION_ANALYSIS_INTERVAL_SECONDS", "0.75"))
)
DEFAULT_OBSERVATION_WINDOW_SECONDS = max(
    0.0, float(os.getenv("VISION_OBSERVATION_WINDOW_SECONDS", "5"))
)
DEFAULT_DETECTOR_BACKEND = os.getenv("VISION_DETECTOR_BACKEND", "retinaface").strip() or "retinaface"
DEFAULT_ACTIVE_URL = os.getenv(
    "VISION_ACTIVE_URL", "http://localhost:8001/vision/active"
).strip()
ACTIVE_POLL_SECONDS = max(0.5, float(os.getenv("VISION_ACTIVE_POLL_SECONDS", "2.0")))

from comm.vision_state import VisionSnapshotWriter
from pc.vision.camera_source import PCCameraSource


# ========== Font paths ==========
# Windows fonts: Microsoft YaHei / SimSun
FONT_PATH_WIN1 = 'C:/Windows/Fonts/msyh.ttc'
FONT_PATH_WIN2 = 'C:/Windows/Fonts/simsun.ttc'
# macOS fonts: PingFang
FONT_PATHS_MAC = [
    '/System/Library/Fonts/PingFang.ttc',                     
    '/System/Library/Fonts/Supplemental/Songti.ttc',          
    '/System/Library/Fonts/Supplemental/STHeiti Light.ttc',   
    '/Library/Fonts/Arial Unicode.ttf'                        
]


def load_fonts():
    """Load fonts; returns (large font, small font, kaomoji font)."""
    # List both macOS and Windows paths; the first one that exists is used
    all_paths = FONT_PATHS_MAC + [FONT_PATH_WIN1, FONT_PATH_WIN2]
    
    for path in all_paths:
        if os.path.exists(path):
            try:
                font_large = ImageFont.truetype(path, 24)
                font_small = ImageFont.truetype(path, 16)
                font_kaomoji = ImageFont.truetype(path, 28)
                print(f"[INFO] Successfully loaded font: {path}")
                return font_large, font_small, font_kaomoji
            except Exception as e:
                print(f"[WARN] Failed to load {path}: {e}")
                continue
    # Fall back to the default font if none of them exist
    print("[WARN] No Chinese font found, using default font (kaomoji may not display)")
    default = ImageFont.load_default()
    return default, default, default


# Load the fonts once at module level
FONT_LARGE, FONT_SMALL, FONT_KAOMOJI = load_fonts()

shared_frame = None          # 存放摄像头最新的一帧画面
shared_result = None         # 存放 DeepFace 最新算出的结果
is_running = True            # 控制程序/线程是否继续运行
frame_lock = threading.Lock() # 线程锁，防止读写冲突
out_data = []                # 存放用于保存到 JSON 的所有记录


# ── Failover standby gate ───────────────────────────────────────────────────
# The server's arbiter (GET /vision/active) decides which single camera may
# run. This worker polls it and sleeps (camera closed) while its own source
# is not the active one. If the server is unreachable we keep running
# (fail-open on the preferred PC camera) so standalone use still works.
_active_poll_cache = {"at": 0.0, "active": True}


def _is_self_active(active_url: str, source_id: str, default_when_unknown: bool = True) -> bool:
    if not active_url:
        return True
    now = time.time()
    if now - _active_poll_cache["at"] < ACTIVE_POLL_SECONDS:
        return _active_poll_cache["active"]
    try:
        resp = requests.get(active_url, timeout=3)
        active = resp.json().get("active_source", source_id) == source_id
    except Exception:
        active = default_when_unknown
    _active_poll_cache["at"] = now
    _active_poll_cache["active"] = active
    return active


class EmotionSmoother:
    """Small rolling average to avoid reacting to a single unstable frame."""

    def __init__(self, window_seconds):
        self.window_seconds = max(0.0, float(window_seconds))
        self.samples = deque()

    def clear(self):
        self.samples.clear()

    def add(self, captured_at, emotions):
        clean_scores = {}
        for name, score in (emotions or {}).items():
            try:
                clean_scores[str(name).lower()] = float(score)
            except (TypeError, ValueError):
                continue
        self.samples.append((captured_at, clean_scores))
        cutoff = captured_at - self.window_seconds
        while self.samples and self.samples[0][0] < cutoff:
            self.samples.popleft()

        totals = {}
        counts = {}
        for _, sample in self.samples:
            for name, score in sample.items():
                totals[name] = totals.get(name, 0.0) + score
                counts[name] = counts.get(name, 0) + 1
        averaged = {
            name: totals[name] / counts[name]
            for name in totals
            if counts[name]
        }
        if not averaged:
            return None, 0.0, {}
        dominant = max(averaged, key=averaged.get)
        confidence = max(0.0, min(averaged[dominant] / 100.0, 1.0))
        return dominant, confidence, averaged


def emotion_worker(interval, snapshot_writer, smoother, detector_backend=DEFAULT_DETECTOR_BACKEND):
    """后台分析线程：专门负责跑 DeepFace 推理"""
    global shared_frame, shared_result, is_running, out_data
    last_status = None

    while is_running:
        start_time = time.time()
        
        # 1. Safely take a copy of the latest frame
        current_frame = None
        with frame_lock:
            if shared_frame is not None:
                current_frame = copy.deepcopy(shared_frame) # must copy; otherwise the main thread's frame updates would race with us
                
        # 2. If we got a frame, run the analysis
        if current_frame is not None:
            captured_at = time.time()
            status, result, error_message = analyze_frame(current_frame, detector_backend)
            if status == "ok" and result is not None:
                shared_result = result # update the shared result; the main thread picks it up when drawing

                dominant, confidence, smoothed_emotions = smoother.add(
                    captured_at, result.get('emotion', {})
                )
                if dominant is None:
                    status = "detector_error"
                    error_message = "DeepFace returned no valid emotion scores"
                    shared_result = None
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

                # record the data for saving
                record = {
                    'timestamp': captured_at,
                    'dominant_emotion': result.get('dominant_emotion'),
                    'emotions': result.get('emotion', {})
                }
                out_data.append(record)

                # console output (optional)
                if dominant is not None:
                    top3 = dict(sorted(smoothed_emotions.items(), key=lambda x: -x[1])[:3])
                    print(f"[{len(out_data):03d}] {dominant:>8s}  |  {top3}")

            if status != "ok":
                shared_result = None
                smoother.clear()
                snapshot_writer.write(
                    captured_at=captured_at,
                    detector_status=status,
                    face_detected=False,
                    error_message=error_message,
                )
                if status != last_status:
                    detail = f": {error_message}" if error_message else ""
                    print(f"[Vision] status={status}{detail}")
            last_status = status

        # 3. Measure how long this round took and sleep just enough to keep the interval
        elapsed = time.time() - start_time
        sleep_time = max(0, interval - elapsed)
        time.sleep(sleep_time)


def _looks_like_no_face_error(exc):
    message = str(exc).lower()
    return any(phrase in message for phrase in (
        "face could not be detected",
        "face cannot be detected",
        "no face",
        "face not detected",
    ))


def _has_valid_face(result):
    """Confirm DeepFace returned a real detector result, not a fallback image."""
    if not isinstance(result, dict):
        return False
    face_confidence = result.get('face_confidence')
    if face_confidence is not None:
        try:
            if float(face_confidence) <= 0:
                return False
        except (TypeError, ValueError):
            return False
    region = result.get('region') or {}
    try:
        return int(region.get('w', 0)) > 0 and int(region.get('h', 0)) > 0
    except (TypeError, ValueError):
        return False


def analyze_frame(frame, detector_backend=DEFAULT_DETECTOR_BACKEND):
    """Return ``(status, result, error)`` for one frame.

    ``enforce_detection=True`` prevents DeepFace from classifying the whole
    image when no face exists. Region and face-confidence checks provide a
    second guard for backend-specific fallback behavior. The backend is a
    parameter so the Pi worker can share this logic with a lighter detector.
    """
    try:
        results = DeepFace.analyze(
            img_path=frame,
            actions=['emotion'],
            detector_backend=detector_backend,
            enforce_detection=True,
            silent=True
        )
        if isinstance(results, list) and len(results) > 0:
            result = results[0]
        elif isinstance(results, dict):
            result = results
        else:
            return "detector_error", None, "DeepFace returned an unexpected result"
        if not _has_valid_face(result):
            return "no_face", None, None
        return "ok", result, None
    except ValueError as exc:
        if _looks_like_no_face_error(exc):
            return "no_face", None, None
        return "detector_error", None, str(exc)
    except Exception as exc:
        return "detector_error", None, str(exc)


def draw_results(frame, result):
    """Draw the emotion info panel and a kaomoji onto the frame with Pillow."""
    if result is None:
        cv2.putText(frame, "No face detected", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return frame

    dominant_emotion = result.get('dominant_emotion', 'unknown')
    emotions = result.get('emotion', {})

    # OpenCV BGR → RGB → PIL Image
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(pil_img)

    # ===== Top-left info panel =====
    x, y, w, h = 10, 10, 280, 130
    draw.rectangle([x, y, x + w, y + h], fill=(30, 30, 30))

    # dominant emotion
    emotion_label = f"Emotion: {dominant_emotion.upper()}"
    draw.text((x + 10, y + 8), emotion_label, fill=(0, 255, 120), font=FONT_LARGE)

    # per-emotion percentages
    sorted_emotions = sorted(emotions.items(), key=lambda t: t[1], reverse=True)[:4]
    for i, (name, score) in enumerate(sorted_emotions):
        # bar
        bar_width = int(score * 1.5)
        draw.rectangle(
            [x + 10, y + 42 + i * 20, x + 10 + bar_width, y + 56 + i * 20],
            fill=(0, 200, 100)
        )
        draw.text((x + 10, y + 40 + i * 20), f"{name}: {score:.1f}%",
                  fill=(255, 255, 255), font=FONT_SMALL)

    # ===== Kaomoji overlay on the face =====
    kaomoji_map = {
        'happy':    'o(*^▽^*)o',
        'sad':      'o(╥﹏╥)o',
        'angry':    'o(￣ヘ￣o#)',
        'surprise': 'o(〃＞＿＜〃)o',
        'fear':     'o(≧口≦)o',
        'disgust':  'o(＞﹏＜)o',
        'neutral':  'o(＿ ＿)o',
    }
    kaomoji = kaomoji_map.get(dominant_emotion, 'o(?_?)o')

    region = result.get('region', {})
    if region:
        rx, ry, rw, rh = region.get('x', 0), region.get('y', 0), region.get('w', 0), region.get('h', 0)
        if all([rx, ry, rw, rh]):
            # face box (drawn with OpenCV because it goes onto the final frame)
            cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), (0, 255, 120), 2)

            # kaomoji position: above the face
            text_x = rx
            text_y = ry - 35
            if text_y < 30:
                text_y = ry + rh + 10

            # draw the kaomoji background + text
            bbox = draw.textbbox((text_x, text_y), kaomoji, font=FONT_KAOMOJI)
            draw.rectangle(bbox, fill=(0, 0, 0))
            draw.text((text_x, text_y), kaomoji, fill=(255, 255, 0), font=FONT_KAOMOJI)

    # PIL Image → RGB → OpenCV BGR
    frame_rgb = np.array(pil_img)
    frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    return frame


def main():
    global shared_frame, is_running, out_data

    parser = argparse.ArgumentParser(description='Real-time Emotion Detection for Desktop Pet')
    parser.add_argument('--camera', type=int, default=0, help='Camera index (default: 0)')
    parser.add_argument(
        '--output',
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'detections.json'),
        help='Session-history JSON output file',
    )
    parser.add_argument(
        '--latest-output',
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'latest_emotion.json'),
        help='Single-record live Vision snapshot',
    )
    parser.add_argument(
        '--interval',
        type=float,
        default=DEFAULT_ANALYSIS_INTERVAL_SECONDS,
        help='Analysis interval in seconds (default: env or 0.75)',
    )
    parser.add_argument(
        '--observation-window',
        type=float,
        default=DEFAULT_OBSERVATION_WINDOW_SECONDS,
        help='Rolling emotion averaging window in seconds (default: env or 5)',
    )
    parser.add_argument(
        '--detector-backend',
        type=str,
        default=DEFAULT_DETECTOR_BACKEND,
        help='DeepFace detector backend (default: env VISION_DETECTOR_BACKEND or retinaface)',
    )
    parser.add_argument(
        '--source-id',
        type=str,
        default=PCCameraSource.source_id,
        help='Vision snapshot source id written into latest_emotion.json',
    )
    parser.add_argument(
        '--active-url',
        type=str,
        default=DEFAULT_ACTIVE_URL,
        help='Failover arbiter URL; empty disables standby gating (always active)',
    )
    args = parser.parse_args()

    snapshot_writer = VisionSnapshotWriter(
        args.latest_output,
        source=args.source_id,
        observation_window_s=args.observation_window,
    )
    camera = PCCameraSource(args.camera)
    camera_open = camera.open()
    if not camera_open and not args.active_url:
        snapshot_writer.write(
            detector_status="camera_error",
            face_detected=False,
            error_message=f"Cannot open camera {args.camera}",
        )
        camera.close()
        print(f"[ERROR] Cannot open camera {args.camera}")
        return
    if not camera_open:
        # With an arbiter configured we may be in standby anyway; retry later.
        print(f"[WARN] Cannot open camera {args.camera} yet; will retry when active")

    print("=" * 50)
    print("  Desktop Pet - Emotion Detector (Group 15)")
    print("=" * 50)
    print(f"  Camera: {args.camera}  (source id: {args.source_id})")
    print(f"  Detector backend: {args.detector_backend}")
    print(f"  Analysis interval: {args.interval}s")
    print(f"  Observation window: {args.observation_window}s")
    print(f"  Failover arbiter: {args.active_url or '(disabled, always active)'}")
    print(f"  Output: {args.output}")
    print(f"  Latest snapshot: {args.latest_output}")
    print("  Press 'q' to quit | 's' to save screenshot")
    print("=" * 50)

    smoother = EmotionSmoother(args.observation_window)
    analyzer_thread = threading.Thread(
        target=emotion_worker,
        args=(args.interval, snapshot_writer, smoother, args.detector_backend),
    )
    analyzer_thread.daemon = True # daemon thread: it dies together with the main thread
    analyzer_thread.start()

    out_data = []

    prev_time = time.time()
    standby_announced = False

    try:
        while True:
            # Failover standby gate: exactly one camera runs at any time.
            # PC is the preferred source, so it fails open if the arbiter is
            # unreachable (standalone behaviour unchanged).
            if not _is_self_active(args.active_url, args.source_id, default_when_unknown=True):
                if camera_open:
                    camera.close()
                    camera_open = False
                    with frame_lock:
                        shared_frame = None
                    smoother.clear()
                if not standby_announced:
                    print("[Vision] standby: the other camera is active; sleeping")
                    standby_announced = True
                key = cv2.waitKey(100) & 0xFF
                if key == ord('q'):
                    print("\n[INFO] Quitting...")
                    is_running = False
                    break
                time.sleep(ACTIVE_POLL_SECONDS)
                continue

            if not camera_open:
                if not camera.open():
                    snapshot_writer.write(
                        detector_status="camera_error",
                        face_detected=False,
                        error_message=f"Cannot open camera {args.camera}",
                    )
                    print(f"[WARN] Cannot open camera {args.camera}; retrying")
                    time.sleep(2)
                    continue
                camera_open = True
                standby_announced = False
                smoother.clear()
                print("[Vision] active: this camera is now the trusted source")

            ret, frame = camera.read()
            if not ret:
                snapshot_writer.write(
                    detector_status="camera_error",
                    face_detected=False,
                    error_message="Failed to read frame",
                )
                print("[WARN] Failed to read frame")
                break
            
            with frame_lock:
                shared_frame = frame



            # draw the frame using the most recent result
            frame = draw_results(frame, shared_result)

            # FPS
            fps = 1.0 / (time.time() - prev_time + 0.001)
            prev_time = time.time()
            cv2.putText(frame, f"FPS: {fps:.0f}",
                        (frame.shape[1] - 90, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv2.imshow('Emotion Detector (Group 15)', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n[INFO] Quitting...")
                is_running = False
                break
            elif key == ord('s'):
                filename = f"screenshot_{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(filename, frame)
                print(f"[INFO] Screenshot saved: {filename}")

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user")
        is_running = False
    finally:
        is_running = False
        analyzer_thread.join(timeout=2)
        camera.close()
        cv2.destroyAllWindows()

        # save JSON
        if out_data:
            def convert(obj):
                if isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, dict):
                    return {k: convert(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert(v) for v in obj]
                return obj

            out_data = convert(out_data)
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(out_data, f, indent=2, ensure_ascii=False)
            print(f"[INFO] Saved {len(out_data)} records to {args.output}")
        else:
            print("[INFO] No emotion data captured")


if __name__ == '__main__':
    main()
