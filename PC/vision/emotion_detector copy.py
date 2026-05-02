from deepface import DeepFace
import cv2
import json
import argparse
import time


def analyze_frame(frame):
    try:
        result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
        # DeepFace 返回的是列表，取第一个元素（人脸检测结果）
        if isinstance(result, list) and len(result) > 0:
            return result[0]
        elif isinstance(result, dict):
            return result
        else:
            return None
    except Exception:
        return None


def draw_results(frame, result):
    if not result:
        return frame
    x, y, w, h = 10, 10, 260, 110
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 0, 0), -1)
    alpha = 0.6
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    emotion = result.get('dominant_emotion', '')
    emotions = result.get('emotion', {})
    cv2.putText(frame, f"Emotion: {emotion}", (x + 10, y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    y0 = y + 55
    for i, (k, v) in enumerate(sorted(emotions.items(), key=lambda t: -t[1])[:4]):
        cv2.putText(frame, f"{k}: {int(v)}%", (x + 10, y0 + i * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return frame


def main():
    parser = argparse.ArgumentParser(description='Real-time emotion detection with DeepFace')
    parser.add_argument('--camera', type=int, default=0, help='Camera device index')
    parser.add_argument('--output', type=str, default=None, help='Optional JSON output file for detections')
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print('Cannot open camera')
        return

    out_data = []
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            result = analyze_frame(frame)
            if result:
                ts = time.time()
                out_data.append({'ts': ts, 'dominant_emotion': result.get('dominant_emotion'), 'emotion': result.get('emotion')})
            frame = draw_results(frame, result)
            cv2.imshow('Emotion Detector', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(out_data, f, indent=2, ensure_ascii=False)
            print('Saved output to', args.output)


if __name__ == '__main__':
    main()
