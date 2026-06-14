"""
simulate_upload.py
==================
模拟树莓派上传情绪数据到 PC Server。
读取 emotion_detector.py 的 JSON 输出或直接调 DeepFace，
定时 POST 到 /pi/upload，让 LLM 能根据情绪做决策。
"""
import json
import time
import requests
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 配置
PC_SERVER = "http://localhost:8001"
SECRET = "desktop-pet-dev-secret-2026"
INTERVAL = 2.0  # 每 2 秒上传一次

def convert_to_serializable(obj):
    """递归转换 numpy 类型为 Python 原生类型"""
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(item) for item in obj]
    return obj


def upload_emotion(emotion: str, confidence: float, face_detected: bool = True):
    """上传情绪数据到 PC Server"""
    payload = {
        "device": "vision_simulator",
        "timestamp": time.time(),
        "emotion": {
            "emotion": emotion,
            "confidence": confidence,
            "confidence": confidence,  # numpy.float32 会在后面转换
            "face_detected": face_detected
        },
        "safety": {
            "edge_detected": False,
            "obstacle_detected": False,
            "safe_distance_cm": 50.0
        },
        "voice": {
            "user_speaking": False,
            "last_command": None
        }
    }
    
    # 转换 numpy 类型为 Python 原生类型
    serializable_payload = convert_to_serializable(payload)
    
    headers = {
        "X-Pet-Secret": SECRET,
        "Content-Type": "application/json"
    }

    try:
        resp = requests.post(
            f"{PC_SERVER}/pi/upload",
            json=serializable_payload,
            headers=headers,
            timeout=5
        )
        if resp.status_code == 200:
            data = resp.json()
            action = data.get("action", {})
            tool = action.get("tool", "noop")
            result = action.get("result", "")
            print(f"  ✅ 上传成功 | 情绪: {emotion} | LLM 决策: {tool} | 结果: {result[:50]}")
            return data
        else:
            print(f"  ❌ HTTP {resp.status_code}: {resp.text[:100]}")
            return None
    except requests.ConnectionError:
        print(f"  ❌ PC Server 未启动 ({PC_SERVER})")
        return None
    except Exception as e:
        print(f"  ❌ 上传失败: {e}")
        return None


def main():
    print("=" * 50)
    print("  模拟情绪数据上传器")
    print(f"  目标: {PC_SERVER}/pi/upload")
    print(f"  间隔: {INTERVAL}s")
    print("=" * 50)

    # 尝试导入 emotion_detector
    try:
        from vision.emotion_detector import analyze_frame
        import cv2
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ 摄像头打不开，改用测试模式")
            # 测试模式：循环发送不同情绪
            test_emotions = ["happy", "neutral", "sad", "surprise", "angry"]
            i = 0
            while True:
                emotion = test_emotions[i % len(test_emotions)]
                confidence = np.float32(0.85)  # 模拟 numpy 类型
                upload_emotion(emotion, confidence)
                i += 1
                time.sleep(INTERVAL)
            return
        
        print("📷 摄像头已打开，按 q 退出")
        last_upload = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            cv2.imshow("Emotion Uploader", frame)
            
            now = time.time()
            if now - last_upload >= INTERVAL:
                result = analyze_frame(frame)
                if result:
                    emotion = result.get("dominant_emotion", "neutral")
                    emotions = result.get("emotion", {})
                    confidence = emotions.get(emotion, 0) / 100.0
                    upload_emotion(emotion, confidence)
                last_upload = now
            
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        
    except ImportError as e:
        print(f"⚠️ 无法导入 vision 模块: {e}")
        print("使用测试模式循环发送情绪...")
        # 测试模式：不需要摄像头
        test_emotions = ["happy", "neutral", "sad", "tired", "angry", "stressed"]
        i = 0
        while True:
            emotion = test_emotions[i % len(test_emotions)]
            confidence = np.float32(0.85)  # 模拟 numpy 类型
            upload_emotion(emotion, confidence)
            i += 1
            time.sleep(INTERVAL)


if __name__ == "__main__":
    main()