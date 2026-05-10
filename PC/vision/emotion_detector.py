from deepface import DeepFace
import cv2
import json
import argparse
import time
import numpy as np
import os
import threading
import copy
from PIL import Image, ImageDraw, ImageFont


# ========== 字体路径 ==========
# Windows 字体：微软雅黑 / 宋体
FONT_PATH_WIN1 = 'C:/Windows/Fonts/msyh.ttc'
FONT_PATH_WIN2 = 'C:/Windows/Fonts/simsun.ttc'
# macOS 字体：苹方 (PingFang)
FONT_PATHS_MAC = [
    '/System/Library/Fonts/PingFang.ttc',                     
    '/System/Library/Fonts/Supplemental/Songti.ttc',          
    '/System/Library/Fonts/Supplemental/STHeiti Light.ttc',   
    '/Library/Fonts/Arial Unicode.ttf'                        
]


def load_fonts():
    """加载字体，返回 (大字体, 小字体, 颜文字字体)"""
    # 将 Mac 和 Windows 的路径都放入列表，程序会自动按顺序寻找存在的那个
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
    # 都没有就用默认字体
    print("[WARN] No Chinese font found, using default font (kaomoji may not display)")
    default = ImageFont.load_default()
    return default, default, default


# 全局加载字体
FONT_LARGE, FONT_SMALL, FONT_KAOMOJI = load_fonts()

shared_frame = None          # 存放摄像头最新的一帧画面
shared_result = None         # 存放 DeepFace 最新算出的结果
is_running = True            # 控制程序/线程是否继续运行
frame_lock = threading.Lock() # 线程锁，防止读写冲突
out_data = []                # 存放用于保存到 JSON 的所有记录

def emotion_worker(interval):
    """后台分析线程：专门负责跑 DeepFace 推理"""
    global shared_frame, shared_result, is_running, out_data
    
    while is_running:
        start_time = time.time()
        
        # 1. 安全地获取一张最新画面的拷贝
        current_frame = None
        with frame_lock:
            if shared_frame is not None:
                current_frame = copy.deepcopy(shared_frame) # 必须 copy，否则主线程更新画面会引发冲突
                
        # 2. 如果拿到了画面，开始调用分析
        if current_frame is not None:
            result = analyze_frame(current_frame)
            if result is not None:
                shared_result = result # 更新全局结果，主线程画图时会自动拿到新数据
                
                # 记录数据用于保存
                record = {
                    'timestamp': time.time(),
                    'dominant_emotion': result.get('dominant_emotion'),
                    'emotions': result.get('emotion', {})
                }
                out_data.append(record)

                # 终端打印 (可选)
                top3 = dict(sorted(record['emotions'].items(), key=lambda x: -x[1])[:3])
                print(f"[{len(out_data):03d}] {record['dominant_emotion']:>8s}  |  {top3}")
                
        # 3. 计算这一轮分析花了多长时间，动态睡眠以保持 interval 间隔
        elapsed = time.time() - start_time
        sleep_time = max(0, interval - elapsed)
        time.sleep(sleep_time)


def analyze_frame(frame):
    """分析单帧图像，返回情感结果字典，失败返回 None"""
    try:
        results = DeepFace.analyze(
            img_path=frame,
            actions=['emotion'],
            detector_backend='retinaface',
            enforce_detection=False,
            silent=True
        )
        if isinstance(results, list) and len(results) > 0:
            return results[0]
        elif isinstance(results, dict):
            return results
        else:
            return None
    except Exception:
        return None


def draw_results(frame, result):
    """用 Pillow 在画面上绘制情感信息 + 颜文字"""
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

    # ===== 左上角信息面板 =====
    x, y, w, h = 10, 10, 280, 130
    draw.rectangle([x, y, x + w, y + h], fill=(30, 30, 30))

    # 主情感
    emotion_label = f"Emotion: {dominant_emotion.upper()}"
    draw.text((x + 10, y + 8), emotion_label, fill=(0, 255, 120), font=FONT_LARGE)

    # 各情感百分比
    sorted_emotions = sorted(emotions.items(), key=lambda t: t[1], reverse=True)[:4]
    for i, (name, score) in enumerate(sorted_emotions):
        # 进度条
        bar_width = int(score * 1.5)
        draw.rectangle(
            [x + 10, y + 42 + i * 20, x + 10 + bar_width, y + 56 + i * 20],
            fill=(0, 200, 100)
        )
        draw.text((x + 10, y + 40 + i * 20), f"{name}: {score:.1f}%",
                  fill=(255, 255, 255), font=FONT_SMALL)

    # ===== 颜文字覆盖在脸上 =====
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
            # 人脸框 (用 OpenCV 画，因为要画在最终 frame 上)
            cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), (0, 255, 120), 2)

            # 颜文字位置：脸上方
            text_x = rx
            text_y = ry - 35
            if text_y < 30:
                text_y = ry + rh + 10

            # 画颜文字背景 + 文字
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
    parser.add_argument('--output', type=str, default='detections.json', help='JSON output file')
    parser.add_argument('--interval', type=float, default=0.5,
                        help='Analysis interval in seconds (default: 0.5)')
    args = parser.parse_args()

    # 打开摄像头
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {args.camera}")
        return

    # 设置分辨率
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("=" * 50)
    print("  Desktop Pet - Emotion Detector (Group 15)")
    print("=" * 50)
    print(f"  Camera: {args.camera}")
    print(f"  Analysis interval: {args.interval}s")
    print(f"  Output: {args.output}")
    print("  Press 'q' to quit | 's' to save screenshot")
    print("=" * 50)

    analyzer_thread = threading.Thread(target=emotion_worker, args=(args.interval,))
    analyzer_thread.daemon = True # 设置为守护线程，主线程死它就死
    analyzer_thread.start()

    out_data = []

    prev_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Failed to read frame")
                break
            
            with frame_lock:
                shared_frame = frame



            # 用最近一次结果绘制画面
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
        cap.release()
        cv2.destroyAllWindows()

        # 保存 JSON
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