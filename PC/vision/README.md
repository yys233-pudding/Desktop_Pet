# Emotion detection (PC/vision)

Run a simple webcam-based emotion detector using DeepFace.

Setup

1. Create a Python virtual environment and activate it.
2. Install dependencies:

```bash
pip install -r PC/vision/requirements.txt
```

Run

```bash
python PC/vision/emotion_detector.py --camera 0 --output detections.json
```

Press `q` to quit the live window. The script will optionally save detected emotions to the JSON file.

Notes

- On first run DeepFace may download models and take extra time.
- If you encounter GPU/TF issues, try installing a compatible `tensorflow` build for your platform.
