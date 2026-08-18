# Emotion detection (`pc/vision`)

Run a webcam-based emotion detector using DeepFace. In addition to the
optional history file written on exit, the detector continuously and
atomically updates `latest_emotion.json` for the Raspberry Pi uploader.

Setup

1. Create a Python virtual environment and activate it.
2. Install dependencies:

```bash
pip install -r pc/vision/requirements.txt
```

Run

```bash
python pc/vision/emotion_detector.py --camera 0 \
  --output detections.json \
  --latest-output pc/vision/latest_emotion.json
```

Press `q` to quit the live window. The script will optionally save detected emotions to the JSON file.

In another terminal, point the Pi uploader at the same live file:

```bash
VISION_JSON_PATH="$PWD/pc/vision/latest_emotion.json" \
PC_BASE_URL="http://<PC_IP>:8001" \
python pi/comm/pi_post.py
```

`pi_post.py` converts the DeepFace percentage for `dominant_emotion` to a
`0..1` confidence value and sends the complete `PiData` payload to
`POST /pi/upload`. Results older than 30 seconds are treated as no face. Set
`VISION_MAX_AGE_SECONDS` to change that timeout (or `0` to disable it while
testing a static file).

Notes

- On first run DeepFace may download models and take extra time.
- If you encounter GPU/TF issues, try installing a compatible `tensorflow` build for your platform.
- `detections.json` is only the session history. The live integration reads
  `latest_emotion.json` instead.
