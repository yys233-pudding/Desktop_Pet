# Emotion detection (`pc/vision`)

Run a PC-webcam emotion detector using DeepFace. In addition to the optional
history file written on exit, the detector continuously and atomically updates
the single-record `latest_emotion.json` live snapshot.

Setup

1. Create a Python virtual environment and activate it.
2. Install dependencies:

```bash
pip install -r pc/vision/requirements.txt
```

Run

```bash
python pc/vision/emotion_detector.py --camera 0 --interval 0.75 --observation-window 5 --output pc/vision/detections.json --latest-output pc/vision/latest_emotion.json
```

Without explicit CLI flags, `--interval` and `--observation-window` read
`VISION_ANALYSIS_INTERVAL_SECONDS` and
`VISION_OBSERVATION_WINDOW_SECONDS` from `.env`. Explicit CLI values win.

Press `q` to quit the live window. The script will optionally save detected emotions to the JSON file.

In another terminal, upload new snapshot sequences to the PC Server:

```powershell
python pc/vision/vision_adapter.py --input pc/vision/latest_emotion.json --server http://localhost:8001 --interval 1
```

The adapter validates the snapshot and sends it to `POST /vision/upload`.
Its default polling interval comes from `VISION_UPLOAD_INTERVAL_SECONDS`;
an explicit `--interval` value wins.
`pc/server.py` stores the latest Vision and PC usage values independently,
checks freshness, and only then builds the JSON supplied to `run_agent()`.
The LLM never reads either JSON file directly.

Live snapshot status values are:

- `ok`: a face and an emotion were detected.
- `no_face`: the current analyzed frame contains no face; old emotion fields are cleared.
- `camera_error`: the camera could not open or return a frame.
- `detector_error`: DeepFace failed for a reason other than no face.

The detector uses `enforce_detection=True`, then verifies the returned face
region and `face_confidence` (when available). This avoids treating a full
fallback image as a face. Emotion scores are averaged over a rolling five-second
window by default, while a no-face/error result is published immediately.

Notes

- On first run DeepFace may download models and take extra time.
- If you encounter GPU/TF issues, try installing a compatible `tensorflow` build for your platform.
- `detections.json` is only the session history. The live integration reads
  `latest_emotion.json` instead.
- `PCCameraSource` is the only implemented camera source. `PiCameraSource` is
  an explicit future extension point and does not stream anything yet.
