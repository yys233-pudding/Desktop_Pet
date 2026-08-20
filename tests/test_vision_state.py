import json
import os
import time

from comm.vision_state import VisionSnapshotWriter, load_vision_snapshot


def test_latest_snapshot_schema_and_atomic_replace(tmp_path):
    path = tmp_path / "latest_emotion.json"
    path.write_text('{"old": true}', encoding="utf-8")
    writer = VisionSnapshotWriter(str(path), "pc_camera", observation_window_s=5.0)

    snapshot = writer.write(
        detector_status="ok",
        face_detected=True,
        dominant_emotion="sad",
        confidence=0.83,
        emotions={"sad": 83.0, "neutral": 12.0},
        captured_at=1234.5,
    )

    assert snapshot == load_vision_snapshot(str(path))
    assert snapshot["schema_version"] == 1
    assert snapshot["source"] == "pc_camera"
    assert snapshot["sequence"] == 1
    assert snapshot["captured_at"] == 1234.5
    assert snapshot["observation_window_s"] == 5.0
    assert not os.path.exists(f"{path}.tmp")
    assert json.loads(path.read_text(encoding="utf-8"))["dominant_emotion"] == "sad"


def test_no_face_snapshot_clears_previous_emotion(tmp_path):
    path = tmp_path / "latest_emotion.json"
    writer = VisionSnapshotWriter(str(path), "pc_camera")
    writer.write(
        detector_status="ok",
        face_detected=True,
        dominant_emotion="angry",
        confidence=0.92,
        emotions={"angry": 92.0},
        captured_at=time.time(),
    )

    snapshot = writer.write(
        detector_status="no_face",
        face_detected=False,
        # Even accidental stale values must be cleared by normalization.
        dominant_emotion="angry",
        confidence=0.92,
        emotions={"angry": 92.0},
        captured_at=time.time(),
    )

    assert snapshot["sequence"] == 2
    assert snapshot["face_detected"] is False
    assert snapshot["dominant_emotion"] is None
    assert snapshot["confidence"] == 0.0
    assert snapshot["emotions"] == {}
    assert snapshot["detector_status"] == "no_face"


def test_camera_and_detector_errors_are_distinct(tmp_path):
    path = tmp_path / "latest_emotion.json"
    writer = VisionSnapshotWriter(str(path), "pc_camera")

    camera_error = writer.write(
        detector_status="camera_error",
        face_detected=False,
        error_message="camera unavailable",
    )
    detector_error = writer.write(
        detector_status="detector_error",
        face_detected=False,
        error_message="model failed",
    )

    assert camera_error["detector_status"] == "camera_error"
    assert detector_error["detector_status"] == "detector_error"
    assert detector_error["sequence"] == 2
