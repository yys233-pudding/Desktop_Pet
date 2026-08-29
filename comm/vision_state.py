"""Shared helpers for the device-independent Vision snapshot contract.

The live snapshot is local IPC only.  Network callers should validate it and
POST it to the PC server's ``/vision/upload`` endpoint; the LLM never reads the
file directly.
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any


SCHEMA_VERSION = 1
DEEPFACE_EMOTIONS = {
    "happy", "sad", "angry", "neutral", "fear", "disgust", "surprise",
}
DETECTOR_STATUSES = {"ok", "no_face", "camera_error", "detector_error"}


class VisionSnapshotError(ValueError):
    """Raised when a snapshot cannot be normalized to the shared contract."""


def _finite_float(value: Any, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise VisionSnapshotError(f"{field} must be a number") from exc
    if not math.isfinite(number):
        raise VisionSnapshotError(f"{field} must be finite")
    return number


def normalize_vision_snapshot(
    payload: Any,
    *,
    default_source: str = "unknown_camera",
    allow_legacy: bool = True,
) -> dict:
    """Validate and normalize a live or legacy DeepFace record.

    ``allow_legacy`` keeps the old ``detections.json``/Pi uploader path working
    while all newly written live snapshots use schema version 1.
    """
    if isinstance(payload, list):
        if not allow_legacy or not payload:
            raise VisionSnapshotError("snapshot history is empty or unsupported")
        payload = payload[-1]
    if not isinstance(payload, dict):
        raise VisionSnapshotError("snapshot must be a JSON object")

    is_legacy = "schema_version" not in payload
    if is_legacy and not allow_legacy:
        raise VisionSnapshotError("schema_version is required")

    schema_version = payload.get("schema_version", SCHEMA_VERSION)
    if schema_version != SCHEMA_VERSION:
        raise VisionSnapshotError(f"unsupported schema_version: {schema_version}")

    source = str(payload.get("source") or default_source).strip()
    if not source:
        raise VisionSnapshotError("source must not be empty")

    captured_at = _finite_float(
        payload.get("captured_at", payload.get("timestamp", 0)), "captured_at"
    )
    if captured_at < 0:
        raise VisionSnapshotError("captured_at must be >= 0")

    raw_sequence = payload.get("sequence", 0)
    if isinstance(raw_sequence, bool):
        raise VisionSnapshotError("sequence must be an integer")
    try:
        sequence = int(raw_sequence)
    except (TypeError, ValueError) as exc:
        raise VisionSnapshotError("sequence must be an integer") from exc
    if sequence < 0:
        raise VisionSnapshotError("sequence must be >= 0")

    dominant = payload.get("dominant_emotion")
    if dominant is None and isinstance(payload.get("emotion"), str):
        dominant = payload["emotion"]
    if dominant is not None:
        dominant = str(dominant).strip().lower()
        if dominant not in DEEPFACE_EMOTIONS:
            raise VisionSnapshotError(f"unsupported dominant_emotion: {dominant}")

    raw_emotions = payload.get("emotions", {})
    if not isinstance(raw_emotions, dict):
        raise VisionSnapshotError("emotions must be an object")
    emotions = {}
    for name, value in raw_emotions.items():
        normalized_name = str(name).strip().lower()
        if normalized_name not in DEEPFACE_EMOTIONS:
            continue
        score = _finite_float(value, f"emotions.{normalized_name}")
        emotions[normalized_name] = max(0.0, min(score, 100.0))

    raw_confidence = payload.get("confidence")
    if raw_confidence is None and dominant is not None:
        raw_confidence = emotions.get(dominant, 0.0)
    confidence = _finite_float(raw_confidence or 0.0, "confidence")
    if confidence > 1.0:
        confidence /= 100.0
    confidence = max(0.0, min(confidence, 1.0))

    face_detected = payload.get("face_detected")
    if face_detected is None:
        face_confidence = payload.get("face_confidence")
        if face_confidence is not None:
            face_detected = _finite_float(face_confidence, "face_confidence") > 0
        else:
            # Compatibility with historical records that only stored a valid
            # dominant emotion. New snapshots always contain the explicit flag.
            face_detected = dominant is not None
    face_detected = bool(face_detected)

    detector_status = str(
        payload.get("detector_status") or ("ok" if face_detected else "no_face")
    ).strip().lower()
    if detector_status not in DETECTOR_STATUSES:
        raise VisionSnapshotError(f"unsupported detector_status: {detector_status}")

    if detector_status != "ok" or not face_detected:
        face_detected = False
        dominant = None
        confidence = 0.0
        emotions = {}
    elif dominant is None:
        raise VisionSnapshotError("dominant_emotion is required when a face is detected")

    observation_window_s = _finite_float(
        payload.get("observation_window_s", 0.0), "observation_window_s"
    )
    if observation_window_s < 0:
        raise VisionSnapshotError("observation_window_s must be >= 0")

    normalized = {
        "schema_version": SCHEMA_VERSION,
        "source": source,
        "captured_at": captured_at,
        "sequence": sequence,
        "face_detected": face_detected,
        "dominant_emotion": dominant,
        "confidence": confidence,
        "emotions": emotions,
        "observation_window_s": observation_window_s,
        "detector_status": detector_status,
    }
    error_message = payload.get("error_message")
    if error_message:
        normalized["error_message"] = str(error_message)[:500]
    return normalized


def atomic_write_json(path: str, payload: dict) -> None:
    """Write JSON beside its destination and atomically replace the old file."""
    absolute_path = os.path.abspath(path)
    directory = os.path.dirname(absolute_path)
    os.makedirs(directory, exist_ok=True)
    temp_path = f"{absolute_path}.tmp"
    with open(temp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp_path, absolute_path)


class VisionSnapshotWriter:
    """Sequence-aware writer for the single-record live Vision snapshot."""

    def __init__(self, path: str, source: str, observation_window_s: float = 0.0):
        self.path = path
        self.source = source
        self.observation_window_s = observation_window_s
        self.sequence = 0

    def write(
        self,
        *,
        detector_status: str,
        face_detected: bool,
        dominant_emotion: str | None = None,
        confidence: float = 0.0,
        emotions: dict | None = None,
        captured_at: float | None = None,
        error_message: str | None = None,
    ) -> dict:
        self.sequence += 1
        payload = {
            "schema_version": SCHEMA_VERSION,
            "source": self.source,
            "captured_at": time.time() if captured_at is None else captured_at,
            "sequence": self.sequence,
            "face_detected": face_detected,
            "dominant_emotion": dominant_emotion,
            "confidence": confidence,
            "emotions": emotions or {},
            "observation_window_s": self.observation_window_s,
            "detector_status": detector_status,
        }
        if error_message:
            payload["error_message"] = error_message
        normalized = normalize_vision_snapshot(payload, allow_legacy=False)
        atomic_write_json(self.path, normalized)
        return normalized


def load_vision_snapshot(path: str, *, default_source: str = "unknown_camera") -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return normalize_vision_snapshot(payload, default_source=default_source)


def emotion_state_from_snapshot(
    snapshot: dict,
    *,
    max_age_seconds: float = 30.0,
    now: float | None = None,
) -> dict:
    """Convert a standardized snapshot to the legacy PiData emotion shape."""
    fallback = {"emotion": "neutral", "confidence": 0.0, "face_detected": False}
    normalized = normalize_vision_snapshot(snapshot)
    current_time = time.time() if now is None else now
    captured_at = normalized["captured_at"]
    if (
        max_age_seconds > 0
        and captured_at > 0
        and current_time - captured_at > max_age_seconds
    ):
        return fallback
    if normalized["detector_status"] != "ok" or not normalized["face_detected"]:
        return fallback
    return {
        "emotion": normalized["dominant_emotion"],
        "confidence": normalized["confidence"],
        "face_detected": True,
    }
