"""PC server contract tests: DeepFace emotion enum + decision dedup.

Runs without a real LLM key (a placeholder key is enough to import the
module; run_agent is monkeypatched so no API call ever happens).
"""
import os
os.environ.setdefault("OPENAI_API_KEY", "test-key-not-real")

import copy
import json
import logging
import time

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from comm.auth import get_secret_headers
from pc import server
from pc.camera_failover import CameraFailover
from pc.server import EmotionState, _decision_signature

DEEPFACE_CLASSES = ["happy", "sad", "angry", "neutral", "fear", "disgust", "surprise"]


@pytest.mark.parametrize(
    ("dry_run", "preview", "expected"),
    [
        (True, False, "dry_run"),
        (False, True, "preview"),
        (False, False, "normal"),
        (True, True, "dry_run"),
    ],
)
def test_llm_mode_selection(dry_run, preview, expected):
    assert server.select_llm_mode(dry_run, preview) == expected


# ── Emotion contract ────────────────────────────────────────────────────────

def test_emotion_accepts_all_deepface_classes():
    for emo in DEEPFACE_CLASSES:
        EmotionState(emotion=emo, confidence=0.9, face_detected=True)


def test_emotion_rejects_values_deepface_never_outputs():
    for emo in ["tired", "stressed"]:
        with pytest.raises(ValidationError):
            EmotionState(emotion=emo, confidence=0.9, face_detected=True)


# ── Dedup signature ─────────────────────────────────────────────────────────

def _fusion() -> dict:
    return {
        "device": "raspberry_pi_01",
        "timestamp": 1000.0,
        "emotion": {"emotion": "sad", "confidence": 0.79, "face_detected": True},
        "robot": {"edge_danger": False, "obstacle_detected": False, "safe_distance_cm": 24.5},
        "usage": {"current_app": "YouTube", "continuous_time": 600.0, "today_total": 1200.0},
        "voice": {"user_speaking": False, "last_command": None},
    }


def test_signature_ignores_per_upload_jitter():
    a = _fusion()
    b = copy.deepcopy(a)
    b["timestamp"] = 1010.0
    b["emotion"]["confidence"] = 0.91
    b["robot"]["safe_distance_cm"] = 30.2
    b["usage"]["continuous_time"] = 610.0   # +10s, same 300s bucket
    assert _decision_signature(a) == _decision_signature(b)


@pytest.mark.parametrize("mutate", [
    lambda f: f["emotion"].__setitem__("emotion", "happy"),
    lambda f: f["robot"].__setitem__("edge_danger", True),
    lambda f: f["usage"].__setitem__("current_app", "VSCode"),
    lambda f: f["usage"].__setitem__("continuous_time", 1810.0),  # crosses 1800s threshold bucket
])
def test_signature_changes_on_decision_relevant_fields(mutate):
    a = _fusion()
    b = copy.deepcopy(a)
    mutate(b)
    assert _decision_signature(a) != _decision_signature(b)


# ── End-to-end dedup through /pi/upload ────────────────────────────────────

def _pi_payload(timestamp=1000.0, confidence=0.79, emotion="sad") -> dict:
    return {
        "device": "raspberry_pi_01",
        "timestamp": timestamp,
        "emotion": {"emotion": emotion, "confidence": confidence, "face_detected": True},
        "safety": {"edge_detected": False, "obstacle_detected": False, "safe_distance_cm": 24.5},
        "voice": {"user_speaking": False, "last_command": None},
    }


def test_upload_dedup_skips_jitter_but_triggers_on_real_change(monkeypatch):
    calls = []

    def fake_run_agent(state_str):
        calls.append(state_str)
        return {"tool": "noop", "args": {}, "result": ""}

    monkeypatch.setattr(server, "run_agent", fake_run_agent)
    monkeypatch.setattr(server, "LLM_DRY_RUN", False)
    monkeypatch.setattr(server, "LLM_PREVIEW_MODE", False)
    monkeypatch.setattr(server, "_pi_state", None)
    monkeypatch.setattr(server, "_pc_state", None)
    monkeypatch.setattr(server, "_vision_states", {})
    monkeypatch.setattr(server, "_failover", CameraFailover(time.time()))
    monkeypatch.setattr(server, "_last_signature", None)
    monkeypatch.setattr(server, "_last_decision_at", None)
    monkeypatch.setattr(server, "LLM_MIN_INTERVAL_SECONDS", 0.0)

    client = TestClient(server.app, headers=get_secret_headers())

    # First upload → decision
    now = time.time()
    r1 = client.post("/pi/upload", json=_pi_payload(timestamp=now))
    assert r1.status_code == 200
    assert r1.json()["msg"] == "Decision complete"
    assert len(calls) == 1

    # Jitter-only change (timestamp + confidence) → deduped, no LLM call
    r2 = client.post("/pi/upload", json=_pi_payload(timestamp=now + 0.1, confidence=0.91))
    assert r2.json()["msg"] == "no change"
    assert len(calls) == 1

    # Real change (emotion) → new decision
    r3 = client.post("/pi/upload", json=_pi_payload(timestamp=now + 0.2, emotion="happy"))
    assert r3.json()["msg"] == "Decision complete"
    assert len(calls) == 2


def _vision_payload(sequence=1, emotion="sad", captured_at=None) -> dict:
    return {
        "schema_version": 1,
        "source": "pc_camera",
        "captured_at": time.time() if captured_at is None else captured_at,
        "sequence": sequence,
        "face_detected": True,
        "dominant_emotion": emotion,
        "confidence": 0.83,
        "emotions": {emotion: 83.0},
        "observation_window_s": 5.0,
        "detector_status": "ok",
    }


def test_latest_value_fusion_uses_independent_timestamps(monkeypatch):
    monkeypatch.setattr(server, "VISION_STALE_AFTER_SECONDS", 5.0)
    monkeypatch.setattr(server, "USAGE_STALE_AFTER_SECONDS", 15.0)
    monkeypatch.setattr(server, "_pi_state", None)
    monkeypatch.setattr(server, "_vision_states", {"pc_camera": _vision_payload(captured_at=100.1)})
    monkeypatch.setattr(server, "_pc_state", {
        "device": "pc_001",
        "timestamp": 101.7,
        "app_usage": {
            "current_app": "VSCode",
            "continuous_time_minutes": 30.0,
            "today_total_time_minutes": 60.0,
        },
    })

    fusion = server._build_fusion_state(now=102.0)

    assert fusion["emotion"]["emotion"] == "sad"
    assert fusion["emotion"]["captured_at"] == 100.1
    assert fusion["emotion"]["stale"] is False
    assert fusion["usage"]["current_app"] == "VSCode"
    assert fusion["usage"]["continuous_time"] == 1800.0
    assert fusion["usage"]["captured_at"] == 101.7
    assert fusion["usage"]["stale"] is False


def test_stale_vision_is_marked_and_not_used_for_emotion(monkeypatch):
    monkeypatch.setattr(server, "VISION_STALE_AFTER_SECONDS", 5.0)
    monkeypatch.setattr(server, "_pi_state", None)
    monkeypatch.setattr(server, "_pc_state", None)
    monkeypatch.setattr(server, "_vision_states", {"pc_camera": _vision_payload(captured_at=90.0)})

    fusion = server._build_fusion_state(now=100.0)

    assert fusion["emotion"]["stale"] is True
    assert fusion["emotion"]["face_detected"] is False
    assert fusion["emotion"]["emotion"] == "neutral"
    assert fusion["emotion"]["confidence"] == 0


def test_minimum_interval_delays_changed_state_until_next_update(monkeypatch):
    calls = []
    clock = {"value": 100.0}

    monkeypatch.setattr(server, "run_agent", lambda state: calls.append(state) or {
        "tool": "noop", "args": {}, "result": ""
    })
    monkeypatch.setattr(server, "_play_action_on_pi", lambda action: None)
    monkeypatch.setattr(server.time, "monotonic", lambda: clock["value"])
    monkeypatch.setattr(server, "LLM_DRY_RUN", False)
    monkeypatch.setattr(server, "LLM_PREVIEW_MODE", False)
    monkeypatch.setattr(server, "LLM_MIN_INTERVAL_SECONDS", 5.0)
    monkeypatch.setattr(server, "_pi_state", None)
    monkeypatch.setattr(server, "_pc_state", None)
    monkeypatch.setattr(server, "_vision_states", {})
    monkeypatch.setattr(server, "_failover", CameraFailover(time.time()))
    monkeypatch.setattr(server, "_last_signature", None)
    monkeypatch.setattr(server, "_last_decision_at", None)

    client = TestClient(server.app, headers=get_secret_headers())
    first = client.post("/vision/upload", json=_vision_payload(sequence=1, emotion="sad"))
    assert first.json()["msg"] == "Decision complete"

    clock["value"] = 102.0
    gated = client.post("/vision/upload", json=_vision_payload(sequence=2, emotion="happy"))
    assert gated.json()["msg"] == "minimum interval"

    clock["value"] = 106.0
    retried = client.post("/vision/upload", json=_vision_payload(sequence=3, emotion="happy"))
    assert retried.json()["msg"] == "Decision complete"
    assert len(calls) == 2


def test_llm_dry_run_does_not_call_cloud_agent(monkeypatch, caplog):
    def must_not_run(_state):
        raise AssertionError("run_agent must not be called in dry-run")

    monkeypatch.setattr(server, "run_agent", must_not_run)
    monkeypatch.setattr(server, "preview_agent_decision", must_not_run)
    monkeypatch.setattr(
        server,
        "_play_action_on_pi",
        lambda _action: (_ for _ in ()).throw(
            AssertionError("Pi playback must not run in dry-run")
        ),
    )
    monkeypatch.setattr(server, "LLM_DRY_RUN", True)
    monkeypatch.setattr(server, "LLM_PREVIEW_MODE", True)  # dry-run precedence
    monkeypatch.setattr(server, "LLM_MIN_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(server, "_pi_state", None)
    monkeypatch.setattr(server, "_pc_state", None)
    monkeypatch.setattr(server, "_vision_states", {})
    monkeypatch.setattr(server, "_failover", CameraFailover(time.time()))
    monkeypatch.setattr(server, "_last_signature", None)
    monkeypatch.setattr(server, "_last_decision_at", None)

    caplog.set_level(logging.INFO)
    client = TestClient(server.app, headers=get_secret_headers())
    response = client.post("/vision/upload", json=_vision_payload())

    assert response.status_code == 200
    assert response.json()["msg"] == "Decision complete"
    assert response.json()["action"]["tool"] == "dry_run"
    assert "LLM INPUT (DRY RUN)" in caplog.text
    assert '"source": "pc_camera"' in caplog.text


def test_llm_preview_calls_once_without_normal_agent_or_pi(monkeypatch):
    preview_inputs = []

    def fake_preview(state_str):
        preview_inputs.append(state_str)
        return {
            "tool": "play_voice",
            "args": {"message": "welcome"},
            "result": "Preview only; tool was not executed.",
            "explanation": "Detected happy, so chose the welcome voice.",
            "explanation_source": "model",
        }

    def must_not_run(*_args, **_kwargs):
        raise AssertionError("normal agent and Pi playback must not run in preview")

    monkeypatch.setattr(server, "preview_agent_decision", fake_preview)
    monkeypatch.setattr(server, "run_agent", must_not_run)
    monkeypatch.setattr(server, "_play_action_on_pi", must_not_run)
    monkeypatch.setattr(server, "LLM_DRY_RUN", False)
    monkeypatch.setattr(server, "LLM_PREVIEW_MODE", True)
    monkeypatch.setattr(server, "LLM_MIN_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(server, "_pi_state", None)
    monkeypatch.setattr(server, "_pc_state", None)
    monkeypatch.setattr(server, "_vision_states", {})
    monkeypatch.setattr(server, "_failover", CameraFailover(time.time()))
    monkeypatch.setattr(server, "_last_signature", None)
    monkeypatch.setattr(server, "_last_decision_at", None)

    client = TestClient(server.app, headers=get_secret_headers())
    response = client.post("/vision/upload", json=_vision_payload())

    body = response.json()
    assert response.status_code == 200
    assert body["msg"] == "Decision complete"
    assert body["action"]["tool"] == "play_voice"
    assert body["action"]["args"] == {"message": "welcome"}
    assert body["action"]["explanation_source"] == "model"
    assert body["action"]["explanation"] == "Detected happy, so chose the welcome voice."
    assert len(preview_inputs) == 1
    assert json.loads(preview_inputs[0]) == body["fusion_state"]
