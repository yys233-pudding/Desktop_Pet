"""Privacy gates, Do-Not-Disturb and reminder cooldown (docs/console_api.md §2).

Every gate must be enforced on the server, not merely hidden in the console UI,
so each test drives the real endpoint / tool with the settings flipped.
conftest.py isolates console_state's files and in-memory state per test.
"""
import os
os.environ.setdefault("OPENAI_API_KEY", "test-key-not-real")

import time

import pytest
from fastapi.testclient import TestClient

from comm.auth import get_secret_headers
from pc import console_state as cs
from pc import server, tools
from pc import sequence


# ── Fixtures & helpers ──────────────────────────────────────────────────────

@pytest.fixture
def client(monkeypatch, tmp_path):
    """Clean server globals + a throwaway chat-history file (the real one
    lives in the repo root and must not be touched by tests)."""
    monkeypatch.setattr(server, "_HISTORY_FILE", str(tmp_path / "chat_history.json"))
    monkeypatch.setattr(server, "_chat_history", [])
    monkeypatch.setattr(server, "_pi_state", None)
    monkeypatch.setattr(server, "_pc_state", None)
    monkeypatch.setattr(server, "_last_signature", None)
    return TestClient(server.app, headers=get_secret_headers())


def _pi_payload(timestamp=None, emotion="sad", edge=False) -> dict:
    # Fresh by default: the fusion staleness windows (VISION/USAGE_STALE_AFTER)
    # null out emotion/usage whose captured_at is in the past.
    if timestamp is None:
        timestamp = time.time()
    return {
        "device": "raspberry_pi_01",
        "timestamp": timestamp,
        "emotion": {"emotion": emotion, "confidence": 0.9, "face_detected": True},
        "safety": {"edge_detected": edge, "obstacle_detected": False, "safe_distance_cm": 24.5},
        "voice": {"user_speaking": False, "last_command": None},
    }


def _spy_on_agent(monkeypatch, action: dict | None = None) -> list:
    """Replace run_agent with a counter; returns the list of calls."""
    calls: list[str] = []

    def fake_run_agent(state_str):
        calls.append(state_str)
        return action or {"tool": "noop", "args": {}, "result": "", "path": ["llm"]}

    monkeypatch.setattr(server, "run_agent", fake_run_agent)
    return calls


class _OkResponse:
    """Stand-in for a reachable Pi."""
    status_code = 200
    text = "ok"


# ── B1: voice gate ──────────────────────────────────────────────────────────

def test_voice_endpoint_respects_voice_gate(client, monkeypatch):
    def fake_run_chat(text, history, state):
        action = {"tool": "noop", "args": {}, "result": "", "speak_text": "hi", "path": ["llm"]}
        return action, list(history) + [{"role": "assistant", "content": "hi"}]

    monkeypatch.setattr(server, "run_chat", fake_run_chat)

    cs.update_settings({"voice_enabled": False})
    blocked = client.post("/voice", json={"text": "你好"})
    assert blocked.status_code == 403
    assert "voice disabled" in blocked.json()["msg"]

    cs.update_settings({"voice_enabled": True})
    allowed = client.post("/voice", json={"text": "你好"})
    assert allowed.status_code == 200
    assert allowed.json()["speak_text"] == "hi"

    # Chat is user-initiated: logged for the console, never cooldown-suppressed
    latest = cs.get_decisions(5)[0]
    assert latest["source"] == "chat"
    assert latest["suppressed"] is False
    assert "你好" in latest["trigger"]


def test_transcribe_respects_voice_gate(client):
    cs.update_settings({"voice_enabled": False})
    blocked = client.post("/transcribe", json={"audio": "AAAA"})
    assert blocked.status_code == 403
    assert "voice disabled" in blocked.json()["msg"]


def test_sequence_blocks_chat_but_voice_stop_remains_available(client, monkeypatch):
    aborted = []

    class EmergencyTool:
        @staticmethod
        def invoke(args):
            assert args == {}
            return "emergency stop executed"

    monkeypatch.setattr(sequence, "is_sequence_active", lambda: True)
    monkeypatch.setattr(
        sequence,
        "abort_sequence",
        lambda reason, stop_robot: aborted.append((reason, stop_robot)) or True,
    )
    monkeypatch.setattr(tools, "emergency_stop", EmergencyTool())

    busy = client.post("/voice", json={"text": "Tell me a joke", "language": "en"})
    stopped = client.post("/voice", json={"text": "Emergency stop", "language": "en"})

    assert busy.status_code == 423
    assert stopped.status_code == 200
    assert stopped.json()["action"]["tool"] == "emergency_stop"
    assert stopped.json()["speak_text"] == "Stopped."
    assert aborted == [("voice_stop", False)]


def test_sequence_does_not_block_transcription_safety_channel(client, monkeypatch):
    """STT must remain reachable so a spoken stop can reach /voice."""
    monkeypatch.setattr(sequence, "is_sequence_active", lambda: True)
    response = client.post("/transcribe", json={})
    assert response.status_code == 400
    assert response.json()["msg"] == "audio must not be empty"


# ── B1: camera gate ─────────────────────────────────────────────────────────

def test_camera_gate_hides_emotion_from_the_llm(monkeypatch):
    monkeypatch.setattr(server, "_pi_state", {
        "device": "raspberry_pi_01",
        "timestamp": time.time(),  # fresh: staleness windows null out old data
        "emotion": {"emotion": "sad", "confidence": 0.9, "face_detected": True},
        "safety": {"edge_detected": False, "obstacle_detected": False, "safe_distance_cm": 24.5},
        "voice": {"user_speaking": False, "last_command": None},
    })
    monkeypatch.setattr(server, "_pc_state", None)

    assert server._build_fusion_state()["emotion"]["emotion"] == "sad"

    cs.update_settings({"camera_enabled": False})
    gated = server._build_fusion_state()["emotion"]
    # The vision-era emotion block carries freshness metadata; the gate's
    # contract is the semantic subset plus an explicit disabled marker.
    assert gated["emotion"] == "neutral"
    assert gated["confidence"] == 0
    assert gated["face_detected"] is False
    assert gated["detector_status"] == "disabled"


# ── B1: movement gate ───────────────────────────────────────────────────────

def test_move_gate_blocks_movement_but_never_the_stops(monkeypatch):
    monkeypatch.setattr(tools.requests, "post", lambda *args, **kwargs: _OkResponse())
    cs.update_settings({"move_enabled": False})

    assert tools.move_forward.invoke({"duration": 1, "speed": 0.5}).startswith(
        "FAILED: movement disabled"
    )
    assert tools.turn_left.invoke({}).startswith(
        "FAILED: movement disabled"
    )
    assert tools.turn_around.invoke({}).startswith(
        "FAILED: movement disabled"
    )
    # Safety tools are unconditional
    assert tools.emergency_stop.invoke({}) == "emergency stop executed"
    assert tools.stop_robot.invoke({}) == "stopped"

    cs.update_settings({"move_enabled": True})
    assert tools.move_forward.invoke({"duration": 1, "speed": 0.5}) == "moving forward for 1.0s"


def test_turn_around_uses_safe_defaults(monkeypatch):
    sent = {}

    def fake_post(url, json, **kwargs):
        sent["url"] = url
        sent["json"] = json
        return _OkResponse()

    monkeypatch.setattr(tools.requests, "post", fake_post)
    cs.update_settings({"move_enabled": True})

    assert tools.turn_around.invoke({}) == "turning left for 2.0s"
    assert sent["url"].endswith("/move")
    assert sent["json"] == {
        "direction": "left",
        "duration": 2.0,
        "speed": 0.8,
        "quarter_turns": 2,
    }


def test_forward_uses_consistent_voice_defaults(monkeypatch):
    sent = {}

    def fake_post(url, json, **kwargs):
        sent["json"] = json
        return _OkResponse()

    monkeypatch.setattr(tools.requests, "post", fake_post)
    cs.update_settings({"move_enabled": True})

    assert tools.move_forward.invoke({}) == "moving forward for 2.0s"
    assert sent["json"] == {
        "direction": "forward",
        "duration": 2.0,
        "speed": 0.8,
    }


def test_left_and_right_use_consistent_turn_defaults(monkeypatch):
    sent = []

    def fake_post(url, json, **kwargs):
        sent.append(json)
        return _OkResponse()

    monkeypatch.setattr(tools.requests, "post", fake_post)
    cs.update_settings({"move_enabled": True})

    assert tools.turn_left.invoke({}) == "turning left for 1.0s"
    assert tools.turn_right.invoke({}) == "turning right for 1.0s"
    assert sent == [
        {"direction": "left", "duration": 1.0, "speed": 0.8, "quarter_turns": 1},
        {"direction": "right", "duration": 1.0, "speed": 0.8, "quarter_turns": 1},
    ]


def test_spin_uses_four_calibrated_quarter_turns(monkeypatch):
    sent = {}

    def fake_post(url, json, **kwargs):
        sent.update(json)
        return _OkResponse()

    monkeypatch.setattr(tools.requests, "post", fake_post)
    cs.update_settings({"move_enabled": True})

    assert tools.spin.invoke({"direction": "right"}) == "turning right for 4.0s"
    assert sent == {
        "direction": "right",
        "duration": 4.0,
        "speed": 0.8,
        "quarter_turns": 4,
    }


# ── C2: Do Not Disturb ──────────────────────────────────────────────────────

def test_dnd_skips_sensor_decisions_but_not_edge_danger(client, monkeypatch):
    calls = _spy_on_agent(monkeypatch)
    cs.dnd_snooze(60)

    quiet = client.post("/pi/upload", json=_pi_payload())
    assert "dnd" in quiet.json()["msg"]
    assert calls == []

    # Emergency path is never blocked
    danger = client.post("/pi/upload", json=_pi_payload(timestamp=1002.0, edge=True))
    assert danger.json()["msg"] == "Decision complete"
    assert len(calls) == 1


# ── C1: same-category reminder cooldown ─────────────────────────────────────

def test_repeat_reminder_is_suppressed_by_cooldown(client, monkeypatch):
    played = []
    monkeypatch.setattr(server, "_play_action_on_pi", played.append)
    _spy_on_agent(monkeypatch, action={
        "tool": "play_voice", "args": {"message": "sit_60"},
        "result": "Please take a short break.", "speak_text": "",
        "path": ["llm", "play_voice", "llm"],
    })

    client.post("/pi/upload", json=_pi_payload(emotion="sad"))
    client.post("/pi/upload", json=_pi_payload(timestamp=1002.0, emotion="happy"))

    newest, previous = cs.get_decisions(5)[:2]
    assert previous["suppressed"] is False
    assert newest["suppressed"] is True
    assert "cooldown sit_60" in newest["suppress_reason"]
    assert len(played) == 1   # the suppressed reminder is never spoken


# ── Settings changes must reset the decision dedup signature ────────────────

def test_settings_change_lets_the_same_state_decide_again(client, monkeypatch):
    calls = _spy_on_agent(monkeypatch)
    payload = _pi_payload()

    assert client.post("/pi/upload", json=payload).json()["msg"] == "Decision complete"
    assert client.post("/pi/upload", json=payload).json()["msg"] == "no change"
    assert len(calls) == 1

    cs.update_settings({"reminder_cooldown_min": 5})

    assert client.post("/pi/upload", json=payload).json()["msg"] == "Decision complete"
    assert len(calls) == 2
