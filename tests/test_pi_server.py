import pytest
from fastapi.testclient import TestClient
from pi.server import app, SpeakRequest
from motion import motor_serial
from pi import expression_display
from comm.auth import get_secret_headers

# All POST endpoints require the X-Pet-Secret header (see auth middleware)
client = TestClient(app, headers=get_secret_headers())

def test_health_check():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "msg": "Pi Hardware Server is running"}

import subprocess

def _has_espeak() -> bool:
    """Check if espeak-ng is installed on the system (only available on Pi)"""
    try:
        result = subprocess.run(["which", "espeak-ng"], capture_output=True)
        return result.returncode == 0
    except Exception:
        return False

@pytest.mark.skipif(not _has_espeak(), reason="espeak-ng not installed (only available on Raspberry Pi)")
def test_speak():
    response = client.post("/speak", json={"text": "Hello", "tone": "friendly"})
    assert response.status_code == 200
    assert response.json()["status"] == "success"

# ── B8: TTS voice/rate parameters ───────────────────────────────────────────
# These hit the real /speak endpoint (same as test_speak above), so they follow
# the same espeak-ng skip strategy rather than mocking the TTS engine.

@pytest.mark.skipif(not _has_espeak(), reason="espeak-ng not installed (only available on Raspberry Pi)")
def test_speak_with_voice_and_rate():
    """New optional fields (edge-tts voice name + rate) are accepted."""
    response = client.post(
        "/speak",
        json={"text": "Hello", "tone": "friendly", "voice": "zh-CN-XiaoxiaoNeural", "rate": "+10%"},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "success"

@pytest.mark.skipif(not _has_espeak(), reason="espeak-ng not installed (only available on Raspberry Pi)")
def test_speak_with_invalid_rate_still_succeeds():
    """An unparseable rate (e.g. sent by an older/other PC build) must not error out;
    it is silently dropped instead (see SpeakRequest)."""
    response = client.post("/speak", json={"text": "Hello", "tone": "normal", "rate": "fast"})
    assert response.status_code == 200
    assert response.json()["status"] == "success"

@pytest.mark.skipif(not _has_espeak(), reason="espeak-ng not installed (only available on Raspberry Pi)")
def test_speak_legacy_request_without_voice_rate():
    """Old clients sending only {text, tone} (no voice/rate) keep working unchanged."""
    response = client.post("/speak", json={"text": "Hello", "tone": "normal"})
    assert response.status_code == 200
    assert response.json()["status"] == "success"

def test_speak_request_sanitizes_voice_and_rate():
    """SpeakRequest validation itself, independent of any TTS engine:
    - valid voice/rate are trimmed and pass through
    - voice is truncated to 60 chars
    - a rate that doesn't match ^[+-]\\d{1,3}%$ is silently reset to "" (not rejected)
    - omitting voice/rate defaults both to "" (backward compatible)
    """
    req = SpeakRequest(text="hi", voice="  zh-CN-XiaoxiaoNeural  ", rate=" +10% ")
    assert req.voice == "zh-CN-XiaoxiaoNeural"
    assert req.rate == "+10%"

    req_long_voice = SpeakRequest(text="hi", voice="v" * 100)
    assert req_long_voice.voice == "v" * 60

    req_bad_rate = SpeakRequest(text="hi", rate="fast")
    assert req_bad_rate.rate == ""

    req_unsigned_rate = SpeakRequest(text="hi", rate="10%")  # missing required sign
    assert req_unsigned_rate.rate == ""

    req_legacy = SpeakRequest(text="hi", tone="warning")
    assert req_legacy.voice == ""
    assert req_legacy.rate == ""

def test_move(monkeypatch):
    calls = []
    monkeypatch.setattr(
        motor_serial,
        "move",
        lambda direction, duration, speed: (
            calls.append((direction, duration, speed)) or "OK MOVE forward 128 1000"
        ),
    )
    response = client.post("/move", json={"direction": "forward", "duration": 1.0, "speed": 0.5})
    assert response.status_code == 200
    assert response.json() == {
        "status": "success",
        "action": "move",
        "direction": "forward",
        "duration": 1.0,
        "speed": 0.5,
        "esp32": "OK MOVE forward 128 1000",
    }
    assert calls == [("forward", 1.0, 0.5)]

def test_stop(monkeypatch):
    calls = []
    monkeypatch.setattr(
        motor_serial,
        "stop",
        lambda emergency=False: calls.append(emergency) or "OK STOP 1",
    )
    response = client.post("/stop", json={"emergency": True})
    assert response.status_code == 200
    assert response.json() == {
        "status": "success",
        "action": "stop",
        "emergency": True,
        "esp32": "OK STOP 1",
    }
    assert calls == [True]

def test_move_returns_503_when_esp32_is_unavailable(monkeypatch):
    def fail_move(*_args):
        raise motor_serial.MotorSerialError("serial port not found")

    monkeypatch.setattr(motor_serial, "move", fail_move)
    response = client.post(
        "/move",
        json={"direction": "left", "duration": 1.0, "speed": 0.5},
    )
    assert response.status_code == 503
    assert "serial port not found" in response.json()["detail"]

def test_stop_returns_503_when_esp32_is_unavailable(monkeypatch):
    def fail_stop(*_args):
        raise motor_serial.MotorSerialError("serial port not found")

    monkeypatch.setattr(motor_serial, "stop", fail_stop)
    response = client.post("/stop", json={"emergency": True})
    assert response.status_code == 503
    assert "serial port not found" in response.json()["detail"]

@pytest.mark.parametrize(
    "expression",
    ("happy", "sad", "angry", "neutral", "tired", "warning"),
)
def test_set_expression(expression, monkeypatch):
    displayed = []
    monkeypatch.setattr(expression_display, "display_expression", displayed.append)

    response = client.post("/set_expression", json={"type": expression})

    assert response.status_code == 200
    assert response.json() == {
        "status": "success",
        "action": "set_expression",
        "type": expression,
    }
    assert displayed == [expression]

def test_set_expression_rejects_unknown_type_without_display(monkeypatch):
    displayed = []
    monkeypatch.setattr(expression_display, "display_expression", displayed.append)

    response = client.post("/set_expression", json={"type": "confused"})

    assert response.status_code == 422
    assert displayed == []

def test_set_expression_requires_type(monkeypatch):
    displayed = []
    monkeypatch.setattr(expression_display, "display_expression", displayed.append)

    response = client.post("/set_expression", json={})

    assert response.status_code == 422
    assert displayed == []

def test_set_expression_returns_503_when_display_fails(monkeypatch):
    def fail_display(_expression):
        raise expression_display.DisplayError("framebuffer unavailable")

    monkeypatch.setattr(expression_display, "display_expression", fail_display)

    response = client.post("/set_expression", json={"type": "happy"})

    assert response.status_code == 503
    assert "framebuffer unavailable" in response.json()["detail"]

def test_warn():
    response = client.post("/warn", json={"level": "high"})
    assert response.status_code == 200
    assert response.json()["status"] == "success"

def test_comfort():
    response = client.post("/comfort", json={"emotion": "sad"})
    assert response.status_code == 200
    assert response.json()["status"] == "success"

def test_post_without_secret_rejected():
    """POST without X-Pet-Secret must be rejected by the auth middleware."""
    anon = TestClient(app)
    response = anon.post("/stop", json={"emergency": False})
    assert response.status_code == 401
