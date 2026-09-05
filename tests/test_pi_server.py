import pytest
from fastapi.testclient import TestClient
import pi.server as pi_server
from pi.server import app, SpeakRequest
from pi import expression_display
from pi.motion_serial import MotionCommandRejected, MotionTransportError, SerialAck
from comm.auth import get_secret_headers

# All POST endpoints require the X-Pet-Secret header (see auth middleware)
client = TestClient(app, headers=get_secret_headers())

def test_health_check():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "msg": "Pi Hardware Server is running"}


def test_motion_status_reads_live_esp32_state(monkeypatch):
    class Bridge:
        def query_status(self):
            return {
                "heading": "boot_left",
                "heading_reliable": True,
                "direction_remaining_seconds": {"right": 9.0},
            }

        def status(self):
            return {"connected": True, "protocol": "V1"}

    monkeypatch.setattr(pi_server, "_motion_bridge", Bridge())

    response = client.get("/motion/status")

    assert response.status_code == 200
    assert response.json()["hardware"]["heading"] == "boot_left"
    assert response.json()["hardware"]["direction_remaining_seconds"]["right"] == 9.0


def test_motion_boundary_configuration_is_forwarded_to_esp32(monkeypatch):
    class Bridge:
        def set_boundary(self, length, width):
            assert (length, width) == (125.0, 75.0)
            return SerialAck(
                7, "BOUNDARY", ("125.000", "75.000"),
                "OK V1 7 BOUNDARY 125.000 75.000",
            )

    monkeypatch.setattr(pi_server, "_motion_bridge", Bridge())

    response = client.post(
        "/motion/config", json={"length_seconds": 125, "width_seconds": 75}
    )

    assert response.status_code == 200
    assert response.json()["length_seconds"] == 125.0
    assert response.json()["width_seconds"] == 75.0
    assert response.json()["esp32_ack"] == "OK V1 7 BOUNDARY 125.000 75.000"


@pytest.mark.parametrize("seconds", (0, 3601))
def test_motion_boundary_rejects_out_of_range_values(seconds):
    response = client.post(
        "/motion/config", json={"length_seconds": seconds, "width_seconds": 100}
    )
    assert response.status_code == 422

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
    class Bridge:
        def move(self, direction, duration, speed, quarter_turns):
            assert (direction, duration, speed, quarter_turns) == ("forward", 1.0, 0.5, 0)
            return SerialAck(1, "MOVE", ("forward", "1.000", "0.500", "9.000", "0"),
                             "OK V1 1 MOVE forward 1.000 0.500 9.000 0")

        def status(self):
            return {"connected": True}

    monkeypatch.setattr(pi_server, "_motion_bridge", Bridge())
    response = client.post("/move", json={"direction": "forward", "duration": 1.0, "speed": 0.5})
    assert response.status_code == 200
    assert response.json() == {
        "status": "success",
        "action": "move",
        "direction": "forward",
        "duration": 1.0,
        "speed": 0.5,
        "quarter_turns": 0,
        "remaining_after_move_seconds": 9.0,
        "esp32_ack": "OK V1 1 MOVE forward 1.000 0.500 9.000 0",
    }


def test_calibrated_turn_ignores_untrusted_duration_and_speed(monkeypatch):
    class Bridge:
        def move(self, direction, duration, speed, quarter_turns):
            assert (direction, duration, speed, quarter_turns) == ("right", 2.0, 0.8, 2)
            return SerialAck(
                2,
                "MOVE",
                ("right", "2.000", "0.800", "-1.000", "2"),
                "OK V1 2 MOVE right 2.000 0.800 -1.000 2",
            )

        def status(self):
            return {"connected": True}

    monkeypatch.setattr(pi_server, "_motion_bridge", Bridge())
    monkeypatch.setattr(pi_server, "_TURN_90_SECONDS", 1.0)

    response = client.post(
        "/move",
        json={
            "direction": "right",
            "duration": 0.1,
            "speed": 0.1,
            "quarter_turns": 2,
        },
    )

    assert response.status_code == 200
    assert response.json()["duration"] == 2.0
    assert response.json()["speed"] == 0.8
    assert response.json()["remaining_after_move_seconds"] is None

def test_stop(monkeypatch):
    class Bridge:
        def stop(self, emergency):
            assert emergency is True
            return SerialAck(2, "STOP", ("1",), "OK V1 2 STOP 1")

    monkeypatch.setattr(pi_server, "_motion_bridge", Bridge())
    response = client.post("/stop", json={"emergency": True})
    assert response.status_code == 200
    assert response.json() == {
        "status": "success",
        "action": "stop",
        "emergency": True,
        "esp32_ack": "OK V1 2 STOP 1",
    }


def test_move_returns_409_when_direction_budget_is_exhausted(monkeypatch):
    class Bridge:
        def move(self, *_args):
            raise MotionCommandRejected(
                "DIRECTION_BUDGET_EXHAUSTED",
                "ERR V1 3 DIRECTION_BUDGET_EXHAUSTED forward",
            )

        def status(self):
            return {"connected": True}

    monkeypatch.setattr(pi_server, "_motion_bridge", Bridge())
    response = client.post("/move", json={"direction": "forward"})

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "direction_budget_exhausted"


def test_move_returns_503_when_esp32_is_unavailable(monkeypatch):
    class Bridge:
        def move(self, *_args):
            raise MotionTransportError("ESP32 ACK timeout after 1.00s")

        def status(self):
            return {"connected": False, "last_error": "ACK timeout"}

    monkeypatch.setattr(pi_server, "_motion_bridge", Bridge())
    response = client.post("/move", json={"direction": "right"})

    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "esp32_unavailable"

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
