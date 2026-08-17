import pytest
from fastapi.testclient import TestClient
from pi.server import app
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

def test_move():
    response = client.post("/move", json={"direction": "forward", "duration": 1.0, "speed": 0.5})
    assert response.status_code == 200
    assert response.json()["status"] == "success"

def test_stop():
    response = client.post("/stop", json={"emergency": True})
    assert response.status_code == 200
    assert response.json()["status"] == "success"

def test_set_expression():
    response = client.post("/set_expression", json={"type": "happy"})
    assert response.status_code == 200
    assert response.json()["status"] == "success"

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
