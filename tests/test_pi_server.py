import pytest
from fastapi.testclient import TestClient
from pi.server import app

client = TestClient(app)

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
