"""Pi /speak: pre-rendered clips are played only when key, text and profile all match."""

import json

import pytest
from fastapi.testclient import TestClient

from comm.auth import get_secret_headers
from pi import server
from pi.server import SpeakRequest

client = TestClient(server.app, headers=get_secret_headers())


@pytest.fixture
def library(tmp_path, monkeypatch):
    """A one-clip library rendered with the default (baymax) profile, plus recording fakes."""
    manifest = {"profile": "baymax", "tone": "friendly",
                "clips": {"welcome": {"text": "Welcome back!", "file": "welcome.wav"}}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "welcome.wav").write_bytes(b"RIFF")
    monkeypatch.setattr(server, "VOICE_LIBRARY_DIR", str(tmp_path))
    monkeypatch.setattr(server, "_manifest_cache", {"mtime": None, "data": {}})
    monkeypatch.delenv("TTS_PROFILE", raising=False)

    played, synthesized = [], []
    monkeypatch.setattr(server, "_play_clip", lambda path: played.append(path))
    monkeypatch.setattr(server, "_tts",
                        lambda text, tone, voice="", rate="", language="en": synthesized.append(text) or {"status": "success", "engine": "fake"})
    return {"dir": tmp_path, "played": played, "synthesized": synthesized, "manifest": manifest}


def _speak(**body):
    return client.post("/speak", json={"text": "Welcome back!", "tone": "friendly", **body})


def test_matching_clip_is_played_instead_of_live_tts(library):
    response = _speak(voice_key="welcome")
    assert response.status_code == 200
    assert response.json()["engine"] == "voice-library"
    assert library["played"] == [str(library["dir"] / "welcome.wav")]
    assert library["synthesized"] == []


def test_text_drift_falls_back_to_live_tts(library):
    response = client.post("/speak", json={"text": "Welcome home!", "tone": "friendly", "voice_key": "welcome"})
    assert response.json()["engine"] == "fake"
    assert library["played"] == []


def test_console_voice_override_bypasses_the_library(library):
    assert _speak(voice_key="welcome", voice="en-US-AriaNeural").json()["engine"] == "fake"
    assert _speak(voice_key="welcome", rate="+10%").json()["engine"] == "fake"
    assert library["played"] == []


def test_profile_mismatch_bypasses_the_library(library, monkeypatch):
    monkeypatch.setenv("TTS_PROFILE", "rocky")
    assert _speak(voice_key="welcome").json()["engine"] == "fake"


def test_tone_mismatch_bypasses_the_library(library):
    """The manifest records the tone the clips were rendered with (friendly here)."""
    response = client.post("/speak", json={"text": "Welcome back!", "tone": "warning", "voice_key": "welcome"})
    assert response.json()["engine"] == "fake"
    assert library["played"] == []


def test_missing_clip_file_and_unknown_key_fall_back(library):
    (library["dir"] / "welcome.wav").unlink()
    assert _speak(voice_key="welcome").json()["engine"] == "fake"
    assert _speak(voice_key="no_such_key").json()["engine"] == "fake"


def test_playback_failure_falls_back_to_live_tts(library, monkeypatch):
    def broken(path):
        raise RuntimeError("aplay: device busy")

    monkeypatch.setattr(server, "_play_clip", broken)
    assert _speak(voice_key="welcome").json()["engine"] == "fake"
    assert library["synthesized"] == ["Welcome back!"]


def test_voice_key_is_sanitized_to_a_safe_file_name():
    assert SpeakRequest(text="x", voice_key="Welcome").voice_key == "welcome"
    assert SpeakRequest(text="x", voice_key="../etc/passwd").voice_key == ""
    assert SpeakRequest(text="x", voice_key="a" * 40).voice_key == ""
    assert SpeakRequest(text="x").voice_key == ""
    assert SpeakRequest(text="x", voice_key=None).voice_key == ""
    assert SpeakRequest(text="x", voice=None).voice == ""


def test_the_clip_library_still_matches_on_text_when_a_language_is_sent(library):
    """The language never enters the clip lookup: the recorded text is the key."""
    assert _speak(voice_key="welcome", language="en").json()["engine"] == "voice-library"
    assert library["played"] == [str(library["dir"] / "welcome.wav")]


def test_manifest_is_reloaded_when_it_changes(library):
    assert _speak(voice_key="welcome").json()["engine"] == "voice-library"
    manifest = library["manifest"]
    manifest["clips"]["welcome"]["text"] = "Something else"
    path = library["dir"] / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    import os, time
    os.utime(path, (time.time() + 5, time.time() + 5))   # force a newer mtime
    assert _speak(voice_key="welcome").json()["engine"] == "fake"
