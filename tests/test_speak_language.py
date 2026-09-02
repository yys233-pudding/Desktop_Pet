"""Pi /speak: the reply is spoken in its own language, with a voice that can read it."""

import pytest
from fastapi.testclient import TestClient

from comm.auth import get_secret_headers
from pi import server
from pi.server import SpeakRequest

client = TestClient(server.app, headers=get_secret_headers())


@pytest.fixture
def spoken(monkeypatch):
    """Capture what handle_speak hands to the TTS dispatcher (no engine involved)."""
    calls = []

    def fake_tts(text, tone="normal", voice="", rate="", language="en"):
        calls.append({"text": text, "tone": tone, "voice": voice, "rate": rate, "language": language})
        return {"status": "success", "engine": "fake"}

    monkeypatch.setattr(server, "_tts", fake_tts)
    return calls


def _speak(**body):
    return client.post("/speak", json={"text": "Hello", **body})


def test_request_language_wins_over_the_text(spoken):
    """The PC knows what the user spoke; a short reply may not look Chinese at all."""
    assert _speak(text="OK", language="zh").status_code == 200
    assert spoken[-1]["language"] == "zh"


def test_language_is_inferred_when_the_request_omits_it(spoken):
    _speak(text="该起来活动一下了。")
    assert spoken[-1]["language"] == "zh"
    _speak(text="Time to stand up.")
    assert spoken[-1]["language"] == "en"


def test_unrecognised_language_falls_back_to_the_text(spoken):
    _speak(text="该起来活动一下了。", language="fr")
    assert spoken[-1]["language"] == "zh"
    _speak(text="Time to stand up.", language="fr")
    assert spoken[-1]["language"] == "en"


def test_loose_language_tags_are_accepted(spoken):
    _speak(text="OK", language="zh-CN")
    assert spoken[-1]["language"] == "zh"
    _speak(text="你好", language="en-US")
    assert spoken[-1]["language"] == "en"


def test_language_travels_with_the_other_speak_overrides(spoken):
    _speak(text="你好", tone="warning", voice="zh-CN-XiaoxiaoNeural", rate="+10%", language="zh")
    assert spoken[-1] == {"text": "你好", "tone": "warning", "voice": "zh-CN-XiaoxiaoNeural",
                          "rate": "+10%", "language": "zh"}


def test_speak_request_sanitizes_the_language():
    assert SpeakRequest(text="hi", language="zh_CN").language == "zh"
    assert SpeakRequest(text="hi", language=" English ").language == "en"
    assert SpeakRequest(text="hi", language="de").language == ""
    assert SpeakRequest(text="hi", language=None).language == ""
    assert SpeakRequest(text="hi").language == ""   # older PC builds send no language


def test_espeak_fallback_uses_the_mandarin_voice(monkeypatch):
    """The offline engine must switch voices too, or Chinese comes out as noise."""
    commands = []

    class _Result:
        returncode = 0
        stderr = b""

    monkeypatch.setattr(server.subprocess, "run",
                        lambda cmd, **kwargs: commands.append(cmd) or _Result())
    monkeypatch.delenv("TTS_PROFILE", raising=False)

    server._speak_espeak("你好", "normal", "", "zh")
    assert commands[-1][:3] == ["espeak-ng", "-v", "cmn"]
    server._speak_espeak("Hello", "normal")
    assert commands[-1][:3] == ["espeak-ng", "-v", "en-us"]
