"""Pi voice loop: the console's TTS voice/rate must reach /speak."""

import pytest

from pi import voice_loop


class _Resp:
    def __init__(self, payload, status=200):
        self._payload, self.status_code, self.text = payload, status, ""

    def json(self):
        return self._payload


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    monkeypatch.setattr(voice_loop.time, "sleep", lambda *_: None)   # skip the echo tail
    voice_loop._last_tts.clear()


def test_chat_returns_and_remembers_console_tts_prefs(monkeypatch):
    monkeypatch.setattr(voice_loop.requests, "post", lambda *a, **k: _Resp({
        "speak_text": "Hello", "dialogue_ended": False,
        "tts": {"voice": "en-US-AriaNeural", "rate": "-10%"},
    }))

    result = voice_loop.chat("hi")

    assert result == {"reply": "Hello", "dialogue_ended": False,
                      "tts": {"voice": "en-US-AriaNeural", "rate": "-10%"}}
    assert voice_loop._last_tts == {"voice": "en-US-AriaNeural", "rate": "-10%"}


def test_speak_forwards_prefs_and_reuses_the_last_ones(monkeypatch):
    sent = []
    monkeypatch.setattr(voice_loop.requests, "post",
                        lambda url, json, **k: sent.append(json) or _Resp({}))

    assert voice_loop.speak("Hello", {"voice": "en-US-AriaNeural", "rate": "-10%"})
    voice_loop._last_tts.update({"voice": "en-US-GuyNeural"})
    assert voice_loop.speak("Yes?")                 # no explicit prefs → last received
    assert voice_loop.speak("Plain", {})           # explicit empty → defaults only

    assert sent == [
        {"text": "Hello", "tone": "friendly", "voice": "en-US-AriaNeural", "rate": "-10%"},
        {"text": "Yes?", "tone": "friendly", "voice": "en-US-GuyNeural"},
        {"text": "Plain", "tone": "friendly"},
    ]


def test_chat_without_prefs_clears_the_remembered_voice(monkeypatch):
    voice_loop._last_tts.update({"voice": "en-US-GuyNeural"})
    monkeypatch.setattr(voice_loop.requests, "post", lambda *a, **k: _Resp({
        "speak_text": "Ok", "dialogue_ended": True,
    }))

    assert voice_loop.chat("hi")["tts"] == {}
    assert voice_loop._last_tts == {}
