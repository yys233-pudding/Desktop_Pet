"""Pi voice loop: recognition results, reply language and clip keys must survive
the round trip, and the console's TTS voice/rate must reach /speak."""

import struct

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
        "speak_text": "Hello", "dialogue_ended": False, "language": "en",
        "tts": {"voice": "en-US-AriaNeural", "rate": "-10%"},
    }))

    result = voice_loop.chat("hi")

    assert result == {"reply": "Hello", "dialogue_ended": False,
                      "tts": {"voice": "en-US-AriaNeural", "rate": "-10%"},
                      "language": "en", "voice_key": ""}
    assert voice_loop._last_tts == {"voice": "en-US-AriaNeural", "rate": "-10%"}


def test_chat_sends_the_recognised_language_and_returns_the_clip_key(monkeypatch):
    sent = []
    monkeypatch.setattr(voice_loop.requests, "post",
                        lambda url, json, **k: sent.append(json) or _Resp({
                            "speak_text": "Welcome back!", "dialogue_ended": True,
                            "language": "en", "voice_key": "welcome",
                        }))

    result = voice_loop.chat("皮普你好", "zh")

    assert sent == [{"text": "皮普你好", "language": "zh"}]
    assert result["voice_key"] == "welcome"
    assert result["language"] == "en"


def test_chat_reads_the_language_off_the_reply_when_the_pc_omits_it(monkeypatch):
    """An older PC build sends no language field; the reply text still decides."""
    monkeypatch.setattr(voice_loop.requests, "post", lambda *a, **k: _Resp({
        "speak_text": "好的，我来讲个笑话。", "dialogue_ended": False,
    }))

    assert voice_loop.chat("讲个笑话", "zh")["language"] == "zh"


def test_speak_forwards_prefs_and_reuses_the_last_ones(monkeypatch):
    sent = []
    monkeypatch.setattr(voice_loop.requests, "post",
                        lambda url, json, **k: sent.append(json) or _Resp({}))

    assert voice_loop.speak("Hello", {"voice": "en-US-AriaNeural", "rate": "-10%"})
    voice_loop._last_tts.update({"voice": "en-US-GuyNeural"})
    assert voice_loop.speak("Yes?")                 # no explicit prefs → last received
    assert voice_loop.speak("Plain", {})           # explicit empty → defaults only

    assert sent == [
        {"text": "Hello", "tone": "friendly", "language": "en",
         "voice": "en-US-AriaNeural", "rate": "-10%"},
        {"text": "Yes?", "tone": "friendly", "language": "en",
         "voice": "en-US-GuyNeural"},
        {"text": "Plain", "tone": "friendly", "language": "en"},
    ]


def test_speak_sends_the_reply_language_and_clip_key(monkeypatch):
    sent = []
    monkeypatch.setattr(voice_loop.requests, "post",
                        lambda url, json, **k: sent.append(json) or _Resp({}))

    assert voice_loop.speak("Welcome back!", {}, "en", "welcome")
    assert voice_loop.speak("嗯？", {})                   # inferred from the text
    assert voice_loop.speak("Hello", {}, "zh-CN")         # explicit wins over the text

    assert sent == [
        {"text": "Welcome back!", "tone": "friendly", "language": "en",
         "voice_key": "welcome"},
        {"text": "嗯？", "tone": "friendly", "language": "zh"},
        {"text": "Hello", "tone": "friendly", "language": "zh"},
    ]


def test_chat_without_prefs_clears_the_remembered_voice(monkeypatch):
    voice_loop._last_tts.update({"voice": "en-US-GuyNeural"})
    monkeypatch.setattr(voice_loop.requests, "post", lambda *a, **k: _Resp({
        "speak_text": "Ok", "dialogue_ended": True,
    }))

    assert voice_loop.chat("hi")["tts"] == {}
    assert voice_loop._last_tts == {}


def test_transcribe_returns_text_language_and_the_upload_rate(monkeypatch):
    sent = []
    monkeypatch.setattr(voice_loop.requests, "post",
                        lambda url, json, **k: sent.append(json) or _Resp({
                            "code": 200, "text": "皮普 向前走", "language": "zh",
                            "confidence": {"no_speech_prob": 0.05}, "rejected": None,
                        }))

    assert voice_loop.transcribe(b"RIFF...", 16000) == {
        "text": "皮普 向前走", "language": "zh", "rejected": "",
    }
    assert sent[0]["sample_rate"] == 16000      # the rate the WAV was written at


def test_transcribe_reports_a_rejected_clip_instead_of_its_text(monkeypatch):
    monkeypatch.setattr(voice_loop.requests, "post", lambda *a, **k: _Resp({
        "code": 200, "text": "", "language": None, "rejected": "low_confidence",
    }))

    assert voice_loop.transcribe(b"RIFF...") == {
        "text": "", "language": "", "rejected": "low_confidence",
    }


def test_transcribe_returns_nothing_when_the_pc_cannot_be_reached(monkeypatch):
    def boom(*a, **k):
        raise voice_loop.requests.RequestException("connection refused")

    monkeypatch.setattr(voice_loop.requests, "post", boom)

    assert voice_loop.transcribe(b"RIFF...") == {}
    assert voice_loop.transcribe(b"RIFF...", 16000) == {}


def test_wav_header_carries_the_rate_the_clip_was_written_at():
    """The upload rate must reach the PC in the header too, or Whisper hears
    a chipmunk: /transcribe reads the WAV, not the sample_rate field."""
    np = pytest.importorskip("numpy")
    wav = voice_loop._numpy_to_wav(np.zeros(1600, dtype="float32"), 16000)

    assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE"
    assert struct.unpack("<I", wav[24:28])[0] == 16000
