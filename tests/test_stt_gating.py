"""Whisper confidence gating: silence and hallucinations never reach the LLM."""

import base64
import sys
import types

import numpy as np
from fastapi.testclient import TestClient

from comm.auth import get_secret_headers
from pc import server
from voice import stt


def _result(text, *segments):
    """A Whisper-shaped result; each segment is (start, end, no_speech, logprob, ratio)."""
    return {
        "text": text,
        "segments": [
            {"start": start, "end": end, "no_speech_prob": no_speech,
             "avg_logprob": logprob, "compression_ratio": ratio}
            for start, end, no_speech, logprob, ratio in segments
        ],
    }


class _FakeWhisper:
    """Loaded-model stand-in: no model file, no audio decoding."""

    def __init__(self, result, calls=None):
        self.result, self.calls = result, calls if calls is not None else []

    def transcribe(self, path, **options):
        self.calls.append(options)
        return self.result


def _fake_soundfile(monkeypatch):
    """Make voice.stt's ``import soundfile`` a no-op writer."""
    monkeypatch.setitem(sys.modules, "soundfile",
                        types.SimpleNamespace(write=lambda *a, **kw: None))


# ── assess_result ───────────────────────────────────────────────────────────

def test_clean_speech_passes_the_gate():
    conf = stt.assess_result(_result("Pip, turn left.", (0.0, 2.0, 0.05, -0.3, 1.4)))

    assert conf == {"no_speech_prob": 0.05, "avg_logprob": -0.3,
                    "compression_ratio": 1.4, "rejected": None}


def test_empty_text_is_rejected_as_no_speech():
    conf = stt.assess_result(_result("   ", (0.0, 2.0, 0.05, -0.3, 1.4)))
    assert conf["rejected"] == "no_speech"


def test_result_without_segments_is_rejected_as_no_speech():
    conf = stt.assess_result({"text": "Thank you."})

    assert conf["rejected"] == "no_speech"
    assert conf["no_speech_prob"] == 1.0
    assert conf["avg_logprob"] == -99.0        # -inf is not valid JSON
    assert conf["compression_ratio"] == 1.0


def test_high_no_speech_probability_is_rejected():
    conf = stt.assess_result(_result("Thank you.", (0.0, 2.0, 0.92, -0.4, 1.2)))
    assert conf["rejected"] == "no_speech"


def test_low_average_logprob_is_low_confidence():
    conf = stt.assess_result(_result("mumble mumble", (0.0, 2.0, 0.1, -1.8, 1.3)))
    assert conf["rejected"] == "low_confidence"


def test_repetitive_text_is_low_confidence():
    conf = stt.assess_result(_result("go go go go go", (0.0, 2.0, 0.1, -0.4, 3.1)))
    assert conf["rejected"] == "low_confidence"


def test_confidence_is_weighted_by_segment_duration():
    # A four-second confident sentence plus a 50 ms burst of nonsense: the plain
    # mean logprob would be -1.6 (rejected), the duration-weighted one is -0.28.
    conf = stt.assess_result(_result(
        "Pip, turn left.",
        (0.0, 4.0, 0.02, -0.25, 1.3),
        (4.0, 4.05, 0.95, -3.0, 1.5),
    ))

    assert conf["rejected"] is None
    assert conf["no_speech_prob"] < 0.1
    assert conf["avg_logprob"] > -0.5
    assert conf["compression_ratio"] == 1.5     # ratio is the worst segment, not a mean


def test_zero_length_segments_do_not_divide_by_zero():
    conf = stt.assess_result(_result("Pip.", (1.0, 1.0, 0.3, -0.8, 1.1)))

    assert conf["rejected"] is None
    assert conf["no_speech_prob"] == 0.3


def test_missing_segment_fields_count_as_confident():
    conf = stt.assess_result({"text": "Pip.", "segments": [{"start": 0.0, "end": 1.0}]})
    assert conf["rejected"] is None


def test_thresholds_are_read_from_the_module_constants(monkeypatch):
    clip = _result("Pip, turn left.", (0.0, 2.0, 0.5, -0.9, 2.2))
    assert stt.assess_result(clip)["rejected"] is None       # defaults let it pass

    monkeypatch.setattr(stt, "STT_NO_SPEECH_THRESHOLD", 0.4)
    assert stt.assess_result(clip)["rejected"] == "no_speech"

    monkeypatch.setattr(stt, "STT_NO_SPEECH_THRESHOLD", 0.6)
    monkeypatch.setattr(stt, "STT_LOGPROB_THRESHOLD", -0.5)
    assert stt.assess_result(clip)["rejected"] == "low_confidence"

    monkeypatch.setattr(stt, "STT_LOGPROB_THRESHOLD", -1.0)
    monkeypatch.setattr(stt, "STT_COMPRESSION_RATIO_THRESHOLD", 2.0)
    assert stt.assess_result(clip)["rejected"] == "low_confidence"


# ── transcribe_file / transcribe ────────────────────────────────────────────

def test_transcribe_file_keeps_the_raw_text_of_a_rejected_clip(monkeypatch):
    monkeypatch.setattr(stt, "STT_LANGUAGE", "en")
    model = _FakeWhisper(_result("Thank you for watching.", (0.0, 2.0, 0.95, -0.4, 1.2)))

    out = stt.transcribe_file(model, "clip.wav")

    assert out["text"] == ""
    assert out["raw_text"] == "Thank you for watching."
    assert out["rejected"] == "no_speech"
    assert out["language"] == "en"
    assert set(out["confidence"]) == {"no_speech_prob", "avg_logprob", "compression_ratio"}


def test_transcribe_returns_empty_text_for_a_rejected_clip(monkeypatch):
    _fake_soundfile(monkeypatch)
    monkeypatch.setattr(stt, "STT_LANGUAGE", "en")
    monkeypatch.setattr(stt, "_load_model",
                        lambda: _FakeWhisper(_result("Thanks.", (0.0, 2.0, 0.9, -0.4, 1.2))))

    assert stt.transcribe(np.zeros(1600, dtype=np.float32)) == ""


def test_transcribe_reads_the_language_policy_at_call_time(monkeypatch):
    _fake_soundfile(monkeypatch)
    calls = []
    monkeypatch.setattr(
        stt, "_load_model",
        lambda: _FakeWhisper(_result("向前走", (0.0, 2.0, 0.05, -0.3, 1.4)), calls),
    )
    audio = np.zeros(1600, dtype=np.float32)

    monkeypatch.setattr(stt, "STT_LANGUAGE", "zh")
    assert stt.transcribe(audio) == "向前走"
    monkeypatch.setattr(stt, "STT_LANGUAGE", "en")
    stt.transcribe(audio)

    assert [call["language"] for call in calls] == ["zh", "en"]


def test_transcribe_still_honours_an_explicit_language(monkeypatch):
    _fake_soundfile(monkeypatch)
    calls = []
    monkeypatch.setattr(
        stt, "_load_model",
        lambda: _FakeWhisper(_result("向前走", (0.0, 2.0, 0.05, -0.3, 1.4)), calls),
    )
    monkeypatch.setattr(stt, "STT_LANGUAGE", "en")

    stt.transcribe(np.zeros(1600, dtype=np.float32), language="zh")

    assert calls[0]["language"] == "zh"


# ── /transcribe ─────────────────────────────────────────────────────────────

def test_transcribe_endpoint_drops_a_hallucinated_transcription(monkeypatch):
    monkeypatch.setattr(stt, "STT_LANGUAGE", "en")
    monkeypatch.setattr(
        stt, "_load_model",
        lambda: _FakeWhisper(_result("Thank you.", (0.0, 3.0, 0.97, -0.9, 1.1))),
    )

    client = TestClient(server.app, headers=get_secret_headers())
    response = client.post("/transcribe", json={
        "audio": base64.b64encode(b"fake wav content").decode("ascii"),
    })

    assert response.status_code == 200
    body = response.json()
    assert body["text"] == ""
    assert body["rejected"] == "no_speech"
    assert body["language"] == "en"
    assert body["confidence"]["no_speech_prob"] == 0.97


def test_transcribe_endpoint_reports_low_confidence(monkeypatch):
    monkeypatch.setattr(stt, "STT_LANGUAGE", "zh")
    monkeypatch.setattr(
        stt, "_load_model",
        lambda: _FakeWhisper(_result("嗯嗯嗯嗯嗯", (0.0, 2.0, 0.2, -2.1, 1.9))),
    )

    client = TestClient(server.app, headers=get_secret_headers())
    response = client.post("/transcribe", json={
        "audio": base64.b64encode(b"fake wav content").decode("ascii"),
    })

    body = response.json()
    assert body["text"] == ""
    assert body["rejected"] == "low_confidence"
    assert body["confidence"]["avg_logprob"] == -2.1
