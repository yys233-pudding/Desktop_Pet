"""Wake-prefix and LLM dialogue-control tests."""

import base64

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from comm.auth import get_secret_headers
from pc import agent, server
from voice import stt
from voice.dialogue import extract_dialogue_state, split_wake_prefix


def test_configurable_wake_prefix_is_case_and_punctuation_tolerant():
    assert split_wake_prefix("PIP, turn left", "Pip") == (True, "turn left")
    assert split_wake_prefix("Hey Rocky! hello", "Hey Rocky") == (True, "hello")


def test_wake_prefix_must_start_the_utterance_and_use_complete_words():
    assert split_wake_prefix("please ask Pip", "Pip") == (False, "please ask Pip")
    assert split_wake_prefix("pipeline", "Pip") == (False, "pipeline")


def test_dialogue_marker_is_removed_before_speech():
    assert extract_dialogue_state("What happened? [[dialogue:continue]]") == (
        "What happened?",
        False,
    )
    assert extract_dialogue_state("All done. [[dialogue:end]]") == (
        "All done.",
        True,
    )


def test_missing_dialogue_marker_fails_closed():
    assert extract_dialogue_state("All done.") == ("All done.", True)


def test_agent_removes_control_marker_from_spoken_text():
    action = agent._extract_action({
        "messages": [AIMessage(content="What happened next? [[dialogue:continue]]")],
    })

    assert action["speak_text"] == "What happened next?"
    assert action["dialogue_ended"] is False


class _FakeWhisper:
    def __init__(self, calls, text="Pip tell me a joke", language=None):
        self.calls, self.text, self.language = calls, text, language

    def transcribe(self, path, **options):
        self.calls.append(options)
        result = {"text": self.text}
        if self.language:
            result["language"] = self.language
        return result


def _post_audio(client):
    audio = base64.b64encode(b"fake wav content").decode("ascii")
    return client.post("/transcribe", json={"audio": audio})


def test_transcribe_endpoint_forces_configured_language(monkeypatch):
    calls = []
    monkeypatch.setattr(stt, "_load_model", lambda: _FakeWhisper(calls))
    monkeypatch.setattr(stt, "STT_LANGUAGE", "en")
    monkeypatch.setattr(stt, "STT_BEAM_SIZE", 5)
    monkeypatch.setattr(stt, "STT_INITIAL_PROMPT", "English speech. Name: Pip.")

    client = TestClient(server.app, headers=get_secret_headers())
    response = _post_audio(client)

    assert response.status_code == 200
    assert response.json() == {"code": 200, "text": "Pip tell me a joke", "language": "en"}
    assert calls == [{
        "language": "en",
        "fp16": False,
        "condition_on_previous_text": False,
        "beam_size": 5,
        "initial_prompt": "English speech. Name: Pip.",
    }]


def test_transcribe_endpoint_auto_detects_within_allowed_languages(monkeypatch):
    calls = []
    monkeypatch.setattr(stt, "_load_model", lambda: _FakeWhisper(calls, "小派 向前走", "zh"))
    monkeypatch.setattr(stt, "STT_LANGUAGE", "auto")
    monkeypatch.setattr(stt, "STT_LANGUAGES", ("en", "zh"))
    monkeypatch.setattr(stt, "STT_BEAM_SIZE", 1)
    monkeypatch.setattr(stt, "STT_INITIAL_PROMPT", "")
    monkeypatch.setattr(stt, "detect_language", lambda model, path, allowed=None: "zh")

    client = TestClient(server.app, headers=get_secret_headers())
    response = _post_audio(client)

    assert response.status_code == 200
    assert response.json()["language"] == "zh"
    assert calls == [{
        "language": "zh",
        "fp16": False,
        "condition_on_previous_text": False,
        "initial_prompt": stt.initial_prompt_for("zh"),
    }]
    assert "桌面宠物" in calls[0]["initial_prompt"]


def test_transcribe_falls_back_to_whisper_detection_when_ours_fails(monkeypatch):
    calls = []
    monkeypatch.setattr(stt, "_load_model", lambda: _FakeWhisper(calls, language="en"))
    monkeypatch.setattr(stt, "STT_LANGUAGE", "auto")
    monkeypatch.setattr(stt, "STT_BEAM_SIZE", 0)
    monkeypatch.setattr(stt, "STT_INITIAL_PROMPT", "")

    def broken(model, path, allowed=None):
        raise RuntimeError("no ffmpeg")

    monkeypatch.setattr(stt, "detect_language", broken)

    client = TestClient(server.app, headers=get_secret_headers())
    response = _post_audio(client)

    assert response.status_code == 200
    assert response.json()["language"] == "en"      # reported by Whisper itself
    assert calls[0]["language"] is None             # unrestricted Whisper detection
    assert "beam_size" not in calls[0]


def test_pick_language_never_leaves_the_allowed_set():
    probs = {"cy": 0.6, "en": 0.25, "zh": 0.15}      # Welsh is a classic short-clip misdetection
    assert stt._pick_language(probs, ("en", "zh")) == "en"
    assert stt._pick_language({"zh": 0.4, "en": 0.1}, ("en", "zh")) == "zh"
    assert stt._pick_language({}, ("en", "zh")) == "en"


def test_voice_endpoint_exposes_llm_dialogue_decision(monkeypatch):
    def fake_run_chat(text, history, state):
        action = {
            "tool": "noop",
            "args": {},
            "result": "",
            "speak_text": "What happened next?",
            "dialogue_ended": False,
            "path": ["llm"],
        }
        return action, history

    monkeypatch.setattr(server, "run_chat", fake_run_chat)
    client = TestClient(server.app, headers=get_secret_headers())
    response = client.post("/voice", json={"text": "I have a story"})

    assert response.status_code == 200
    assert response.json()["dialogue_ended"] is False
    assert response.json()["tts"] == {}


def test_voice_endpoint_forwards_console_tts_prefs(monkeypatch):
    from pc import console_state

    def fake_run_chat(text, history, state):
        return {"tool": "noop", "args": {}, "result": "", "speak_text": "Hi",
                "dialogue_ended": True, "path": ["llm"]}, history

    monkeypatch.setattr(server, "run_chat", fake_run_chat)
    console_state.update_settings({"tts": {"voice": "en-US-AriaNeural", "rate": "-10%"}})

    client = TestClient(server.app, headers=get_secret_headers())
    response = client.post("/voice", json={"text": "hello"})

    assert response.status_code == 200
    assert response.json()["tts"] == {"voice": "en-US-AriaNeural", "rate": "-10%"}
