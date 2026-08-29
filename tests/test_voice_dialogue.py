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


def test_transcribe_endpoint_forces_english(monkeypatch):
    calls = []

    class FakeModel:
        def transcribe(self, path, **options):
            calls.append(options)
            return {"text": "Pip tell me a joke"}

    monkeypatch.setattr(stt, "_load_model", lambda: FakeModel())
    monkeypatch.setattr(stt, "STT_LANGUAGE", "en")
    monkeypatch.setattr(stt, "STT_INITIAL_PROMPT", "English speech. Name: Pip.")

    client = TestClient(server.app, headers=get_secret_headers())
    audio = base64.b64encode(b"fake wav content").decode("ascii")
    response = client.post("/transcribe", json={"audio": audio})

    assert response.status_code == 200
    assert response.json()["text"] == "Pip tell me a joke"
    assert calls == [{
        "language": "en",
        "fp16": False,
        "condition_on_previous_text": False,
        "initial_prompt": "English speech. Name: Pip.",
    }]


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
