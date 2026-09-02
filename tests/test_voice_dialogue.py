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


# One confident segment: the confidence gate in voice/stt.py lets it through.
CLEAN_SEGMENT = {"start": 0.0, "end": 2.0, "no_speech_prob": 0.05,
                 "avg_logprob": -0.3, "compression_ratio": 1.4}
CLEAN_CONFIDENCE = {"no_speech_prob": 0.05, "avg_logprob": -0.3, "compression_ratio": 1.4}


class _FakeWhisper:
    """Loaded-model stand-in: records the decoding options, returns fixed output."""

    def __init__(self, calls, text="Pip tell me a joke", language=None, segments=None):
        self.calls, self.text, self.language = calls, text, language
        self.segments = [dict(CLEAN_SEGMENT)] if segments is None else segments

    def transcribe(self, path, **options):
        self.calls.append(options)
        result = {"text": self.text, "segments": self.segments}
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
    assert response.json() == {
        "code": 200,
        "text": "Pip tell me a joke",
        "language": "en",
        "confidence": CLEAN_CONFIDENCE,
        "rejected": None,
    }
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
    assert response.json()["rejected"] is None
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
    assert response.json()["rejected"] is None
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


# ── Language wiring: STT verdict → chat prompt → reply language → Pi voice ──

def _chat_reply(speak_text, **extra):
    """A minimal chat action, as run_chat would return it."""
    action = {"tool": "noop", "args": {}, "result": "", "speak_text": speak_text,
              "dialogue_ended": True, "path": ["llm"]}
    action.update(extra)
    return action


def test_voice_endpoint_forwards_the_recognised_language_to_the_agent(monkeypatch):
    seen = {}

    def fake_run_chat(text, history, state, language=None):
        seen["language"] = language
        return _chat_reply("好的，我在。"), history

    monkeypatch.setattr(server, "run_chat", fake_run_chat)
    client = TestClient(server.app, headers=get_secret_headers())
    response = client.post("/voice", json={"text": "皮普你好", "language": "zh-CN"})

    assert response.status_code == 200
    assert seen["language"] == "zh"                  # loose tags are normalised
    assert response.json()["language"] == "zh"       # read off the reply, not the request
    assert "voice_key" not in response.json()


def test_voice_endpoint_ignores_a_language_it_cannot_speak(monkeypatch):
    seen = {}

    def fake_run_chat(text, history, state, language=None):
        seen["language"] = language
        return _chat_reply("Sure thing."), history

    monkeypatch.setattr(server, "run_chat", fake_run_chat)
    client = TestClient(server.app, headers=get_secret_headers())
    response = client.post("/voice", json={"text": "bonjour", "language": "fr"})

    assert response.status_code == 200
    assert seen["language"] is None                  # the prompt decides on its own
    assert response.json()["language"] == "en"


def test_voice_endpoint_returns_the_play_voice_clip_key(monkeypatch):
    def fake_run_chat(text, history, state, language=None):
        return _chat_reply("", tool="play_voice", args={"message": "welcome"},
                           result="Welcome back!"), history

    monkeypatch.setattr(server, "run_chat", fake_run_chat)
    client = TestClient(server.app, headers=get_secret_headers())
    response = client.post("/voice", json={"text": "Pip hello"})

    assert response.json()["speak_text"] == "Welcome back!"
    assert response.json()["voice_key"] == "welcome"
    assert response.json()["language"] == "en"


def test_chat_prompt_states_the_recognised_language(monkeypatch):
    plain = agent._chat_prompt()

    assert "{{LANGUAGE_HINT}}" not in plain          # the token is always replaced
    assert "Reply in the language of the current user message" in plain
    assert "recognised as" not in plain
    assert "recognised as Chinese; reply in Chinese." in agent._chat_prompt("zh")
    assert "recognised as English; reply in English." in agent._chat_prompt("en-US")
    assert agent._chat_prompt("fr") == plain         # unknown language → no hint


def test_run_chat_uses_one_graph_per_language(monkeypatch):
    calls = []

    def fake_call(target, messages, max_retries):
        calls.append(target)
        return _chat_reply("好的。")

    monkeypatch.setattr(agent, "_call_with_timeout", fake_call)

    agent.run_chat("讲个笑话", [], None, "zh")
    agent.run_chat("tell me a joke", [])

    assert calls[0] is agent._chat_agent_for("zh")
    assert calls[0] is not agent.chat_agent
    assert calls[1] is agent.chat_agent               # no language → the plain graph
