"""The one-shot preview path must never enter tools or reflection."""

import os
from types import SimpleNamespace

os.environ.setdefault("OPENAI_API_KEY", "test-key-not-real")

from pc import agent


def test_preview_extracts_first_tool_call_without_execution(monkeypatch):
    calls = []

    class FakeBoundModel:
        def invoke(self, messages):
            calls.append(messages)
            return SimpleNamespace(
                tool_calls=[{
                    "id": "call-1",
                    "name": "play_voice",
                    "args": {"message": "welcome"},
                }],
                content="I can see the user looks happy right now, so I chose to play the welcome voice.",
            )

    def must_not_run(*_args, **_kwargs):
        raise AssertionError("preview must not execute tools, reflection, or TTS")

    monkeypatch.setattr(agent, "_llm_with_tools", FakeBoundModel())
    monkeypatch.setattr(agent, "_run_with_reflection", must_not_run)
    monkeypatch.setattr(agent, "tts_speak", must_not_run)
    monkeypatch.setattr(
        agent,
        "_tools_by_name",
        {"play_voice": SimpleNamespace(invoke=must_not_run)},
    )

    result = agent.preview_agent_decision('{"emotion": {"emotion": "happy"}}')

    assert len(calls) == 1
    assert result["tool"] == "play_voice"
    assert result["args"] == {"message": "welcome"}
    assert result["result"] == "Preview only; tool was not executed."
    assert result["explanation"] == "I can see the user looks happy right now, so I chose to play the welcome voice."
    assert result["explanation_source"] == "model"
    assert calls[0][0].content.startswith(agent._sensor_prompt())
    assert agent.PREVIEW_EXPLANATION_INSTRUCTION in calls[0][0].content
    assert "Current system state:" in calls[0][1].content


def test_preview_labels_local_fallback_when_provider_omits_text(monkeypatch):
    class ToolOnlyModel:
        def invoke(self, _messages):
            return SimpleNamespace(
                tool_calls=[{"id": "call-1", "name": "noop", "args": {}}],
                content="",
            )

    monkeypatch.setattr(agent, "_llm_with_tools", ToolOnlyModel())

    result = agent.preview_agent_decision(
        '{"emotion":{"stale":true,"face_detected":false,"emotion":"neutral"}}'
    )

    assert result["tool"] == "noop"
    assert result["explanation_source"] == "fallback"
    assert "Vision data is stale" in result["explanation"]
