"""The one-shot preview path must never enter tools or reflection."""

import os
from types import SimpleNamespace

os.environ.setdefault("OPENAI_API_KEY", "test-key-not-real")

from pc import agent


def test_turn_around_phrases_are_robot_actions():
    assert agent._is_robot_action_request("Turn around again.")
    assert agent._is_robot_action_request("Spin around clockwise.")
    assert agent._is_robot_action_request("原地转圈")


def test_llm_gets_one_retry_when_it_only_narrates_movement(monkeypatch):
    calls = []

    def fake_call(target, messages, max_retries):
        calls.append((target, messages, max_retries))
        if len(calls) == 1:
            return {
                "tool": "robot_speak",
                "args": {"text": "Moving backward now."},
                "result": "Moving backward now.",
                "speak_text": "Moving backward now.",
            }
        return {
            "tool": "move_backward",
            "args": {"duration": 2.0, "speed": 0.8},
            "result": "moving backward for 2.0s",
            "speak_text": "Moving backward now.",
            "path": ["llm", "move_backward", "llm"],
        }

    monkeypatch.setattr(agent, "_call_with_timeout", fake_call)

    action, history = agent.run_chat("Can you move backwards?", [])

    assert len(calls) == 2
    assert calls[0][0] is agent.chat_agent
    assert calls[1][0] is agent.movement_agent
    assert calls[1][2] == 0
    assert "call the single most appropriate movement tool" in calls[1][1][-1][1]
    assert action["tool"] == "move_backward"
    assert history[-1]["action"] == action


def test_llm_movement_tool_is_accepted_without_retry(monkeypatch):
    calls = []
    expected = {
        "tool": "turn_around",
        "args": {"direction": "right", "duration": 2.0, "speed": 0.7},
        "result": "turning around right for 2.0s",
        "speak_text": "Turning around now.",
    }

    def fake_call(*_args, **_kwargs):
        calls.append(True)
        return expected

    monkeypatch.setattr(agent, "_call_with_timeout", fake_call)

    action, _ = agent.run_chat("Could you spin around clockwise?", [])

    assert calls == [True]
    assert action == expected


def test_clear_movement_falls_back_after_both_llm_attempts(monkeypatch):
    calls = []
    executed = []

    def fake_call(*_args, **_kwargs):
        calls.append(True)
        return {"tool": "noop", "args": {}, "result": "no tool selected"}

    def execute_turn(args):
        executed.append(args)
        return "turning left for 1.0s"

    monkeypatch.setattr(agent, "_call_with_timeout", fake_call)
    monkeypatch.setitem(
        agent._tools_by_name,
        "turn_left",
        SimpleNamespace(invoke=execute_turn),
    )

    action, _ = agent.run_chat("Tommy, can you turn left?", [])

    assert calls == [True, True]
    assert executed == [{"duration": 1.0, "speed": 0.8}]
    assert action["tool"] == "turn_left"
    assert action["speak_text"] == "Turning left now."
    assert "clear_command_fallback" in action["path"]


def test_clear_movement_fallback_rejects_negated_request():
    assert agent._execute_clear_movement_fallback("Please don't move forward") is None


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
