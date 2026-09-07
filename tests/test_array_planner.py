import json
from types import SimpleNamespace

import pytest

from pc.array_planner import parse_plan, plan


@pytest.mark.parametrize('content', [
    '{}', 'null', '```json\n[]\n```', 'Here: []',
    '[{"tool":"robot_speak","args":{"text":102}}]',
    '[{"tool":"missing","args":{}}]',
    '[{"tool":"robot_speak","args":{"text":"hi","extra":1}}]',
    '[{"tool":"robot_speak","args":{"text":"hi"},"explanation":"x"}]',
    '[{"tool":"robot_speak","tool":"noop","args":{}}]',
    '[{"tool":"move_forward","args":{"speed":NaN}}]',
    '[{"tool":"move_forward","args":{"duration":31}}]',
    '[{"tool":"move_forward","args":{"speed":-1}}]',
    '[{"tool":"execute_sequence","args":{"actions":[]}}]',
    '[{"tool":"emergency_stop","args":{}},{"tool":"move_forward","args":{}}]',
])
def test_rejects_invalid_plan(content):
    with pytest.raises(ValueError):
        parse_plan(content)


def test_empty_single_and_multiple():
    assert parse_plan('[]') == []
    steps = [{'tool': 'move_forward', 'args': {'duration': 2.0}},
             {'tool': 'robot_speak', 'args': {'text': 'Done.'}}]
    assert parse_plan(json.dumps(steps)) == steps
    assert parse_plan(json.dumps(steps[1:])) == steps[1:]


def test_step_limit():
    from pc.sequence import get_max_steps
    with pytest.raises(ValueError):
        parse_plan(json.dumps([{'tool': 'noop', 'args': {}}] * (get_max_steps() + 1)))


def test_native_calls_are_rejected_without_retry():
    calls = []
    def invoke(messages):
        calls.append(messages)
        return SimpleNamespace(content='[]', tool_calls=[{'name': 'noop'}])
    with pytest.raises(ValueError):
        plan(SimpleNamespace(invoke=invoke), 'hello')
    assert len(calls) == 1
