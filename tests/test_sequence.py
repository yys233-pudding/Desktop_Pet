import time
from types import SimpleNamespace

import pytest

from pc import sequence, tools


@pytest.fixture(autouse=True)
def reset_sequence(monkeypatch):
    monkeypatch.setattr(sequence, "_ACTIVE", None)
    sequence._ABORT_EVENT.clear()
    monkeypatch.setattr(sequence, "_post_speak", lambda _text: None)
    monkeypatch.setattr(sequence, "_post_stop", lambda _emergency: None)
    monkeypatch.setattr(sequence, "_edge_danger", lambda: False)
    monkeypatch.setattr(sequence, "_TIMEOUT_SECONDS", 2.0)
    yield
    sequence.abort_sequence("test_cleanup", stop_robot=False)


def wait_finished(timeout=1.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snap = sequence.snapshot()
        if not snap["active"]:
            return snap
        time.sleep(0.005)
    pytest.fail("sequence did not finish")


def test_sequence_waits_for_motion_before_dispatching_next_step(monkeypatch):
    calls = []

    def move(_args):
        calls.append(("move", time.monotonic()))
        return "movement accepted: direction=forward, duration=0.04s, speed=0.8"

    def expression(_args):
        calls.append(("expression", time.monotonic()))
        return "expression set to happy"

    monkeypatch.setitem(tools._tools_by_name, "move_forward", SimpleNamespace(invoke=move))
    monkeypatch.setitem(tools._tools_by_name, "set_expression", SimpleNamespace(invoke=expression))

    result = sequence.start_sequence({
        "name": "timed",
        "actions": [
            {"tool": "move_forward", "args": {"duration": 0.04, "speed": 0.8}},
            {"tool": "set_expression", "args": {"type": "happy"}},
        ],
    })
    snap = wait_finished()

    assert result["accepted"] is True
    assert snap["sequence"]["status"] == "completed"
    assert [name for name, _when in calls] == ["move", "expression"]
    assert calls[1][1] - calls[0][1] >= 0.035
    assert snap["sequence"]["steps"][0]["wait_seconds"] == 0.04


def test_edge_danger_aborts_during_motion_wait_and_stops(monkeypatch):
    calls = []
    stops = []
    motion_started = {"at": None}

    def move(_args):
        motion_started["at"] = time.monotonic()
        calls.append("move")
        return "movement accepted: direction=forward, duration=0.3s, speed=0.8"

    def expression(_args):
        calls.append("expression")
        return "expression set to happy"

    def edge_danger():
        started = motion_started["at"]
        return started is not None and time.monotonic() - started > 0.01

    monkeypatch.setitem(tools._tools_by_name, "move_forward", SimpleNamespace(invoke=move))
    monkeypatch.setitem(tools._tools_by_name, "set_expression", SimpleNamespace(invoke=expression))
    monkeypatch.setattr(sequence, "_edge_danger", edge_danger)
    monkeypatch.setattr(sequence, "_post_stop", lambda emergency: stops.append(emergency))

    sequence.start_sequence({
        "actions": [
            {"tool": "move_forward", "args": {"duration": 0.3, "speed": 0.8}},
            {"tool": "set_expression", "args": {"type": "happy"}},
        ]
    })
    snap = wait_finished()

    assert snap["sequence"]["status"] == "aborted"
    assert snap["sequence"]["abort_reason"] == "edge_danger"
    assert calls == ["move"]
    assert stops == [True]


def test_sequence_rejects_nesting_and_concurrent_start(monkeypatch):
    monkeypatch.setitem(
        tools._tools_by_name,
        "move_forward",
        SimpleNamespace(invoke=lambda _args: "moving forward for 0.1s"),
    )
    nested = sequence.start_sequence({
        "actions": [{"tool": "execute_sequence", "args": {}}]
    })
    assert nested["accepted"] is False

    first = sequence.start_sequence({
        "actions": [{"tool": "move_forward", "args": {"duration": 0.1}}]
    })
    second = sequence.start_sequence({
        "actions": [{"tool": "move_forward", "args": {"duration": 0.1}}]
    })
    assert first["accepted"] is True
    assert second["accepted"] is False
    wait_finished()


def test_background_sequence_speaks_pre_tool_and_post_text(monkeypatch):
    spoken = []
    monkeypatch.setattr(sequence, "_post_speak", spoken.append)
    monkeypatch.setitem(
        tools._tools_by_name,
        "robot_speak",
        SimpleNamespace(invoke=lambda args: args["text"]),
    )

    sequence.start_sequence({
        "name": "spoken routine",
        "pre_speak": "Starting now.",
        "actions": [
            {"tool": "robot_speak", "args": {"text": "Halfway there."}},
        ],
        "post_speak": "Finished.",
    })
    snap = wait_finished()

    assert snap["sequence"]["status"] == "completed"
    assert spoken == ["Starting now.", "Halfway there.", "Finished."]
