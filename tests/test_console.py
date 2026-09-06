"""Web console API tests (pc/console.py). Contract: docs/console_api.md

No real Pi and no real LLM: requests.post/get are stubbed inside each test's
fixture scope, and server.run_agent is monkeypatched where a decision is
needed. conftest.py already isolates console_state into tmp_path.
"""
import os
os.environ.setdefault("OPENAI_API_KEY", "test-key-not-real")

import inspect

import time

import pytest
import requests
from fastapi.testclient import TestClient

from comm.auth import get_secret_headers
from pc import console
from pc import console_state as cs
from pc import server


# ── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def _reset_server_globals(monkeypatch, tmp_path):
    """Sensor/chat state lives in server module globals — give every test a
    clean slate, and keep chat persistence away from the real project file."""
    monkeypatch.setattr(server, "_pi_state", None)
    monkeypatch.setattr(server, "_pc_state", None)
    monkeypatch.setattr(server, "_pi_last_ts", None)
    monkeypatch.setattr(server, "_pc_last_ts", None)
    monkeypatch.setattr(server, "_last_signature", None)
    monkeypatch.setattr(server, "_latest_state", None)
    monkeypatch.setattr(server, "_chat_history", [])
    monkeypatch.setattr(server, "_HISTORY_FILE", str(tmp_path / "chat_history.json"))
    # Existing API tests cover the production Pi-forwarding path. Individual
    # desk-edge demo tests opt back into the branch's PC-only simulator.
    monkeypatch.setattr(console, "_DESK_EDGE_DEMO_MODE", False)
    console._desk_edge_demo.reset()


class _FakeResponse:
    status_code = 200
    text = "ok"

    def json(self):
        return {"code": 200, "msg": "ok"}


@pytest.fixture
def pi_calls(monkeypatch):
    """Capture every outbound Pi request instead of hitting the network."""
    calls = []

    def fake_post(url, **kwargs):
        calls.append({"url": url, "json": kwargs.get("json"),
                      "timeout": kwargs.get("timeout")})
        return _FakeResponse()

    def fake_get(url, **kwargs):
        calls.append({"url": url, "json": None, "timeout": kwargs.get("timeout")})
        return _FakeResponse()

    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.setattr(requests, "get", fake_get)
    return calls


class _FakeLLM:
    """Stand-in for pc.agent.llm — ChatOpenAI is a pydantic model, so its
    `invoke` can't be monkeypatched in place; swap the whole object instead."""

    def __init__(self, content: str = "OK", error: Exception | None = None):
        self._content = content
        self._error = error
        self.calls: list = []

    def invoke(self, messages, *args, **kwargs):
        self.calls.append(messages)
        if self._error is not None:
            raise self._error
        return type("Reply", (), {
            "content": self._content,
            "usage_metadata": {"input_tokens": 12, "output_tokens": 34},
        })()


@pytest.fixture
def client():
    """Authenticated client (POST needs X-Pet-Secret)."""
    return TestClient(server.app, headers=get_secret_headers())


@pytest.fixture
def anon_client():
    return TestClient(server.app)


def _pi_state(emotion="sad", edge=False) -> dict:
    return {
        "device": "raspberry_pi_01",
        "timestamp": time.time(),  # fresh: staleness windows null out old data
        "emotion": {"emotion": emotion, "confidence": 0.88, "face_detected": True},
        "safety": {"edge_detected": edge, "obstacle_detected": False,
                   "safe_distance_cm": 24.5},
        "voice": {"user_speaking": False, "last_command": None},
        "app_usage": None,
    }


# ── Page ────────────────────────────────────────────────────────────────────

def test_app_page_is_html(anon_client):
    resp = anon_client.get("/app")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")


# ── Auth + settings ─────────────────────────────────────────────────────────

def test_settings_post_without_secret_is_401(anon_client):
    resp = anon_client.post("/app/settings", json={"move_enabled": False})
    assert resp.status_code == 401


def test_settings_get_is_public(anon_client):
    body = anon_client.get("/app/settings").json()
    assert body["settings"]["move_enabled"] is True
    assert set(body["personas"]) == {"gentle", "coach", "buddy"}
    assert body["dnd_active"] is False


def test_settings_patch_applies_and_deep_merges(client):
    resp = client.post("/app/settings", json={
        "voice_enabled": False,
        "sit_thresholds_min": {"firm": 47},          # snaps to 45
        "persona": {"preset": "coach"},              # pet_name untouched
    })
    assert resp.status_code == 200
    settings = resp.json()["settings"]
    assert settings["voice_enabled"] is False
    assert settings["sit_thresholds_min"]["firm"] == 45
    assert settings["persona"]["preset"] == "coach"
    assert settings["persona"]["pet_name"] == "Pip"
    assert cs.is_voice_enabled() is False


def test_motion_boundary_setting_reaches_pi_before_it_is_persisted(client, pi_calls):
    resp = client.post(
        "/app/settings",
        json={"motion_safety": {"length_seconds": 125, "width_seconds": 75}},
    )

    assert resp.status_code == 200
    assert pi_calls[0]["url"].endswith("/motion/config")
    assert pi_calls[0]["json"] == {
        "length_seconds": 125.0,
        "width_seconds": 75.0,
    }
    assert resp.json()["settings"]["motion_safety"] == {
        "length_seconds": 125.0,
        "width_seconds": 75.0,
    }
    assert cs.get_settings()["motion_safety"]["width_seconds"] == 75.0


def test_motion_status_is_proxied_from_pi(client, monkeypatch):
    class Response:
        status_code = 200
        text = ""

        def json(self):
            return {
                "status": "ok",
                "hardware": {
                    "boundary_seconds": {"length": 100.0, "width": 80.0},
                    "world_position_seconds": {
                        "boot_forward_axis": 50.0,
                        "boot_right_axis": 0.0,
                    },
                    "direction_remaining_seconds": {"forward": 50.0},
                },
            }

    monkeypatch.setattr(requests, "get", lambda *_args, **_kwargs: Response())

    resp = client.get("/app/motion/status")

    assert resp.status_code == 200
    assert resp.json()["hardware"]["world_position_seconds"]["boot_forward_axis"] == 50.0


def test_desk_edge_demo_moves_without_pi_and_reports_status(client, monkeypatch):
    monkeypatch.setattr(console, "_DESK_EDGE_DEMO_MODE", True)
    now = [0.0]
    monkeypatch.setattr(console._desk_edge_demo, "_clock", lambda: now[0])
    console._desk_edge_demo.reset(length_seconds=2.0, width_seconds=1.0)

    move = client.post(
        "/app/control",
        json={"action": "forward", "duration": 1.0, "speed": 0.8},
    )
    now[0] = 1.0
    status = client.get("/app/motion/status")

    assert move.status_code == 200
    assert move.json()["pi"]["demo_mode"] is True
    hardware = status.json()["hardware"]
    assert hardware["world_position_seconds"]["boot_forward_axis"] == 1.0
    assert hardware["direction_remaining_seconds"]["forward"] == 1.0
    assert hardware["direction_remaining_seconds"]["backward"] == 3.0


def test_desk_edge_demo_moves_remaining_8cm_then_returns_409(client, monkeypatch):
    monkeypatch.setattr(console, "_DESK_EDGE_DEMO_MODE", True)
    now = [0.0]
    monkeypatch.setattr(console._desk_edge_demo, "_clock", lambda: now[0])
    # 11 cm from centre to the front edge. Move 3 cm first, leaving 8 cm.
    console._desk_edge_demo.reset(length_seconds=11.0 / 3.0, width_seconds=1.0)

    first = client.post(
        "/app/control",
        json={"action": "forward", "duration": 1.0, "speed": 0.8},
    )
    now[0] = 1.0
    rejected = client.post(
        "/app/control",
        json={"action": "forward", "duration": 4.0, "speed": 0.8},
    )

    assert first.status_code == 200
    assert rejected.status_code == 409
    assert rejected.json()["motion"]["duration"] == pytest.approx(8.0 / 3.0)
    assert rejected.json()["motion"]["distance_cm"] == pytest.approx(8.0)

    # The 409 is informational: the shorter safe motion continues to the edge.
    now[0] = 1.0 + 4.0 / 3.0
    halfway = client.get("/app/motion/status").json()["hardware"]
    assert halfway["world_position_seconds"]["boot_forward_axis"] * 3 == pytest.approx(7.0)
    assert halfway["direction_remaining_seconds"]["forward"] * 3 == pytest.approx(4.0)

    now[0] = 1.0 + 8.0 / 3.0
    finished = client.get("/app/motion/status").json()["hardware"]
    assert finished["world_position_seconds"]["boot_forward_axis"] * 3 == pytest.approx(11.0)
    assert finished["direction_remaining_seconds"]["forward"] == pytest.approx(0.0)


def test_settings_rejects_invalid_time(client):
    resp = client.post("/app/settings", json={"dnd": {"start": "25:00"}})
    assert resp.status_code == 400
    assert resp.json()["code"] == 400
    assert cs.get_settings()["dnd"]["start"] == "23:00"


def test_settings_dnd_snooze_special_key(client):
    resp = client.post("/app/settings", json={"dnd_snooze_min": 60})
    assert resp.status_code == 200
    assert resp.json()["settings"]["dnd"]["until_ts"] > 0
    assert cs.is_dnd_active() is True

    assert client.post("/app/settings", json={"dnd_snooze_min": 0}).status_code == 200
    assert cs.is_dnd_active() is False


# ── A1 state ────────────────────────────────────────────────────────────────

def test_state_shape_when_nothing_connected(anon_client):
    body = anon_client.get("/app/state").json()
    assert body["pi_online"] is False and body["pi_age_s"] is None
    assert body["pc_online"] is False and body["pc_age_s"] is None
    assert body["fusion"] is None
    assert body["llm"] == {"ok": None, "last_ok_ts": None, "last_error": None}
    assert body["gates"] == {"move": True, "camera": True, "voice": True}
    assert body["dnd_active"] is False
    assert body["settings"]["persona"]["pet_name"] == "Pip"


def test_state_reports_fusion_and_online_flags(anon_client, monkeypatch):
    import time as _time
    monkeypatch.setattr(server, "_pi_state", _pi_state())
    monkeypatch.setattr(server, "_pi_last_ts", _time.time())

    body = anon_client.get("/app/state").json()
    assert body["pi_online"] is True and body["pi_age_s"] < 5
    assert body["fusion"]["emotion"]["emotion"] == "sad"
    assert body["fusion"]["robot"]["edge_danger"] is False


# ── B5 say ──────────────────────────────────────────────────────────────────

def test_say_preset_forwards_text_to_pi(client, pi_calls):
    resp = client.post("/app/say", json={"preset": "sit_60"})
    assert resp.status_code == 200
    assert resp.json()["code"] == 200

    assert len(pi_calls) == 1
    call = pi_calls[0]
    assert call["url"].endswith("/speak")
    assert call["json"]["text"].strip()          # non-empty spoken text
    assert call["json"]["tone"] == "friendly"
    # A preset names a pre-rendered clip the Pi may already own
    assert call["json"]["voice_key"] == "sit_60"
    # B8 prefs are empty by default → not sent at all
    assert "voice" not in call["json"] and "rate" not in call["json"]


def test_say_preset_text_follows_current_thresholds(client, pi_calls):
    client.post("/app/settings", json={"sit_thresholds_min": {"firm": 45}})
    client.post("/app/say", json={"preset": "sit_60"})
    assert "45" in pi_calls[0]["json"]["text"]


def test_say_attaches_tts_prefs_when_set(client, pi_calls):
    client.post("/app/settings", json={"tts": {"voice": "zh-CN-XiaoxiaoNeural",
                                               "rate": "+10%"}})
    client.post("/app/say", json={"text": "hello", "tone": "warning"})
    assert pi_calls[0]["json"]["voice"] == "zh-CN-XiaoxiaoNeural"
    assert pi_calls[0]["json"]["rate"] == "+10%"
    assert pi_calls[0]["json"]["tone"] == "warning"
    # Free text has no pre-rendered clip to point at
    assert "voice_key" not in pi_calls[0]["json"]


def test_say_rejects_unknown_preset(client, pi_calls):
    resp = client.post("/app/say", json={"preset": "not_a_key"})
    assert resp.status_code == 400
    assert pi_calls == []


def test_say_blocked_when_voice_disabled(client, pi_calls):
    cs.update_settings({"voice_enabled": False})
    resp = client.post("/app/say", json={"preset": "welcome"})
    assert resp.status_code == 403
    assert resp.json()["msg"] == "voice disabled"
    assert pi_calls == []


def test_say_returns_502_when_pi_unreachable(client, monkeypatch):
    def boom(url, **kwargs):
        raise requests.ConnectionError("connection refused")

    monkeypatch.setattr(requests, "post", boom)
    resp = client.post("/app/say", json={"text": "hi"})
    assert resp.status_code == 502
    assert resp.json()["msg"].startswith("Pi unreachable")


# ── B2 / B3 control ─────────────────────────────────────────────────────────

def test_control_forward_forwards_and_records_decision(client, pi_calls):
    resp = client.post("/app/control", json={"action": "forward",
                                             "duration": 99, "speed": 5})
    assert resp.status_code == 200

    call = pi_calls[0]
    assert call["url"].endswith("/move")
    assert call["json"] == {"direction": "forward", "duration": 30.0, "speed": 1.0}

    record = cs.get_decisions(5)[0]
    assert record["source"] == "manual"
    assert record["tool"] == "move_forward"
    assert record["path"] == ["manual"]
    assert record["args"] == {"duration": 30.0, "speed": 1.0}


def test_control_turn_uses_calibrated_quarter_turn(client, pi_calls):
    resp = client.post(
        "/app/control",
        json={"action": "left", "duration": 9.0, "speed": 0.2},
    )

    assert resp.status_code == 200
    assert pi_calls[0]["json"] == {
        "direction": "left",
        "duration": 1.0,
        "speed": 0.8,
        "quarter_turns": 1,
    }


def test_sequence_blocks_manual_move_but_manual_stop_aborts(client, pi_calls, monkeypatch):
    from pc import sequence

    aborted = []
    monkeypatch.setattr(sequence, "is_sequence_active", lambda: True)
    monkeypatch.setattr(
        sequence,
        "abort_sequence",
        lambda reason, stop_robot: aborted.append((reason, stop_robot)) or True,
    )

    move = client.post("/app/control", json={"action": "forward"})
    stop = client.post("/app/control", json={"action": "stop"})

    assert move.status_code == 423
    assert stop.status_code == 200
    assert len(pi_calls) == 1
    assert pi_calls[0]["json"] == {}
    assert pi_calls[0]["timeout"] == 5
    assert pi_calls[0]["url"].endswith("/stop")
    assert aborted == [("manual_stop", False)]


def test_control_preserves_pi_success_payload(client, monkeypatch):
    class Response:
        status_code = 200
        text = ""

        def json(self):
            return {
                "status": "success",
                "duration": 0.75,
                "speed": 0.8,
                "remaining_after_move_seconds": 0.0,
            }

    monkeypatch.setattr(requests, "post", lambda *_args, **_kwargs: Response())

    resp = client.post(
        "/app/control",
        json={"action": "forward", "duration": 2.0, "speed": 0.8},
    )

    assert resp.status_code == 200
    assert resp.json()["pi"]["duration"] == 0.75
    assert resp.json()["pi"]["remaining_after_move_seconds"] == 0.0


def test_control_preserves_pi_budget_exhausted_status(client, monkeypatch):
    class Response:
        status_code = 409
        text = ""

        def json(self):
            return {
                "detail": {
                    "code": "direction_budget_exhausted",
                    "message": "No travel time remains",
                }
            }

    monkeypatch.setattr(requests, "post", lambda *_args, **_kwargs: Response())

    resp = client.post(
        "/app/control",
        json={"action": "forward", "duration": 2.0, "speed": 0.8},
    )

    assert resp.status_code == 409
    assert "direction_budget_exhausted" in resp.json()["msg"]
    assert "unreachable" not in resp.json()["msg"].lower()


def test_control_move_blocked_when_move_disabled(client, pi_calls):
    cs.update_settings({"move_enabled": False})
    resp = client.post("/app/control", json={"action": "forward"})
    assert resp.status_code == 403
    assert resp.json()["msg"] == "movement disabled"
    assert pi_calls == []


def test_control_emergency_stop_always_allowed(client, pi_calls):
    cs.update_settings({"move_enabled": False})
    resp = client.post("/app/control", json={"action": "emergency_stop"})
    assert resp.status_code == 200
    assert pi_calls[0]["url"].endswith("/stop")
    assert pi_calls[0]["json"] == {"emergency": True}
    assert cs.get_decisions(5)[0]["tool"] == "emergency_stop"


def test_control_plain_stop_always_allowed(client, pi_calls):
    cs.update_settings({"move_enabled": False})
    assert client.post("/app/control", json={"action": "stop"}).status_code == 200
    assert pi_calls[0]["json"] == {}


def test_control_rejects_unknown_action(client, pi_calls):
    assert client.post("/app/control", json={"action": "fly"}).status_code == 400
    assert pi_calls == []


def test_control_expression_forwards_and_bypasses_move_gate(client, pi_calls):
    cs.update_settings({"move_enabled": False})   # a screen change is not movement
    resp = client.post("/app/control", json={"action": "expression", "type": "happy"})
    assert resp.status_code == 200
    assert pi_calls[0]["url"].endswith("/set_expression")
    assert pi_calls[0]["json"] == {"type": "happy"}
    assert cs.get_decisions(5)[0]["tool"] == "set_expression"


def test_control_expression_rejects_unknown_type(client, pi_calls):
    assert client.post("/app/control",
                       json={"action": "expression", "type": "confused"}).status_code == 400
    assert pi_calls == []


# ── E1 simulate ─────────────────────────────────────────────────────────────

def test_simulate_injects_state_and_triggers_decision(client, pi_calls, monkeypatch):
    seen = []

    def fake_run_agent(state_str):
        seen.append(state_str)
        return {"tool": "play_voice", "args": {"message": "sit_60"},
                "result": "please take a break", "speak_text": ""}

    monkeypatch.setattr(server, "run_agent", fake_run_agent)

    resp = client.post("/app/simulate", json={
        "emotion": "sad", "confidence": 0.95,
        "current_app": "YouTube", "continuous_minutes": 95, "today_minutes": 240,
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["msg"] == "Decision complete"
    assert len(seen) == 1

    fusion = body["fusion_state"]
    assert fusion["emotion"]["emotion"] == "sad"
    assert fusion["emotion"]["confidence"] == 0.95
    assert fusion["usage"]["current_app"] == "YouTube"
    assert fusion["usage"]["continuous_time"] == 95 * 60
    assert body["action"]["tool"] == "play_voice"

    # The record is written by server._handle_fusion(source=...).
    if "source" in inspect.signature(server._handle_fusion).parameters:
        assert any(r["source"] == "simulate" for r in cs.get_decisions(10))


def test_simulate_defaults_are_quiet(client, pi_calls, monkeypatch):
    monkeypatch.setattr(server, "run_agent",
                        lambda s: {"tool": "noop", "args": {}, "result": ""})
    body = client.post("/app/simulate", json={}).json()
    emotion = body["fusion_state"]["emotion"]
    assert emotion["emotion"] == "neutral" and emotion["face_detected"] is True
    assert body["fusion_state"]["robot"]["edge_danger"] is False


def test_simulate_rejects_non_deepface_emotion(client):
    resp = client.post("/app/simulate", json={"emotion": "tired"})
    assert resp.status_code == 400


# ── A2 / A3 decisions + chat ────────────────────────────────────────────────

def test_decisions_endpoint_returns_newest_first(client, pi_calls, anon_client):
    client.post("/app/control", json={"action": "stop"})
    client.post("/app/control", json={"action": "emergency_stop"})
    decisions = anon_client.get("/app/decisions?limit=5").json()["decisions"]
    assert decisions[0]["tool"] == "emergency_stop"
    assert decisions[1]["tool"] == "stop_robot"


def test_chat_read_and_clear(client, anon_client, monkeypatch):
    monkeypatch.setattr(server, "_chat_history",
                        [{"role": "user", "content": "hi"},
                         {"role": "assistant", "content": "hello"}])
    assert len(anon_client.get("/app/chat").json()["history"]) == 2

    assert client.post("/app/chat/clear").json()["code"] == 200
    assert anon_client.get("/app/chat").json()["history"] == []


# ── D1 / A5 / F1 / D2 / A7 read-only data ───────────────────────────────────

def test_metrics_shape(anon_client):
    body = anon_client.get("/app/metrics").json()
    for key in ("calls", "failures", "avg_latency_ms", "prompt_tokens",
                "completion_tokens", "by_kind", "last_error", "last_ok_ts"):
        assert key in body


def test_effect_shape(anon_client):
    body = anon_client.get("/app/effect").json()
    assert body["total"] == 0 and body["rate"] is None
    assert body["window_min"] == 5
    assert body["events"] == []


def test_logs_returns_lines(anon_client):
    cs._log_buffer.append("12:00:00  test  INFO  hello console")
    lines = anon_client.get("/app/logs?limit=10").json()["lines"]
    assert lines[-1].endswith("hello console")


def test_usage_and_emotion_history_shape(anon_client):
    usage = anon_client.get("/app/usage").json()
    assert set(usage) == {"per_app", "timeline", "today_total_min"}

    cs.record_emotion({"emotion": "happy", "confidence": 0.9, "face_detected": True})
    points = anon_client.get("/app/emotion/history?hours=1").json()["points"]
    assert points[-1]["emotion"] == "happy"


def test_emotion_history_clamps_absurd_hours(anon_client):
    assert anon_client.get("/app/emotion/history?hours=99999").status_code == 200


# ── D4 export ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("kind", ["decisions", "emotion", "usage", "chat"])
def test_export_returns_csv_attachment(anon_client, kind):
    resp = anon_client.get(f"/app/export/{kind}")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/csv")
    assert "attachment" in resp.headers["content-disposition"]
    assert f"pet_{kind}_" in resp.headers["content-disposition"]
    assert resp.text.startswith("﻿")   # BOM keeps Excel happy


def test_export_unknown_kind_is_404(anon_client):
    assert anon_client.get("/app/export/nope").status_code == 404


# ── A6 health ───────────────────────────────────────────────────────────────

def test_health_run_reports_every_check(client, monkeypatch, pi_calls):
    import pc.agent
    monkeypatch.setattr(pc.agent, "llm", _FakeLLM("OK"))

    body = client.post("/app/health/run").json()
    names = [check["name"] for check in body["checks"]]
    assert names == ["pi", "llm", "tts", "env"]
    assert all("latency_ms" in check for check in body["checks"])

    checks = {check["name"]: check for check in body["checks"]}
    assert checks["pi"]["ok"] is True
    assert checks["llm"]["ok"] is True
    # The health probe is counted like any other LLM call (F1).
    assert cs.get_metrics()["by_kind"]["health"]["calls"] == 1


def test_health_llm_failure_does_not_break_other_checks(client, monkeypatch, pi_calls):
    import pc.agent
    monkeypatch.setattr(pc.agent, "llm", _FakeLLM(error=RuntimeError("no api key")))

    checks = {c["name"]: c for c in client.post("/app/health/run").json()["checks"]}
    assert checks["llm"]["ok"] is False
    assert checks["env"]["ok"] in (True, False)   # env probe still ran
    assert cs.get_metrics()["failures"] == 1


# ── D3 report ───────────────────────────────────────────────────────────────

def test_report_generates_text_and_records_metric(client, monkeypatch):
    import pc.agent
    fake = _FakeLLM("<think>drafting</think>You've been on the computer a long time today, remember to get up and move around.")
    monkeypatch.setattr(pc.agent, "llm", fake)

    body = client.post("/app/report", json={"period": "today"}).json()
    assert body["code"] == 200
    assert body["report"].startswith("You've been on the computer")    # <think> stripped
    assert "Pip" in fake.calls[0][0].content                 # persona injected
    assert "Period:" in fake.calls[0][1].content              # stats digest attached
    assert cs.get_metrics()["by_kind"]["report"]["calls"] == 1


def test_report_rejects_unknown_period(client):
    assert client.post("/app/report", json={"period": "year"}).status_code == 400
