"""Shared test fixtures.

Isolates pc/console_state runtime files into tmp_path and resets its
in-memory state between tests, so tests never touch the real data/ dir
and never leak settings/cooldowns/metrics into each other.
"""
import os
os.environ.setdefault("OPENAI_API_KEY", "test-key-not-real")
# Tests trigger several decisions back-to-back; the production default of a
# 300s minimum interval between LLM decisions would swallow all but the first.
os.environ.setdefault("LLM_MIN_INTERVAL_SECONDS", "0")

import copy

import pytest

from pc import console_state as cs


@pytest.fixture(autouse=True)
def _isolate_console_state(tmp_path, monkeypatch):
    monkeypatch.setattr(cs, "SETTINGS_FILE", str(tmp_path / "settings.json"))
    monkeypatch.setattr(cs, "DECISIONS_FILE", str(tmp_path / "decisions.jsonl"))
    monkeypatch.setattr(cs, "EMOTION_FILE", str(tmp_path / "emotion_history.jsonl"))
    monkeypatch.setattr(cs, "USAGE_FILE", str(tmp_path / "usage_history.jsonl"))
    monkeypatch.setattr(cs, "_last_emotion_write", 0.0)
    monkeypatch.setattr(cs, "_last_emotion_sig", None)
    monkeypatch.setattr(cs, "_last_usage_write", 0.0)
    monkeypatch.setattr(cs, "_per_app_date", "")
    with cs._lock:
        cs._settings.clear()
        cs._settings.update(copy.deepcopy(cs.DEFAULT_SETTINGS))
        cs._decisions.clear()
        cs._last_reminder_ts.clear()
        cs._pending_effects.clear()
        cs._effect_events.clear()
        cs._per_app_today.clear()
        cs._log_buffer.clear()
        cs._metrics.update({
            "calls": 0, "failures": 0, "total_latency_ms": 0.0,
            "prompt_tokens": 0, "completion_tokens": 0,
            "last_error": None, "last_ok_ts": None, "by_kind": {},
        })
    yield
