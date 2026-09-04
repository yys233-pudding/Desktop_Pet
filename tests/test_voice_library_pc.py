"""PC side of the voice library: play_voice actions carry their key to the Pi, and the
builder collects the same texts the tools speak."""

import importlib.util
import os

from pc import console_state, server


def _load_builder():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "scripts", "build_voice_library.py")
    spec = importlib.util.spec_from_file_location("build_voice_library", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_play_voice_action_sends_its_key_to_the_pi(monkeypatch):
    sent = []
    monkeypatch.setattr(server.requests, "post", lambda url, json, **k: sent.append(json))

    server._play_action_on_pi({"tool": "play_voice", "args": {"message": "welcome"}, "result": "Welcome back!"})
    server._play_action_on_pi({"tool": "robot_speak", "args": {"text": "Hi", "tone": "normal"}, "result": "Hi"})

    assert sent == [
        {"text": "Welcome back!", "tone": "friendly", "language": "en",
         "voice_key": "welcome"},
        {"text": "Hi", "tone": "normal", "language": "en"},
    ]


def test_builder_collects_the_twelve_reminders_following_thresholds(tmp_path):
    builder = _load_builder()
    console_state.update_settings({"sit_thresholds_min": {"gentle": 25, "firm": 45, "urgent": 95}})

    texts = builder.collect_texts()

    assert len(texts) == 12 and "welcome" in texts and "happy_hi" in texts
    assert "45" in texts["sit_60"]           # sit_* wording follows the console thresholds
    assert texts["welcome"] == "Welcome back!"


def test_builder_extra_lines_and_manifest(tmp_path):
    builder = _load_builder()
    extra = tmp_path / "extra.txt"
    extra.write_text("# comment\nbye=Goodbye, see you soon.\nintro = Hello, I am Pip.\n", encoding="utf-8")

    texts = builder.collect_texts(str(extra))
    assert texts["bye"] == "Goodbye, see you soon."
    assert texts["intro"] == "Hello, I am Pip."

    path = builder.write_manifest(str(tmp_path), "baymax", "friendly", {"bye": texts["bye"]})
    import json
    manifest = json.loads(open(path, encoding="utf-8").read())
    assert manifest == {"profile": "baymax", "tone": "friendly",
                        "clips": {"bye": {"text": "Goodbye, see you soon.", "file": "bye.wav"}}}


def test_builder_rejects_unknown_profile_instead_of_silently_rendering_rocky(capsys):
    builder = _load_builder()
    import pytest
    with pytest.raises(SystemExit):
        builder.main(["--list", "--profile", "baymex"])
    assert "unknown profile" in capsys.readouterr().err


def test_builder_rejects_bad_extra_lines(tmp_path):
    builder = _load_builder()
    bad = tmp_path / "bad.txt"
    bad.write_text("Bad Key=hello\n", encoding="utf-8")
    import pytest
    with pytest.raises(ValueError):
        builder.collect_texts(str(bad))
