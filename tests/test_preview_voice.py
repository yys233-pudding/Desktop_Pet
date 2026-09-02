"""The desktop voice preview renders the same recipe as the Pi and picks a local player."""

import importlib.util
import os


def _load():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "scripts", "preview_voice.py")
    spec = importlib.util.spec_from_file_location("preview_voice", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_render_plan_pairs_profiles_with_voice_overrides():
    preview = _load()
    plan = preview.render_plan(["rocky", "baymax"], [])
    assert [(p.name, v) for p, v in plan] == [("rocky", ""), ("baymax", "")]

    plan = preview.render_plan(["baymax"], ["en-US-AndrewNeural", "en-US-ChristopherNeural"])
    assert [(p.name, v) for p, v in plan] == [("baymax", "en-US-AndrewNeural"), ("baymax", "en-US-ChristopherNeural")]


def test_playback_command_prefers_afplay_on_mac_and_degrades_on_linux(monkeypatch):
    preview = _load()
    assert preview.playback_command("x.wav", "Darwin") == ["afplay", "x.wav"]
    assert preview.playback_command("x.mp3", "Darwin") == ["afplay", "x.mp3"]

    monkeypatch.setattr(preview.shutil, "which", lambda name: "/usr/bin/aplay" if name == "aplay" else None)
    assert preview.playback_command("x.wav", "Linux") == ["aplay", "-q", "x.wav"]
    assert preview.playback_command("x.mp3", "Linux") is None      # aplay cannot play mp3, nothing else installed
    assert preview.playback_command("x.wav", "Windows") is None


def test_default_text_follows_the_language():
    """--text may be omitted; an English sample sentence would not exercise a Chinese voice."""
    preview = _load()
    assert preview.default_text() == preview.DEFAULT_TEXT
    assert preview.default_text("en") == preview.DEFAULT_TEXT
    assert preview.default_text("zh") == preview.DEFAULT_TEXT_ZH


def test_cli_rejects_unknown_profile_and_language():
    preview = _load()
    import pytest
    with pytest.raises(SystemExit):
        preview.main(["--profile", "baymex", "--no-play"])
    with pytest.raises(SystemExit):
        preview.main(["--language", "de", "--no-play"])
