"""Voice profiles: the one recipe shared by the Pi speaker, PC fallback and clip builder."""

from voice import profiles


def test_default_profile_is_baymax_and_unknown_names_fall_back(monkeypatch):
    monkeypatch.delenv("TTS_PROFILE", raising=False)
    assert profiles.active_profile().name == "baymax"
    monkeypatch.setenv("TTS_PROFILE", "rocky")
    assert profiles.active_profile().name == "rocky"
    monkeypatch.setenv("TTS_PROFILE", "no-such-voice")
    assert profiles.active_profile().name == "baymax"
    assert profiles.active_profile("BAYMAX").name == "baymax"


def test_edge_params_precedence_request_then_env_then_profile(monkeypatch):
    monkeypatch.delenv("TTS_VOICE", raising=False)
    baymax = profiles.PROFILES["baymax"]

    assert profiles.edge_params(baymax, "friendly") == {
        "voice": "en-US-AndrewNeural", "rate": "-30%", "volume": "+0%", "pitch": "-8Hz",
    }
    monkeypatch.setenv("TTS_VOICE", "en-US-ChristopherNeural")
    assert profiles.edge_params(baymax, "warning")["voice"] == "en-US-ChristopherNeural"
    assert profiles.edge_params(baymax, "warning", voice="en-GB-RyanNeural", rate="+3%") == {
        "voice": "en-GB-RyanNeural", "rate": "+3%", "volume": "+5%", "pitch": "+0Hz",
    }
    # unknown tone → the profile's normal settings
    assert profiles.edge_params(baymax, "shouting")["rate"] == "-32%"


def test_rocky_profile_keeps_the_previous_voice_chain(monkeypatch):
    monkeypatch.delenv("TTS_VOICE", raising=False)
    rocky = profiles.PROFILES["rocky"]
    assert profiles.edge_params(rocky, "normal") == {
        "voice": "en-US-GuyNeural", "rate": "-8%", "volume": "+0%", "pitch": "+0Hz",
    }
    assert profiles.sox_command(rocky, "in.wav", "out.wav")[:5] == ["sox", "in.wav", "out.wav", "pitch", "150"]
    assert "chorus" in profiles.sox_command(rocky, "in.wav", "out.wav")
    assert "chorus" not in profiles.sox_command(profiles.PROFILES["baymax"], "in.wav", "out.wav")


def test_pc_side_notices_follow_the_active_profile(monkeypatch):
    """voice/tts.py (PC fallback notices) uses the same recipe as the robot; note that
    with the rocky profile the warning-tone rate became +2% instead of the old PC-only +10%."""
    from voice import tts

    monkeypatch.delenv("TTS_VOICE", raising=False)
    monkeypatch.delenv("TTS_PROFILE", raising=False)
    assert tts.edge_kwargs("warning") == {"voice": "en-US-AndrewNeural", "rate": "-24%", "volume": "+5%", "pitch": "+0Hz"}
    monkeypatch.setenv("TTS_PROFILE", "rocky")
    assert tts.edge_kwargs("warning") == {"voice": "en-US-GuyNeural", "rate": "+2%", "volume": "+15%", "pitch": "+0Hz"}


def test_espeak_command_applies_rate_on_top_of_the_profile_speed():
    rocky = profiles.PROFILES["rocky"]
    cmd = profiles.espeak_command(rocky, "Hello", "normal", "+10%")
    assert cmd == ["espeak-ng", "-v", "en-us", "-s", "165", "-p", "50", "-a", "180", "Hello"]
    assert profiles.espeak_command(rocky, "Hi", "friendly")[4] == "130"
    baymax = profiles.espeak_command(profiles.PROFILES["baymax"], "Hi", "warning", "-50%")
    assert baymax[4] == "75" and baymax[6] == "35"
