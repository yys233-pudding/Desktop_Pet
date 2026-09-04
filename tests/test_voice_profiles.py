"""Voice profiles: the one recipe shared by the Pi speaker, PC fallback and clip builder."""

import pytest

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
    """English (the default language) keeps the pre-existing precedence."""
    monkeypatch.delenv("TTS_VOICE", raising=False)
    baymax = profiles.PROFILES["baymax"]

    assert profiles.edge_params(baymax, "friendly") == {
        "voice": "en-US-AndrewNeural", "rate": "-30%", "volume": "+0%", "pitch": "-8Hz",
    }
    monkeypatch.setenv("TTS_VOICE", "en-US-ChristopherNeural")
    assert profiles.edge_params(baymax, "warning")["voice"] == "en-US-ChristopherNeural"
    assert profiles.edge_params(baymax, tone="warning", voice="en-GB-RyanNeural", rate="+3%") == {
        "voice": "en-GB-RyanNeural", "rate": "+3%", "volume": "+5%", "pitch": "+0Hz",
    }
    # unknown tone → the profile's normal settings
    assert profiles.edge_params(baymax, "shouting")["rate"] == "-32%"


@pytest.mark.parametrize("voice,language,supported", [
    ("zh-CN-YunxiNeural", "zh", True),
    ("zh-CN-XiaoxiaoNeural", "zh", True),
    ("en-US-AndrewMultilingualNeural", "zh", True),
    ("en-US-GuyNeural", "zh", False),
    ("en-GB-RyanNeural", "zh", False),
    ("", "zh", False),
    ("en-US-GuyNeural", "en", True),
    ("en-US-AndrewMultilingualNeural", "en", True),
    ("zh-CN-YunxiNeural", "en", False),
    ("", "en", False),
    ("en-US-GuyNeural", "fr", True),        # unknown tags are treated as English
    ("zh-CN-YunxiNeural", "fr", False),
])
def test_voice_supports_matches_the_locale_in_the_voice_name(voice, language, supported):
    assert profiles.voice_supports(voice, language) is supported


def test_edge_params_speaks_chinese_with_the_profile_chinese_voice(monkeypatch):
    monkeypatch.delenv("TTS_VOICE", raising=False)
    baymax, rocky = profiles.PROFILES["baymax"], profiles.PROFILES["rocky"]

    # baymax keeps its timbre in Chinese via Andrew's multilingual sibling
    assert profiles.edge_params(baymax, "normal", language="zh") == {
        "voice": "en-US-AndrewMultilingualNeural", "rate": "-32%", "volume": "+0%", "pitch": "-5Hz",
    }
    assert profiles.edge_params(rocky, "normal", language="zh")["voice"] == "zh-CN-YunxiNeural"
    assert profiles.edge_params(rocky, "normal", language="zh-CN")["voice"] == "zh-CN-YunxiNeural"
    # unknown / empty language → English
    assert profiles.edge_params(rocky, "normal", language="fr")["voice"] == "en-US-GuyNeural"
    assert profiles.edge_params(rocky, "normal", language="")["voice"] == "en-US-GuyNeural"
    # pacing is the same in both languages
    english = profiles.edge_params(baymax, "warning")
    chinese = profiles.edge_params(baymax, "warning", language="zh")
    assert [chinese[k] for k in ("rate", "volume", "pitch")] == [english[k] for k in ("rate", "volume", "pitch")]


def test_a_voice_override_that_cannot_speak_the_language_is_ignored(monkeypatch):
    monkeypatch.delenv("TTS_VOICE", raising=False)
    rocky = profiles.PROFILES["rocky"]

    # an English-only console voice must not be handed a Chinese sentence …
    assert profiles.edge_params(rocky, "normal", voice="en-US-GuyNeural", language="zh")["voice"] == "zh-CN-YunxiNeural"
    # … while a Chinese or multilingual override is honoured
    assert profiles.edge_params(rocky, "normal", voice="zh-CN-XiaoxiaoNeural", language="zh")["voice"] == "zh-CN-XiaoxiaoNeural"
    assert profiles.edge_params(
        rocky, "normal", voice="en-US-AndrewMultilingualNeural", language="zh",
    )["voice"] == "en-US-AndrewMultilingualNeural"
    # the mirror image: a Chinese-only override never reads English
    assert profiles.edge_params(rocky, "normal", voice="en-GB-RyanNeural")["voice"] == "en-GB-RyanNeural"
    assert profiles.edge_params(rocky, "normal", voice="zh-CN-YunxiNeural")["voice"] == "en-US-GuyNeural"

    # the environment override follows the same rule
    monkeypatch.setenv("TTS_VOICE", "en-US-GuyNeural")
    assert profiles.edge_params(rocky, "normal", language="zh")["voice"] == "zh-CN-YunxiNeural"
    assert profiles.edge_params(rocky, "normal")["voice"] == "en-US-GuyNeural"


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


def test_pc_side_notices_switch_voice_for_a_chinese_notice(monkeypatch):
    from voice import tts

    monkeypatch.delenv("TTS_VOICE", raising=False)
    monkeypatch.delenv("TTS_PROFILE", raising=False)
    assert tts.edge_kwargs("normal", "zh")["voice"] == "en-US-AndrewMultilingualNeural"
    assert tts.edge_kwargs("normal")["voice"] == "en-US-AndrewNeural"
    monkeypatch.setenv("TTS_PROFILE", "rocky")
    assert tts.edge_kwargs("normal", "zh")["voice"] == "zh-CN-YunxiNeural"


def test_speak_derives_the_language_from_the_text(monkeypatch):
    """speak() never asks an English voice to read a Chinese notice."""
    pytest.importorskip("edge_tts")
    from voice import tts

    spoken = []

    async def fake_edge(text, tone="normal", language=""):
        spoken.append((text, tone, language))

    monkeypatch.setattr(tts, "_speak_edge_async", fake_edge)
    tts.speak("该起来活动一下了。", "friendly")
    tts.speak("Time to stand up.", "friendly")
    assert [entry[2] for entry in spoken] == ["zh", "en"]


def test_espeak_command_applies_rate_on_top_of_the_profile_speed():
    rocky = profiles.PROFILES["rocky"]
    cmd = profiles.espeak_command(rocky, "Hello", "normal", "+10%")
    assert cmd == ["espeak-ng", "-v", "en-us", "-s", "165", "-p", "50", "-a", "200", "Hello"]
    assert profiles.espeak_command(rocky, "Hi", "friendly")[4] == "130"
    baymax = profiles.espeak_command(profiles.PROFILES["baymax"], "Hi", "warning", "-50%")
    assert baymax[4] == "75" and baymax[6] == "35"


def test_espeak_command_reads_chinese_with_the_mandarin_voice():
    rocky = profiles.PROFILES["rocky"]
    assert profiles.espeak_command(rocky, "你好", "normal", "", "zh")[:3] == ["espeak-ng", "-v", "cmn"]
    assert profiles.espeak_command(rocky, "你好", "normal", "", "zh-CN")[2] == "cmn"
    assert profiles.espeak_command(rocky, "Hello", "normal")[2] == "en-us"
    assert profiles.espeak_command(rocky, "Hello", "normal", "", "fr")[2] == "en-us"
    # the language changes the voice, not the pacing: 130 wpm +10% → 143
    assert profiles.espeak_command(rocky, "你好", "friendly", "+10%", "zh")[4] == "143"
