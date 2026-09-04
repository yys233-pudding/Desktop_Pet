"""Bilingual wake aliases, language detection and canned phrases (voice/dialogue.py)."""

from voice import dialogue
from voice.dialogue import (
    normalize_language,
    phrase,
    split_wake_prefix,
    text_language,
    wake_name,
)


def test_aliases_are_parsed_from_any_common_separator():
    assert dialogue._split_aliases("Pip, 皮普;小派、pip|Pip") == ("Pip", "皮普", "小派")
    assert dialogue._split_aliases("") == ()
    assert dialogue.WAKE_PREFIX == dialogue.WAKE_PREFIXES[0]


def test_chinese_alias_matches_with_or_without_punctuation():
    aliases = ("Pip", "皮普")
    assert split_wake_prefix("皮普，向前走", aliases) == (True, "向前走")
    assert split_wake_prefix("皮普向前走", aliases) == (True, "向前走")
    assert split_wake_prefix("  皮普。", aliases) == (True, "")
    assert split_wake_prefix("你好皮普", aliases) == (False, "你好皮普")


def test_latin_alias_accepts_a_following_ideograph_as_a_boundary():
    aliases = ("Pip", "皮普")
    assert split_wake_prefix("Pip向前走", aliases) == (True, "向前走")
    assert split_wake_prefix("Pip, turn left", aliases) == (True, "turn left")
    assert split_wake_prefix("pipeline", aliases) == (False, "pipeline")
    assert split_wake_prefix("please ask Pip", aliases) == (False, "please ask Pip")


def test_string_prefix_keeps_the_old_single_alias_behaviour():
    assert split_wake_prefix("Hey Rocky! hello", "Hey Rocky") == (True, "hello")
    assert split_wake_prefix("PIP, turn left", "Pip") == (True, "turn left")
    assert split_wake_prefix("小派你好", "Pip,小派") == (True, "你好")


def test_default_aliases_come_from_the_module(monkeypatch):
    monkeypatch.setattr(dialogue, "WAKE_PREFIXES", ("Rocky", "洛基"))
    assert split_wake_prefix("洛基 停下") == (True, "停下")
    assert split_wake_prefix("Pip stop") == (False, "Pip stop")


def test_text_language_prefers_chinese_when_ideographs_dominate():
    assert text_language("Hello there") == "en"
    assert text_language("你好") == "zh"
    assert text_language("Pip 你好") == "zh"
    assert text_language("好") == "zh"
    assert text_language("OK 好") == "en"
    assert text_language("") == "en"
    assert text_language(None) == "en"


def test_normalize_language_accepts_loose_tags():
    assert normalize_language("zh-CN") == "zh"
    assert normalize_language("ZH_cn") == "zh"
    assert normalize_language("cmn") == "zh"
    assert normalize_language("en-US") == "en"
    assert normalize_language("English") == "en"
    assert normalize_language("fr") == ""
    assert normalize_language(None) == ""


def test_wake_name_picks_the_alias_in_the_right_script(monkeypatch):
    monkeypatch.setattr(dialogue, "WAKE_PREFIXES", ("Pip", "皮普", "小派"))
    assert wake_name("en") == "Pip"
    assert wake_name("zh") == "皮普"
    assert wake_name(None) == "Pip"
    monkeypatch.setattr(dialogue, "WAKE_PREFIXES", ("Pip",))
    assert wake_name("zh") == "Pip"


def test_phrases_are_localised_and_fall_back_to_english():
    assert phrase("wake_ack", "en") == "Yes?"
    assert phrase("wake_ack", "zh") == "嗯？"
    assert phrase("not_caught", "zh-CN") == "抱歉，我没听清。"
    assert phrase("error", "fr") == "Something went wrong. Please try again."
    assert phrase("not_understood", None).startswith("Sorry")
