"""Wake-prefix, language and spoken-dialogue session helpers.

The microphone loops use ``VOICE_WAKE_PREFIX`` to open a short conversational
session.  It holds one or more aliases separated by commas (``Pip,皮普``) so the
pet answers to its name in every language the recogniser may produce.  The web
console replaces the aliases at runtime via ``set_wake_prefix()`` (sourced from
``pc/console_state.settings.persona.pet_name`` once the operator saves the
bot-name field); pc/console_state.py propagates each save to both this module
and the Pi's matching module state.  The agent emits a machine-readable
dialogue marker which is removed before TTS playback.  ``text_language``
decides which voice speaks a reply.
"""

from __future__ import annotations

import os
import re
import threading
from typing import Iterable

SUPPORTED_LANGUAGES = ("en", "zh")

# CJK unified ideographs (plus extension A and compatibility ideographs).
_IDEOGRAPH_CLASS = r"㐀-䶿一-鿿豈-﫿"
_IDEOGRAPH_RE = re.compile(f"[{_IDEOGRAPH_CLASS}]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_ALIAS_SEPARATOR_RE = re.compile(r"[,，;；、|]")


def _split_aliases(raw: str | None) -> tuple[str, ...]:
    """``"Pip, 皮普;pip"`` → ``("Pip", "皮普")`` (order kept, case-insensitive dedupe)."""
    seen: set[str] = set()
    aliases: list[str] = []
    for part in _ALIAS_SEPARATOR_RE.split(raw or ""):
        alias = part.strip()
        key = alias.lower()
        if alias and key not in seen:
            seen.add(key)
            aliases.append(alias)
    return tuple(aliases)


# Module-level mutable. Initial value comes from the env at import time so
# existing deployments keep working unchanged. The web console replaces it at
# runtime via set_wake_prefix().
WAKE_PREFIXES: tuple[str, ...] = _split_aliases(
    os.getenv("VOICE_WAKE_PREFIX", os.getenv("WAKE_PHRASE", "Pip,皮普")),
) or ("Pip",)
# First alias: what log lines and the English STT prompt call the pet.
WAKE_PREFIX: str = WAKE_PREFIXES[0]

_wake_prefix_lock = threading.Lock()

DIALOGUE_IDLE_TIMEOUT = max(
    0.1,
    float(os.getenv("DIALOGUE_IDLE_TIMEOUT", "5.0")),
)

_DIALOGUE_MARKER_RE = re.compile(
    r"\[\[\s*dialogue\s*:\s*(continue|end|ended)\s*\]\]",
    flags=re.IGNORECASE,
)

# Short canned lines the Pi loop speaks on its own (no LLM involved).
PHRASES = {
    "en": {
        "wake_ack": "Yes?",
        "not_caught": "Sorry, I didn't catch that.",
        "not_understood": "Sorry, I didn't understand that.",
        "error": "Something went wrong. Please try again.",
    },
    "zh": {
        "wake_ack": "嗯？",
        "not_caught": "抱歉，我没听清。",
        "not_understood": "抱歉，我没听懂。",
        "error": "出了点问题，请再试一次。",
    },
}


# ── Wake prefix runtime access ──────────────────────────────────────────────

def get_wake_prefix() -> str:
    """Return the current primary wake prefix (thread-safe)."""
    with _wake_prefix_lock:
        return WAKE_PREFIX


def set_wake_prefix(value) -> str:
    """Validate and store new wake alias(es).

    Empty / whitespace-only values are rejected so the bot never goes deaf.
    Length is capped to 20 characters to match the persona.pet_name validator
    on the PC side (the source of truth).  A comma-separated value stores
    multiple aliases (e.g. ``"Pip,皮普"``).

    Returns the value that was actually stored (the primary alias).
    """
    cleaned = str(value or "").strip()[:20]
    if not cleaned:
        raise ValueError("wake prefix must not be empty")
    aliases = _split_aliases(cleaned) or (cleaned,)
    global WAKE_PREFIX, WAKE_PREFIXES
    with _wake_prefix_lock:
        WAKE_PREFIXES = aliases
        WAKE_PREFIX = aliases[0]
    return WAKE_PREFIX


# ── Language helpers ────────────────────────────────────────────────────────

def has_ideographs(text: str | None) -> bool:
    """True when *text* contains at least one CJK ideograph."""
    return bool(_IDEOGRAPH_RE.search(text or ""))


def text_language(text: str | None) -> str:
    """``"zh"`` when *text* reads as Chinese, otherwise ``"en"``.

    Chinese wins with two or more ideographs, or with a single ideograph and no
    Latin letters at all; anything else (including empty text) is English so an
    English voice is never asked to read a Chinese sentence and vice versa.
    """
    cjk = len(_IDEOGRAPH_RE.findall(text or ""))
    if cjk == 0:
        return "en"
    latin = len(_LATIN_RE.findall(text or ""))
    return "zh" if cjk >= 2 or latin == 0 else "en"


def normalize_language(code: object) -> str:
    """Map loose language tags to ``"en"`` / ``"zh"``; anything else → ``""``."""
    raw = str(code or "").strip().lower().replace("_", "-")
    if not raw:
        return ""
    head = raw.split("-", 1)[0]
    if head in ("zh", "cmn", "chinese", "mandarin", "yue"):
        return "zh"
    if head in ("en", "eng", "english"):
        return "en"
    return ""


def wake_name(language: str | None = None) -> str:
    """The alias to mention in prompts for one language (CJK for zh, Latin otherwise)."""
    want_cjk = normalize_language(language) == "zh"
    for alias in WAKE_PREFIXES:
        if has_ideographs(alias) == want_cjk:
            return alias
    return WAKE_PREFIXES[0]


def phrase(key: str, language: str | None = None) -> str:
    """A canned Pi phrase in *language* (falls back to English)."""
    table = PHRASES.get(normalize_language(language) or "en", PHRASES["en"])
    return table.get(key) or PHRASES["en"][key]


# ── Wake prefix matching ────────────────────────────────────────────────────

def _alias_pattern(alias: str) -> re.Pattern | None:
    """Regex matching *alias* at the start of an utterance, tolerating punctuation."""
    leading = r"^[\s\W_]*"
    trailing = r"(?:[\W_]+)?"
    if has_ideographs(alias):
        # Chinese has no word boundaries: the alias itself is the whole match.
        return re.compile(leading + re.escape(alias) + trailing, flags=re.IGNORECASE | re.UNICODE)
    words = re.findall(r"\w+", alias, flags=re.UNICODE)
    if not words:
        return None
    separator = r"[\W_]+"
    # A Latin alias must end at a word boundary ("pipeline" does not wake "Pip");
    # a following ideograph counts as a boundary because Whisper writes "Pip向前走".
    boundary = rf"(?=$|[\W_]|[{_IDEOGRAPH_CLASS}])"
    return re.compile(
        leading + separator.join(re.escape(word) for word in words) + boundary + trailing,
        flags=re.IGNORECASE | re.UNICODE,
    )


def _as_aliases(prefix: str | Iterable[str] | None) -> tuple[str, ...]:
    if prefix is None:
        return WAKE_PREFIXES
    if isinstance(prefix, str):
        return _split_aliases(prefix) or (prefix.strip(),)
    return tuple(alias for alias in prefix if alias and alias.strip())


def split_wake_prefix(
    text: str,
    prefix: str | Iterable[str] | None = None,
) -> tuple[bool, str]:
    """Return whether *text* starts with a wake alias and the remaining command.

    *prefix* defaults to the current ``WAKE_PREFIXES`` (read at call time, so
    runtime updates from the console take effect on the next call); a string is
    split on commas so ``"Pip,皮普"`` is two aliases while ``"Hey Rocky"`` stays
    one.  Matching is case-insensitive and tolerates punctuation:
    ``Pip, turn left`` and ``皮普，向前走`` both open a session, ``pipeline``
    and ``你好皮普`` do not.
    """
    text = text or ""
    for alias in _as_aliases(prefix):
        pattern = _alias_pattern(alias)
        if pattern is None:
            continue
        match = pattern.match(text)
        if match is not None:
            return True, text[match.end():].strip()
    return False, text.strip()


def extract_dialogue_state(
    text: str,
    *,
    default_ended: bool = True,
) -> tuple[str, bool]:
    """Remove the LLM control marker and return ``(spoken_text, ended)``.

    Missing or malformed markers fail closed by default so the microphone does
    not remain in an open dialogue session indefinitely.
    """
    matches = list(_DIALOGUE_MARKER_RE.finditer(text or ""))
    ended = default_ended
    if matches:
        ended = matches[-1].group(1).lower() != "continue"
    spoken_text = _DIALOGUE_MARKER_RE.sub("", text or "").strip()
    return spoken_text, ended
