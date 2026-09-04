"""Wake-prefix and spoken-dialogue session helpers.

The microphone loops use ``WAKE_PREFIX`` (sourced from the ``VOICE_WAKE_PREFIX``
env var, or ``pc/console_state.settings.persona.pet_name`` once the operator
has saved the bot-name field in the web console) to open a short conversational
session.  The agent emits a machine-readable dialogue marker which is removed
before TTS playback.
"""

from __future__ import annotations

import os
import re
import threading


# Module-level mutable. Initial value comes from the env at import time so
# existing deployments keep working unchanged. The web console replaces it at
# runtime via set_wake_prefix(); pc/console_state.py propagates each save to
# both this module and the Pi's matching module variable.
WAKE_PREFIX = (
    os.getenv("VOICE_WAKE_PREFIX", os.getenv("VOICE_PHRASE", "Tommy")).strip() or "Tommy"
)[:20]

_wake_prefix_lock = threading.Lock()


def get_wake_prefix() -> str:
    """Return the current wake prefix (thread-safe)."""
    with _wake_prefix_lock:
        return WAKE_PREFIX


def set_wake_prefix(value) -> str:
    """Validate and store a new wake prefix.

    Empty / whitespace-only values are rejected so the bot never goes deaf.
    Length is capped to 20 characters to match the persona.pet_name validator
    on the PC side (the source of truth).

    Returns the value that was actually stored.
    """
    cleaned = str(value or "").strip()[:20]
    if not cleaned:
        raise ValueError("wake prefix must not be empty")
    global WAKE_PREFIX
    with _wake_prefix_lock:
        WAKE_PREFIX = cleaned
    return WAKE_PREFIX


DIALOGUE_IDLE_TIMEOUT = max(
    0.1,
    float(os.getenv("DIALOGUE_IDLE_TIMEOUT", "5.0")),
)

_DIALOGUE_MARKER_RE = re.compile(
    r"\[\[\s*dialogue\s*:\s*(continue|end|ended)\s*\]\]",
    flags=re.IGNORECASE,
)


def split_wake_prefix(
    text: str,
    prefix: str | None = None,
) -> tuple[bool, str]:
    """Return whether *text* starts with *prefix* and the remaining command.

    ``prefix`` defaults to the current ``WAKE_PREFIX`` (read at call time, so
    runtime updates from the console take effect on the next call). Tests can
    still pass an explicit prefix to avoid touching module state.

    Matching is case-insensitive, requires complete words, and tolerates
    punctuation.  For example, ``Pip, turn left`` returns ``(True,
    "turn left")`` while ``pipeline`` does not activate ``Pip``.
    """
    if prefix is None:
        prefix = get_wake_prefix()
    words = re.findall(r"\w+", prefix, flags=re.UNICODE)
    if not words:
        return False, text.strip()

    separator = r"[\W_]+"
    pattern = r"^\s*" + separator.join(re.escape(word) for word in words)
    pattern += r"(?=$|[\W_])(?:[\W_]+)?"
    match = re.match(pattern, text, flags=re.IGNORECASE | re.UNICODE)
    if match is None:
        return False, text.strip()
    return True, text[match.end():].strip()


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
