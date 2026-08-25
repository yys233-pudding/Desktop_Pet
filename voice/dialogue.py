"""Wake-prefix and spoken-dialogue session helpers.

The microphone loops use ``VOICE_WAKE_PREFIX`` to open a short conversational
session.  The agent emits a machine-readable dialogue marker which is removed
before TTS playback.
"""

from __future__ import annotations

import os
import re


WAKE_PREFIX = os.getenv(
    "VOICE_WAKE_PREFIX",
    os.getenv("WAKE_PHRASE", "Pip"),
).strip() or "Pip"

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
    prefix: str = WAKE_PREFIX,
) -> tuple[bool, str]:
    """Return whether *text* starts with *prefix* and the remaining command.

    Matching is case-insensitive, requires complete words, and tolerates
    punctuation.  For example, ``Pip, turn left`` returns ``(True,
    "turn left")`` while ``pipeline`` does not activate ``Pip``.
    """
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
