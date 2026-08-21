"""Shared expression names used by the PC agent and Raspberry Pi executor."""

from __future__ import annotations

from typing import Literal, get_args


ExpressionName = Literal[
    "happy",
    "sad",
    "angry",
    "neutral",
    "tired",
    "warning",
]

EXPRESSION_NAMES = frozenset(get_args(ExpressionName))
