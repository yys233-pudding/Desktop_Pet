"""
comm/auth.py
============
Shared-secret authentication module.

PC and Pi authenticate each other via the X-Pet-Secret request header.
All HTTP endpoints (pc/server.py, pi/server.py) must validate this header.

Configuration:
    Set PET_SECRET=your_secret_key in .env
    PC and Pi must use the same secret key.
"""

from __future__ import annotations

import os
import logging
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

PET_SECRET = os.getenv("PET_SECRET", "desktop-pet-dev-secret-2026")
SECRET_HEADER = "X-Pet-Secret"


def get_secret_headers() -> dict[str, str]:
    """Return headers containing the secret (used by sender)."""
    return {SECRET_HEADER: PET_SECRET}


def verify_secret(header_value: str | None) -> bool:
    """Verify that the secret in the request header matches (used by receiver)."""
    if not header_value:
        return False
    return header_value == PET_SECRET
