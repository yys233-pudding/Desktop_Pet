"""Render one large emoji and write it to the Raspberry Pi framebuffer.

The implementation intentionally follows ``pc/vision/test_touch``: Pillow
builds a complete RGB image, which is converted to little-endian RGB565 and
written to ``/dev/fb0`` through ``mmap``.
"""

from __future__ import annotations

import mmap
import os
import struct
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from comm.expressions import EXPRESSION_NAMES, ExpressionName


FB_DEVICE = os.getenv("PET_FRAMEBUFFER", "/dev/fb0")
FB_VIRTUAL_SIZE_PATH = os.getenv(
    "PET_FRAMEBUFFER_SIZE_PATH",
    "/sys/class/graphics/fb0/virtual_size",
)

BACKGROUND_COLOR = (15, 15, 25)
EMOJI_COLOR = (255, 255, 255)

# Let every expression use almost the entire panel. Keep a small 2% margin to
# avoid clipping antialiased pixels at the bezel.
EXPRESSION_FILL_RATIO = 1.00

# Keep the emoji characters already proven by test_touch wherever the
# expression names overlap. ``warning`` reuses its fear emoji; ``tired`` is
# the only additional state required by the public set_expression contract.
EMOJI_BY_EXPRESSION: dict[ExpressionName, str] = {
    "happy": "😊",
    "sad": "😢",
    "angry": "😠",
    "neutral": "😐",
    "tired": "😴",
    "warning": "😨",
}

FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)


class DisplayError(RuntimeError):
    """The expression could not be rendered or written to the framebuffer."""


def _read_width_height() -> tuple[int, int]:
    """Read the virtual framebuffer size from sysfs."""
    try:
        text = Path(FB_VIRTUAL_SIZE_PATH).read_text(encoding="utf-8").strip()
        parts = tuple(
            int(part.strip())
            for part in text.replace("x", ",").split(",")
            if part.strip()
        )
    except (OSError, ValueError) as exc:
        raise DisplayError(
            f"cannot read framebuffer size from {FB_VIRTUAL_SIZE_PATH}: {exc}"
        ) from exc

    if not parts:
        raise DisplayError(f"invalid framebuffer size in {FB_VIRTUAL_SIZE_PATH!r}")

    width = parts[0]
    height = parts[1] if len(parts) > 1 else width
    if width <= 0 or height <= 0:
        raise DisplayError(f"invalid framebuffer size: {width}x{height}")
    return width, height


def _load_font(size: int) -> ImageFont.ImageFont:
    """Load the first font available from the working test_touch script."""
    for font_path in FONT_CANDIDATES:
        if os.path.exists(font_path):
            return ImageFont.truetype(font_path, size=size)
    return ImageFont.load_default()


def _fit_emoji(
    draw: ImageDraw.ImageDraw,
    emoji: str,
    width: int,
    height: int,
    fill_ratio: float = EXPRESSION_FILL_RATIO,
) -> tuple[ImageFont.ImageFont, tuple[int, int, int, int]]:
    """Choose the largest practical font whose glyph fits the display."""
    fill_ratio = max(0.1, min(float(fill_ratio), 1.0))
    max_width = max(1, int(width * fill_ratio))
    max_height = max(1, int(height * fill_ratio))
    start_size = max(12, int(min(width, height) * fill_ratio))

    for size in range(start_size, 11, -4):
        font = _load_font(size)
        bbox = draw.textbbox((0, 0), emoji, font=font)
        if bbox[2] - bbox[0] <= max_width and bbox[3] - bbox[1] <= max_height:
            return font, bbox

    font = _load_font(12)
    return font, draw.textbbox((0, 0), emoji, font=font)


def render_expression(
    expression: ExpressionName,
    width: int,
    height: int,
) -> Image.Image:
    """Create a dark frame containing exactly one large, centered emoji."""
    if expression not in EXPRESSION_NAMES:
        raise ValueError(f"unknown expression: {expression}")
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid image size: {width}x{height}")

    emoji = EMOJI_BY_EXPRESSION[expression]
    image = Image.new("RGB", (width, height), BACKGROUND_COLOR)
    draw = ImageDraw.Draw(image)
    font, bbox = _fit_emoji(draw, emoji, width, height)

    glyph_width = bbox[2] - bbox[0]
    glyph_height = bbox[3] - bbox[1]
    x = (width - glyph_width) // 2 - bbox[0]
    y = (height - glyph_height) // 2 - bbox[1]
    draw.text((x, y), emoji, font=font, fill=EMOJI_COLOR)
    return image


def _rgb_to_rgb565(pixel: tuple[int, int, int]) -> int:
    r, g, b = pixel
    return ((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3)


def _encode_rgb565(image: Image.Image) -> bytes:
    """Encode a Pillow image as the display's little-endian RGB565 bytes."""
    rgb_image = image.convert("RGB")
    width, height = rgb_image.size
    pixels = rgb_image.load()
    frame = bytearray(width * height * 2)

    offset = 0
    for y in range(height):
        for x in range(width):
            struct.pack_into("<H", frame, offset, _rgb_to_rgb565(pixels[x, y]))
            offset += 2
    return bytes(frame)


def _write_image_to_fb(image: Image.Image) -> None:
    """Write one complete image to the configured framebuffer device."""
    frame = _encode_rgb565(image)
    try:
        fb_size = os.path.getsize(FB_DEVICE)
    except OSError as exc:
        raise DisplayError(f"cannot stat framebuffer {FB_DEVICE}: {exc}") from exc
    if fb_size < len(frame):
        raise DisplayError(
            f"framebuffer {FB_DEVICE} too small: {fb_size} bytes, need {len(frame)}"
        )
    try:
        with open(FB_DEVICE, "r+b", buffering=0) as framebuffer:
            screen = mmap.mmap(
                framebuffer.fileno(),
                len(frame),
                access=mmap.ACCESS_WRITE,
            )
            try:
                screen[:] = frame
                screen.flush()
            finally:
                screen.close()
    except (OSError, ValueError) as exc:
        raise DisplayError(f"cannot write framebuffer {FB_DEVICE}: {exc}") from exc


def display_expression(expression: ExpressionName) -> None:
    """Render and display an expression, leaving the final frame on screen."""
    try:
        width, height = _read_width_height()
        image = render_expression(expression, width, height)
        _write_image_to_fb(image)
    except DisplayError:
        raise
    except (OSError, ValueError) as exc:
        raise DisplayError(f"cannot display expression {expression!r}: {exc}") from exc
