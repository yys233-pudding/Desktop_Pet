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

# Let every expression use the entire panel: the fitter measures the glyph's
# actual ink box, so 1.00 means ink touches the bezel, not the font's em box.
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
    # Emoji ink occupies only ~70-85% of the font's em box, so a starting
    # guess of min(w,h) would "fit" immediately and leave a big empty frame.
    # Start well above the panel and let the loop walk down to the largest
    # font whose actual glyph ink still fits.
    start_size = max(12, int(min(width, height) * fill_ratio * 1.4))

    for size in range(start_size, 11, -4):
        font = _load_font(size)
        bbox = draw.textbbox((0, 0), emoji, font=font)
        if bbox[2] - bbox[0] <= max_width and bbox[3] - bbox[1] <= max_height:
            return font, bbox

    font = _load_font(12)
    return font, draw.textbbox((0, 0), emoji, font=font)


# Reference font size for the rasterized-ink probe.  Font metrics (textbbox)
# report the glyph's em box, which for the fonts on the panel is much larger
# than the visible emoji ink — that gap was the 2cm bezel margin.  Rendering
# the glyph once and measuring the lit pixels gives the true ink box.
INK_PROBE_SIZE = 128


def _measure_ink(emoji: str) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Rasterize ``emoji`` once at INK_PROBE_SIZE and measure the true ink.

    Returns ``((ink_w, ink_h), (dx, dy))``: the ink's pixel size and the offset
    from the text origin to the ink's center (both in probe pixels, scaling
    linearly with font size).  ``None`` when the glyph rasterizes blank
    (missing glyph or a mocked renderer); the caller then falls back to the
    metrics-based fitter.
    """
    font = _load_font(INK_PROBE_SIZE)
    probe = Image.new("L", (INK_PROBE_SIZE * 2, INK_PROBE_SIZE * 2), 0)
    origin = (INK_PROBE_SIZE // 2, INK_PROBE_SIZE // 2)
    ImageDraw.Draw(probe).text(origin, emoji, font=font, fill=255)
    bbox = probe.getbbox()
    if bbox is None:
        return None
    ink_w = bbox[2] - bbox[0]
    ink_h = bbox[3] - bbox[1]
    if ink_w <= 0 or ink_h <= 0:
        return None
    offset = (
        (bbox[0] + bbox[2]) / 2 - origin[0],
        (bbox[1] + bbox[3]) / 2 - origin[1],
    )
    return (ink_w, ink_h), offset


def render_expression(
    expression: ExpressionName,
    width: int,
    height: int,
) -> Image.Image:
    """Create a dark frame with one emoji blown up until its ink covers it.

    Like CSS ``background-size: cover``: the emoji's *ink* (not the font's em
    box) is scaled so it touches the bezel on the short axis, and any overflow
    on the long axis is center-cropped.  When the glyph cannot be rasterized
    for measurement, falls back to fitting the font's reported bounding box
    inside the panel (no cropping).
    """
    if expression not in EXPRESSION_NAMES:
        raise ValueError(f"unknown expression: {expression}")
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid image size: {width}x{height}")

    emoji = EMOJI_BY_EXPRESSION[expression]
    image = Image.new("RGB", (width, height), BACKGROUND_COLOR)
    draw = ImageDraw.Draw(image)

    measured = _measure_ink(emoji)
    if measured is not None:
        (ink_w, ink_h), (dx, dy) = measured
        fill = max(0.1, min(float(EXPRESSION_FILL_RATIO), 1.0))
        scale = max(width / ink_w, height / ink_h) * fill
        size = max(12, round(INK_PROBE_SIZE * scale))
        font = _load_font(size)
        factor = size / INK_PROBE_SIZE
        # Place the text origin so the *ink* center lands on the panel center.
        x = round(width / 2 - dx * factor)
        y = round(height / 2 - dy * factor)
        draw.text((x, y), emoji, font=font, fill=EMOJI_COLOR)
        return image

    # Fallback: metrics-based fit, no cropping.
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
    # Device nodes like /dev/fb0 report st_size 0 — they have no meaningful
    # "file length", so only enforce the capacity check on real files (tests
    # and image dumps).  For a device, a genuine size problem still surfaces
    # from mmap/write below.
    if 0 < fb_size < len(frame):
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
