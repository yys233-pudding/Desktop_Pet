import pytest
from PIL import Image

from pi import expression_display as display


EXPECTED_EMOJI = {
    "happy": "😊",
    "sad": "😢",
    "angry": "😠",
    "neutral": "😐",
    "tired": "😴",
    "warning": "😨",
}


@pytest.fixture
def rgb_test_image():
    image = Image.new("RGB", (2, 2))
    image.putdata(
        [
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (255, 255, 255),
        ]
    )
    return image


def test_expression_mapping_matches_public_contract():
    assert display.EMOJI_BY_EXPRESSION == EXPECTED_EMOJI


def test_render_expression_draws_centered_emoji_with_metrics_fallback(monkeypatch):
    text_calls = []

    class RecordingDraw:
        def textbbox(self, _position, _text, font):
            assert font is not None
            return (5, 10, 165, 170)

        def text(self, position, text, **kwargs):
            text_calls.append((position, text, kwargs))

    monkeypatch.setattr(display.ImageDraw, "Draw", lambda _image: RecordingDraw())
    monkeypatch.setattr(display, "_load_font", lambda _size: object())

    image = display.render_expression("happy", 240, 240)

    assert image.mode == "RGB"
    assert image.size == (240, 240)
    assert image.getpixel((0, 0)) == display.BACKGROUND_COLOR
    # The ink probe rasterizes blank under the mocked draw, so the renderer
    # falls back to the metrics fitter; the last text call is the final glyph.
    assert text_calls[-1][0] == (35, 30)
    assert text_calls[-1][1] == "😊"
    assert text_calls[-1][2]["fill"] == display.EMOJI_COLOR


def test_all_expressions_cover_the_screen_with_their_ink(monkeypatch):
    requested_sizes = []

    class RecordingDraw:
        def text(self, _position, _text, **_kwargs):
            pass

    monkeypatch.setattr(display.ImageDraw, "Draw", lambda _image: RecordingDraw())
    monkeypatch.setattr(display, "_load_font", lambda size: requested_sizes.append(size) or size)
    # Pretend the emoji's ink is 100x80 probe pixels, centered on the origin.
    monkeypatch.setattr(
        display, "_measure_ink", lambda _emoji: ((100.0, 80.0), (0.0, 0.0))
    )

    for expression in EXPECTED_EMOJI:
        requested_sizes.clear()
        image = display.render_expression(expression, 240, 240)
        # cover scale = max(240/100, 240/80) = 3 → font at 3x the probe size
        assert requested_sizes == [3 * display.INK_PROBE_SIZE]
        assert image.size == (240, 240)


def test_encode_rgb565_is_row_major_little_endian(rgb_test_image):
    assert display._encode_rgb565(rgb_test_image) == bytes.fromhex(
        "00 f8 e0 07 1f 00 ff ff"
    )


def test_write_image_flushes_exact_bytes_to_framebuffer(
    tmp_path,
    monkeypatch,
    rgb_test_image,
):
    framebuffer = tmp_path / "fb0"
    framebuffer.write_bytes(b"\xcc" * 8)
    monkeypatch.setattr(display, "FB_DEVICE", str(framebuffer))

    display._write_image_to_fb(rgb_test_image)

    assert framebuffer.read_bytes() == bytes.fromhex(
        "00 f8 e0 07 1f 00 ff ff"
    )


def test_short_framebuffer_raises_display_error(tmp_path, monkeypatch, rgb_test_image):
    framebuffer = tmp_path / "fb0"
    framebuffer.write_bytes(b"\x00" * 6)
    monkeypatch.setattr(display, "FB_DEVICE", str(framebuffer))

    with pytest.raises(display.DisplayError):
        display._write_image_to_fb(rgb_test_image)


def test_device_node_reporting_zero_size_is_written_anyway(
    tmp_path, monkeypatch, rgb_test_image
):
    framebuffer = tmp_path / "fb0"
    framebuffer.write_bytes(b"\xcc" * 8)
    monkeypatch.setattr(display, "FB_DEVICE", str(framebuffer))
    # Character devices such as /dev/fb0 report st_size 0; the capacity check
    # must not reject them.
    monkeypatch.setattr(display.os.path, "getsize", lambda _path: 0)

    display._write_image_to_fb(rgb_test_image)

    assert framebuffer.read_bytes() == bytes.fromhex(
        "00 f8 e0 07 1f 00 ff ff"
    )


def test_read_width_height_accepts_framebuffer_sysfs_format(tmp_path, monkeypatch):
    virtual_size = tmp_path / "virtual_size"
    virtual_size.write_text("240,240\n", encoding="utf-8")
    monkeypatch.setattr(display, "FB_VIRTUAL_SIZE_PATH", str(virtual_size))

    assert display._read_width_height() == (240, 240)


def test_unknown_expression_is_not_silently_changed_to_neutral():
    with pytest.raises(ValueError, match="unknown expression"):
        display.render_expression("confused", 240, 240)
