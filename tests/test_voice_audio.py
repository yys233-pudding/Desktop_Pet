"""voice/audio.py: anti-aliased resampling and rumble removal for uploads."""

import numpy as np

from voice.audio import dominant_frequency, highpass, prepare_for_upload, resample


def _tone(freq, rate, seconds=1.0, amplitude=0.5):
    t = np.arange(int(rate * seconds)) / rate
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2))) if len(x) else 0.0


def test_resample_48k_to_16k_keeps_speech_band_tone():
    x = _tone(1000, 48000)
    y = resample(x, 48000, 16000)

    assert y.dtype == np.float32
    assert len(y) == len(x) // 3
    assert abs(_rms(y) - _rms(x)) / _rms(x) < 0.05
    assert abs(dominant_frequency(y, 16000) - 1000) < 20


def test_resample_removes_content_above_the_new_nyquist():
    x = _tone(10000, 48000)             # would alias to 6 kHz without the filter
    y = resample(x, 48000, 16000)
    assert _rms(y) < 0.03 * _rms(x)


def test_resample_handles_non_integer_ratios_and_identity():
    x = _tone(1000, 44100)
    y = resample(x, 44100, 16000)
    assert abs(len(y) - round(len(x) * 16000 / 44100)) <= 1
    assert abs(dominant_frequency(y, 16000) - 1000) < 20
    assert abs(_rms(y) - _rms(x)) / _rms(x) < 0.05

    same = resample(x, 44100, 44100)
    assert np.array_equal(same, x)
    assert resample(np.zeros(0, dtype=np.float32), 48000, 16000).size == 0


def test_resample_clips_and_flattens_multichannel_input():
    stereo = np.stack([_tone(500, 48000, amplitude=1.5)] * 2, axis=1)
    y = resample(stereo, 48000, 16000)
    assert y.ndim == 1 and float(np.abs(y).max()) <= 1.0


def test_highpass_removes_dc_and_rumble_but_keeps_speech():
    rate = 16000
    speech = _tone(1000, rate)
    rumble = _tone(20, rate, amplitude=0.3)
    x = speech + rumble + 0.4                       # DC offset + 20 Hz hum + 1 kHz

    y = highpass(x, rate, 80.0)

    assert abs(float(np.mean(y[2000:-2000]))) < 0.01
    # the 1 kHz component survives within ~1 dB, the 20 Hz one is gone (>20 dB down)
    core = y[2000:-2000]
    assert abs(_rms(core) - _rms(speech)) / _rms(speech) < 0.12
    lowband = np.abs(np.fft.rfft(core * np.hanning(core.size)))
    freqs = np.fft.rfftfreq(core.size, 1 / rate)
    assert lowband[np.argmin(np.abs(freqs - 20))] < 0.1 * lowband[np.argmin(np.abs(freqs - 1000))]


def test_prepare_for_upload_resamples_then_filters_and_reports_the_rate():
    x = _tone(1000, 48000) + 0.3
    y, rate = prepare_for_upload(x, 48000, 16000, 80.0)
    assert rate == 16000 and len(y) == len(x) // 3
    assert abs(float(np.mean(y[1000:-1000]))) < 0.02
    assert abs(dominant_frequency(y, rate) - 1000) < 20

    native, rate = prepare_for_upload(x, 48000, 0, 0.0)
    assert rate == 48000 and np.allclose(native, np.clip(x, -1, 1))

    empty, rate = prepare_for_upload(np.zeros(0), 48000)
    assert rate == 16000 and empty.size == 0
