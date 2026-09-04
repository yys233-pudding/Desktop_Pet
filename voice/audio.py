"""Small numpy-only audio helpers for the microphone loops.

The Pi records at the microphone's native rate (48 kHz by default) but Whisper
works at 16 kHz, so ``prepare_for_upload`` resamples with an anti-alias filter
and removes low-frequency rumble before the clip is normalised and uploaded.
Everything here is plain numpy so it runs on the Pi without scipy.
"""

from __future__ import annotations

import math

import numpy as np

# Hamming-windowed sinc filters: main lobe width ≈ 3.3 / taps of the sample rate.
_HAMMING_TRANSITION = 3.3


def _odd(n: int) -> int:
    n = max(3, int(n))
    return n if n % 2 else n + 1


def _lowpass_taps(cutoff_hz: float, rate: float, taps: int) -> np.ndarray:
    """Unit-DC-gain low-pass FIR (windowed sinc) with *taps* coefficients."""
    taps = _odd(taps)
    n = np.arange(taps) - (taps - 1) / 2.0
    fc = cutoff_hz / rate                      # cycles per sample
    h = 2.0 * fc * np.sinc(2.0 * fc * n)
    h *= np.hamming(taps)
    return (h / h.sum()).astype(np.float64)


def _convolve_same(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Zero-phase 'same'-length convolution; FFT-based when direct is too slow."""
    n = x.size + h.size - 1
    if x.size * h.size < 2_000_000:
        full = np.convolve(x, h)
    else:
        nfft = 1 << (n - 1).bit_length()
        full = np.fft.irfft(np.fft.rfft(x, nfft) * np.fft.rfft(h, nfft), nfft)[:n]
    start = (h.size - 1) // 2
    return full[start:start + x.size]


def _as_mono_float(audio) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim > 1:
        arr = arr.reshape(arr.shape[0], -1)[:, 0]
    return arr.ravel()


def lowpass(audio, rate: float, cutoff_hz: float, taps: int | None = None) -> np.ndarray:
    """Attenuate everything above *cutoff_hz*."""
    x = _as_mono_float(audio)
    if x.size == 0 or cutoff_hz <= 0 or cutoff_hz >= rate / 2:
        return x.astype(np.float32)
    if taps is None:
        taps = _odd(_HAMMING_TRANSITION * rate / max(cutoff_hz * 0.2, 1.0))
    return _convolve_same(x, _lowpass_taps(cutoff_hz, rate, taps)).astype(np.float32)


def highpass(audio, rate: float, cutoff_hz: float = 80.0, taps: int | None = None) -> np.ndarray:
    """Remove DC and rumble below *cutoff_hz* (spectral inversion of the low-pass)."""
    x = _as_mono_float(audio)
    if x.size == 0 or cutoff_hz <= 0 or cutoff_hz >= rate / 2:
        return x.astype(np.float32)
    if taps is None:
        # ~60 Hz transition band: sharp enough that 1 kHz speech is untouched.
        taps = _odd(_HAMMING_TRANSITION * rate / 60.0)
    h = -_lowpass_taps(cutoff_hz, rate, taps)
    h[(h.size - 1) // 2] += 1.0
    return _convolve_same(x, h).astype(np.float32)


def resample(audio, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample mono float audio from *src_rate* to *dst_rate* (anti-aliased)."""
    x = _as_mono_float(audio)
    src_rate, dst_rate = int(src_rate), int(dst_rate)
    if x.size == 0 or src_rate <= 0 or dst_rate <= 0 or src_rate == dst_rate:
        return np.clip(x, -1.0, 1.0).astype(np.float32)

    if src_rate > dst_rate:
        # Keep 0–0.45·dst, be down by dst/2: transition band = 0.1·dst.
        taps = _odd(_HAMMING_TRANSITION * src_rate / (0.1 * dst_rate))
        x = _convolve_same(x, _lowpass_taps(0.45 * dst_rate, src_rate, taps))
        if src_rate % dst_rate == 0:
            y = x[:: src_rate // dst_rate]
            return np.clip(y, -1.0, 1.0).astype(np.float32)

    n_out = max(1, int(round(x.size * dst_rate / src_rate)))
    t_old = np.arange(x.size) / src_rate
    t_new = np.arange(n_out) / dst_rate
    y = np.interp(t_new, t_old, x)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def prepare_for_upload(
    audio,
    src_rate: int,
    upload_rate: int = 16000,
    highpass_hz: float = 80.0,
) -> tuple[np.ndarray, int]:
    """Resample to *upload_rate* (0 = keep native) and high-pass; returns (audio, rate)."""
    x = _as_mono_float(audio).astype(np.float32)
    rate = int(src_rate)
    if upload_rate and int(upload_rate) > 0 and int(upload_rate) != rate:
        x = resample(x, rate, int(upload_rate))
        rate = int(upload_rate)
    if highpass_hz and highpass_hz > 0 and x.size:
        x = highpass(x, rate, float(highpass_hz))
    return np.clip(x, -1.0, 1.0).astype(np.float32), rate


def dominant_frequency(audio, rate: float) -> float:
    """Frequency of the strongest spectral peak (used by tests and the check script)."""
    x = _as_mono_float(audio)
    if x.size < 2:
        return 0.0
    spectrum = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    return float(np.argmax(spectrum) * rate / x.size)


__all__ = [
    "dominant_frequency",
    "highpass",
    "lowpass",
    "prepare_for_upload",
    "resample",
]

_ = math  # keep the import for readers grepping expected helpers
