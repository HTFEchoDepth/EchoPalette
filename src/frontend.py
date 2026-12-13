"""Shared early-RIR / 125-4000 Hz frontend. Pure math, CPU only.

No data loading, simulator, model, optimizer, or batch execution lives here.
The emitted FIR tail is retained; the intentional native-RIR crop is separate.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

FS = 44100
RIR_SAMPLES = 3087  # 70 ms, geometry-derived; native sample zero is preserved.
CHIRP_SAMPLES = 4410  # 100 ms before filtering.
FIR_TAPS = 883
SOURCE_SAMPLES = CHIRP_SAMPLES + FIR_TAPS - 1  # 5292 = 120 ms.
ECHO_SAMPLES = SOURCE_SAMPLES + RIR_SAMPLES - 1  # 8378, full convolution.
REFERENCE_ENERGY = 0.00034800246824634993
RECEIVE_GAIN = 0.1  # Same amplitude factor as the accepted legacy RIR / 10.
N_FFT = WIN_LENGTH = 2048
HOP_LENGTH = 128
FREQUENCIES = np.fft.rfftfreq(N_FFT, 1 / FS)
FREQUENCY_MASK = (FREQUENCIES >= 125) & (FREQUENCIES <= 4000)
STFT_SHAPE = (2, int(FREQUENCY_MASK.sum()), 1 + ECHO_SAMPLES // HOP_LENGTH)
INPUT_SHAPE = (2, 256, 256)

def make_source():
    """Return full-scale float waveform, FIR coefficients and auditable stages."""
    t = np.arange(CHIRP_SAMPLES, dtype=np.float64) / FS
    phase = 2 * np.pi * (125 * t + (4000 - 125) * t * t / (2 * 0.1))
    raw = np.sin(phase) * signal.windows.tukey(CHIRP_SAMPLES, 0.1, sym=True)
    b = signal.firwin(FIR_TAPS, 3800, window=("kaiser", 8.6), fs=FS, scale=True)
    full = signal.convolve(raw, b, mode="full", method="direct")
    if full.shape != (SOURCE_SAMPLES,):
        raise AssertionError("FIR tail was truncated")
    scale = float(np.sqrt(REFERENCE_ENERGY * FS / np.dot(full, full)))
    return full * scale, b, {"raw_chirp": raw, "fir_full_unscaled": full, "energy_scale": scale}


def emitted_metrics(source):
    """Actual emitted array FFT, no added Hann; one-sided Parseval energy."""
    source = np.asarray(source)
    if source.dtype != np.float64 or source.shape != (SOURCE_SAMPLES,):
        raise ValueError("Expected the frozen float64 emitted array")
    if not np.isfinite(source).all() or not np.any(source):
        raise ValueError("Nonfinite or zero source")
    nfft = 262144
    power = abs(np.fft.rfft(source, n=nfft)) ** 2
    power[1:-1] *= 2
    power /= nfft
    frequencies = np.fft.rfftfreq(nfft, 1 / FS)
    total = float(power.sum())
    if not np.isclose(total, np.dot(source, source), rtol=1e-12, atol=1e-14):
        raise AssertionError("Parseval mismatch")
    return {
        "samples": len(source),
        "duration_s": len(source) / FS,
        "energy_time_integral": total / FS,
        "peak_abs": float(abs(source).max()),
        "fraction_below125": float(power[frequencies < 125].sum() / total),
        "fraction_125_4000": float(
            power[(frequencies >= 125) & (frequencies <= 4000)].sum() / total
        ),
        "fraction_above4000": float(power[frequencies > 4000].sum() / total),
        "spectral_window_added": False,
    }


def echo_from_rir(rir, source):
    h = np.asarray(rir)
    u = np.asarray(source)
    if h.dtype != np.float64 or h.ndim != 2 or h.shape[0] != 2 or h.shape[1] < RIR_SAMPLES:
        raise ValueError("Expected native float64 RIR [2,N>=3087]")
    if u.dtype != np.float64 or u.shape != (SOURCE_SAMPLES,):
        raise ValueError("Expected pinned emitted float64 source [5292]")
    if not np.isfinite(h).all() or not np.isfinite(u).all():
        raise ValueError("Nonfinite RIR/source")
    if not np.all(np.any(h[:, :RIR_SAMPLES] != 0, axis=1)):
        raise ValueError("Zero early RIR in at least one ear; preserve and return to Codex")
    if not np.isclose(np.dot(u, u) / FS, REFERENCE_ENERGY, rtol=1e-12, atol=1e-14):
        raise ValueError("Source energy differs from frozen protocol")
    early = h[:, :RIR_SAMPLES]
    echo = np.stack(
        [signal.fftconvolve(u, channel * RECEIVE_GAIN, mode="full") for channel in early]
    )
    if echo.shape != (2, ECHO_SAMPLES) or not np.isfinite(echo).all():
        raise ValueError("Invalid full echo")
    return echo


def spectrogram(echo):
    import librosa

    y = np.asarray(echo)
    if y.shape != (2, ECHO_SAMPLES) or not np.isfinite(y).all():
        raise ValueError("Expected finite full echo [2,8378]")
    full = np.stack(
        [
            abs(
                librosa.stft(
                    channel,
                    n_fft=N_FFT,
                    win_length=WIN_LENGTH,
                    hop_length=HOP_LENGTH,
                    window="hann",
                    center=True,
                    pad_mode="constant",
                )
            )
            for channel in y
        ]
    )
    cropped = full[:, FREQUENCY_MASK, :]
    if cropped.shape != STFT_SHAPE or not np.isfinite(cropped).all() or not np.any(cropped):
        raise ValueError("Invalid magnitude spectrogram")
    return cropped.astype(np.float32)


def resize_input(spec):
    import torch
    import torch.nn.functional as F

    s = np.asarray(spec)
    if s.shape != STFT_SHAPE or s.dtype != np.float32 or not np.isfinite(s).all():
        raise ValueError("Expected finite float32 STFT [2,180,66]")
    # Pure CPU interpolation; no network or CUDA is initialized.
    x = torch.from_numpy(np.ascontiguousarray(s))
    result = (
        F.interpolate(
            x[None], size=(256, 256), mode="bilinear", align_corners=False, antialias=True
        )[0]
        .numpy()
        .copy()
    )
    if result.shape != INPUT_SHAPE or not np.isfinite(result).all() or not np.any(result):
        raise ValueError("Invalid model input")
    return result


def rir_to_input(rir, source, *, intermediates=False):
    y = echo_from_rir(rir, source)
    s = spectrogram(y)
    x = resize_input(s)
    h = np.asarray(rir)
    total = float(np.sum(h * h))
    early = float(np.sum(h[:, :RIR_SAMPLES] ** 2))
    metrics = {
        "native_rir_samples": h.shape[1],
        "selected_rir_samples": RIR_SAMPLES,
        "early_rir_energy_fraction": early / total,
        "excluded_late_rir_energy_fraction": float(np.sum(h[:, RIR_SAMPLES:] ** 2)) / total,
        "echo_samples": ECHO_SAMPLES,
        "echo_peak_abs": float(abs(y).max()),
        "echo_energy_time_integral": float(np.sum(y * y)) / FS,
        "stft_shape": list(s.shape),
        "input_shape": list(x.shape),
        "input_max": float(x.max()),
        "input_rms": float(np.sqrt(np.mean(x.astype(np.float64) ** 2))),
        "receive_gain": RECEIVE_GAIN,
        "samplewise_normalization": False,
    }
    result = {"model_input": x, "metrics": metrics}
    if intermediates:
        result.update(echo=y, stft=s)
    return result
