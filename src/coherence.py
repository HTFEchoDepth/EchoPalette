"""Project adaptation of Prawda (2025), equations 2 and 5.

The estimator averages complex cross products and powers over TIME before
division. Numerical masks are NOT a measurement-noise/SNR model. No padding,
alignment, or filtering outside the 3087-sample prefix is performed.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def temporal(h, spec):
    h = np.asarray(h, dtype=np.float64)
    n, fs = spec["prefix_samples"], spec["fs_hz"]
    if h.shape != (n,) or not np.isfinite(h).all():
        raise ValueError("expected one finite native-prefix channel")
    q = h * h
    total = float(q.sum())
    if not np.isfinite(total):
        raise ValueError("nonfinite energy")
    if total <= 0:
        return dict(energy=0.0, centroid_ms=None, p50_70=None, cdf=None, reason="zero_energy")
    cdf = np.r_[0.0, np.cumsum(q)] / total
    return dict(
        energy=total / fs,
        centroid_ms=float(np.dot(np.arange(n) * 1000 / fs, q) / total),
        p50_70=float(cdf[spec["early_boundary_samples"]]),
        cdf=cdf,
        reason=None,
    )


def transform(h, spec):
    # Independent complex STFT is necessary: old energy/mass arrays lost phase.
    h = np.asarray(h, dtype=np.float64)
    if h.shape != (spec["prefix_samples"],) or not np.isfinite(h).all():
        raise ValueError("expected finite prefix of exactly 3087 samples")
    length, hop = spec["window_length"], spec["hop"]
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(length) / length)
    frames = sliding_window_view(h, length)[::hop]
    z = np.fft.rfft(frames * window, axis=-1) / np.sqrt(np.dot(window, window))
    frequencies = np.fft.rfftfreq(length, 1 / spec["fs_hz"])
    keep = (frequencies >= spec["band_edges_hz"][0]) & (frequencies < spec["band_edges_hz"][-1])
    return z[:, keep], frequencies[keep]


def _time_mean(a, count):
    return sliding_window_view(a, count, axis=0).mean(axis=-1)


def compare_transforms(x, y, frequencies, spec):
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != len(frequencies):
        raise ValueError("incompatible STFT identities or grid")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite STFT")
    k = spec["time_average_frames"]
    if k < 2 or k % 2 != 1 or x.shape[0] < k:
        raise ValueError("local average requires an odd number >=3 of full frames")
    px = _time_mean(abs(x) ** 2, k)
    py = _time_mean(abs(y) ** 2, k)
    cross = _time_mean(x * np.conj(y), k)
    weight = np.sqrt(px) * np.sqrt(py)
    floor = spec["relative_power_floor"]
    valid = (px > floor * px.max()) & (py > floor * py.max()) & (weight > 0)
    rho2 = np.full(px.shape, np.nan)
    # Divide by sqrt powers first to reduce product under/overflow.
    rho2[valid] = abs(cross[valid] / weight[valid]) ** 2
    if np.any(rho2[valid] > 1 + 1e-10) or np.any(rho2[valid] < 0):
        raise ValueError("coherence violates Cauchy-Schwarz")
    rho2[valid] = np.clip(rho2[valid], 0.0, 1.0)
    numerator = np.where(valid, (1 - np.nan_to_num(rho2)) * weight, 0.0)
    retained = np.where(valid, weight, 0.0)
    gamma_f = np.full(len(frequencies), np.nan)
    eligible_f = (valid.sum(axis=0) >= spec["min_valid_frames_per_frequency"]) & (
        retained.sum(axis=0) > 0
    )
    gamma_f[eligible_f] = numerator.sum(axis=0)[eligible_f] / retained.sum(axis=0)[eligible_f]
    bands = []
    edges = spec["band_edges_hz"]
    intervals = list(zip(edges[:-1], edges[1:])) + [(edges[0], edges[-1])]
    for lo, hi in intervals:
        bins = (frequencies >= lo) & (frequencies < hi)
        cells = valid[:, bins]
        raw_w, w = float(weight[:, bins].sum()), float(retained[:, bins].sum())
        fraction = float(cells.mean()) if cells.size else 0.0
        retention = w / raw_w if raw_w > 0 else None
        reasons = []
        if raw_w <= 0:
            reasons.append("zero_product_weight")
        if fraction < spec["min_band_valid_cell_fraction"]:
            reasons.append("low_cell_coverage")
        if retention is None or retention < spec["min_retained_product_weight"]:
            reasons.append("low_weight_coverage")
        if not np.any(cells.sum(axis=0) >= spec["min_valid_frames_per_frequency"]):
            reasons.append("too_few_time_frames")
        bands.append(
            dict(
                low_hz=lo,
                high_hz=hi,
                n_bins=int(bins.sum()),
                valid_cells=int(cells.sum()),
                total_cells=int(cells.size),
                valid_cell_fraction=fraction,
                retained_weight_fraction=retention,
                weight_valid=w,
                weight_all=raw_w,
                gamma=None if reasons else float(numerator[:, bins].sum() / w),
                status="NA" if reasons else "OK",
                reason=";".join(reasons) or None,
            )
        )
    length, hop, fs = spec["window_length"], spec["hop"], spec["fs_hz"]
    starts = np.arange(px.shape[0]) * hop
    support = length + (k - 1) * hop
    return dict(
        rho2=rho2,
        valid=valid,
        px=px,
        py=py,
        weight=weight,
        frequencies_hz=frequencies,
        gamma_frequency=gamma_f,
        bands=bands,
        center_ms=(starts + support / 2) * 1000 / fs,
        support_start_samples=starts,
        support_end_samples=starts + support,
        effective_support_ms=support * 1000 / fs,
        frequency_spacing_hz=fs / length,
    )


def compare(h, reference, spec):
    x, frequencies = transform(h, spec)
    y, other = transform(reference, spec)
    if not np.array_equal(frequencies, other):
        raise ValueError("frequency grid mismatch")
    return compare_transforms(x, y, frequencies, spec)
