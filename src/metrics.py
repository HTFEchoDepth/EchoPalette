"""Pixel metrics, image and room means, and native depth conversion."""
import numpy as np

DEPTH_SCALE = 30.0
METRICS = ("rmse", "mae", "abs_rel", "log10", "delta1", "delta2", "delta3")


def depth_mask(gt):
    g = np.asarray(gt)
    return np.isfinite(g) & (g >= 0.05) & (g <= 30.0)


def sample_metrics(gt, prediction, min_depth=0.05):
    g, p = np.asarray(gt, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    if g.shape != p.shape:
        raise ValueError(f"Depth shapes differ: {g.shape}, {p.shape}")
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite prediction: do not shrink ground-truth mask")
    mask = depth_mask(g) & (g >= min_depth)
    g, p = g[mask], p[mask]
    n = int(g.size)
    if not n:
        return dict.fromkeys(METRICS, None) | {
            "valid_pixels": 0,
            "nonpositive_pixels": 0,
            "sum_squared_error": 0.0,
            "sum_absolute_error": 0.0,
            "sum_abs_rel": 0.0,
            "sum_log10": 0.0,
            "delta1_hits": 0,
            "delta2_hits": 0,
            "delta3_hits": 0,
        }
    err = p - g
    positive = np.maximum(p, 1e-6)
    ratio = np.maximum(positive / g, g / positive)
    sums = {
        "sum_squared_error": float(np.sum(err**2)),
        "sum_absolute_error": float(np.abs(err).sum()),
        "sum_abs_rel": float(np.sum(np.abs(err) / g)),
        "sum_log10": float(np.abs(np.log10(positive) - np.log10(g)).sum()),
    }
    hits = {f"delta{k}_hits": int(np.sum(ratio < 1.25**k)) for k in (1, 2, 3)}
    return {
        "rmse": (sums["sum_squared_error"] / n) ** 0.5,
        "mae": sums["sum_absolute_error"] / n,
        "abs_rel": sums["sum_abs_rel"] / n,
        "log10": sums["sum_log10"] / n,
        **{f"delta{k}": hits[f"delta{k}_hits"] / n for k in (1, 2, 3)},
        "valid_pixels": n,
        "nonpositive_pixels": int((p <= 0).sum()),
        **sums,
        **hits,
    }


def aggregate_metrics(rows):
    """Rows must contain room_id and per-image sufficient statistics."""
    if not rows:
        raise ValueError("No evaluation rows")
    valid = [r for r in rows if r["valid_pixels"] > 0]
    rooms = sorted({r["room_id"] for r in rows})
    by_room = {room: [r for r in valid if r["room_id"] == room] for room in rooms}
    room_means = {
        room: {m: float(np.mean([r[m] for r in rr])) for m in METRICS}
        for room, rr in by_room.items()
        if rr
    }
    n = sum(r["valid_pixels"] for r in valid)
    pooled = dict.fromkeys(METRICS, None)
    if n:
        pooled = {
            "rmse": (sum(r["sum_squared_error"] for r in valid) / n) ** 0.5,
            "mae": sum(r["sum_absolute_error"] for r in valid) / n,
            "abs_rel": sum(r["sum_abs_rel"] for r in valid) / n,
            "log10": sum(r["sum_log10"] for r in valid) / n,
            **{f"delta{k}": sum(r[f"delta{k}_hits"] for r in valid) / n for k in (1, 2, 3)},
        }
    return {
        "room_macro": {
            m: float(np.mean([r[m] for r in room_means.values()])) if room_means else None
            for m in METRICS
        },
        "sample_mean": {
            m: float(np.mean([r[m] for r in valid])) if valid else None for m in METRICS
        },
        "pooled_pixel": pooled,
        "rooms": len(rooms),
        "valid_rooms": len(room_means),
        "samples": len(rows),
        "empty_mask_samples": len(rows) - len(valid),
        "valid_pixels": n,
        "nonpositive_pixels": sum(r["nonpositive_pixels"] for r in valid),
    }


def prediction_native_meters(output, normalized):
    import torch
    import torch.nn.functional as F

    if output.ndim != 4 or output.shape[1] != 1:
        raise ValueError("Model output must be [B,1,H,W]")
    if not torch.isfinite(output).all():
        raise ValueError("Nonfinite network output")
    out = output * DEPTH_SCALE if normalized else output
    return F.interpolate(out, size=(128, 128), mode="bilinear", align_corners=False)


def masked_l1(prediction_m, gt_m, normalized):
    import torch

    if prediction_m.shape != gt_m.shape or not torch.isfinite(prediction_m).all():
        raise ValueError("Invalid prediction shape or value")
    mask = torch.isfinite(gt_m) & (gt_m >= 0.05) & (gt_m <= 30.0)
    if not mask.flatten(1).any(1).all():
        raise ValueError("An image has no valid GT")
    # Index BEFORE subtraction. Multiplying NaN by a zero mask is unsafe.
    loss = torch.abs(prediction_m[mask] - gt_m[mask]).mean()
    return loss / DEPTH_SCALE if normalized else loss
