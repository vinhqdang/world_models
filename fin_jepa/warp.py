"""Time warp, uniform view and per-view normalisation.

Ported parts (MIT License, Copyright (c) 2026 The TFWM authors; the full licence
text is in LICENSE_TFWM.txt next to this file):
  - warped_aggregate_numpy: copied from market_jepa/augmentations.py::_warped_aggregate_numpy
    (only the docstring is shortened). It is the reference the torch code is tested against.
Everything else is new code for this experiment.

Input rows are 2-second rows (450 per 15-minute window), not the 1 Hz rows the authors
warp. Channel order: 0 bid, 1 vwap, 2 high, 3 low, 4 ask, 5 bid_size, 6 ask_size,
7 volume, 8 n. Prices are whatever the caller stores (absolute or basis points).
"""
import numpy as np
import torch


def warped_aggregate_numpy(window_feats, seq_len, rng, n_knots, strength):
    """Reference time warp for one window. Returns (seq_len, 9) or None when W < seq_len.

    The warp is a piecewise-linear monotone map through n_knots+1 knots whose interior
    positions are jittered by up to strength x knot spacing. Per-bucket semantics are
    last (bid, ask, sizes), max (high), min (low), sum (volume, n) and volume-weighted vwap.
    """
    f = window_feats
    W = len(f)
    if W < seq_len or seq_len < 2:
        return None

    knots_x = np.linspace(0.0, W, n_knots + 1)
    knots_y = knots_x.copy()
    if n_knots >= 2:
        knots_y[1:-1] += rng.uniform(-strength, strength, size=n_knots - 1) * (W / n_knots)
        np.maximum.accumulate(knots_y, out=knots_y)
    b = np.round(np.interp(np.linspace(0.0, W, seq_len + 1), knots_x, knots_y)).astype(np.int64)
    idx = np.arange(seq_len + 1)
    b = np.clip(b, idx, W - seq_len + idx)
    b = np.maximum.accumulate(b - idx) + idx

    starts = b[:-1]
    last = b[1:] - 1
    out = np.empty((seq_len, 9), dtype=np.float64)
    out[:, 0] = f[last, 0]
    out[:, 2] = np.maximum.reduceat(f[:, 2], starts)
    out[:, 3] = np.minimum.reduceat(f[:, 3], starts)
    out[:, 4] = f[last, 4]
    out[:, 5] = f[last, 5]
    out[:, 6] = f[last, 6]
    out[:, 7] = np.add.reduceat(f[:, 7], starts, dtype=np.float64)
    out[:, 8] = np.add.reduceat(f[:, 8], starts, dtype=np.float64)
    prod = np.multiply(f[:, 1], f[:, 7], dtype=np.float64)
    np.nan_to_num(prod, copy=False, nan=0.0)
    vol_sum = out[:, 7]
    with np.errstate(invalid="ignore", divide="ignore"):
        out[:, 1] = np.where(vol_sum > 0, np.add.reduceat(prod, starts, dtype=np.float64) / vol_sum, np.nan)
    return out


def uniform_boundaries(W, S):
    """Bucket boundaries of the unwarped view (same as the reference with strength 0)."""
    b = np.round(np.linspace(0.0, W, S + 1)).astype(np.int64)
    idx = np.arange(S + 1)
    b = np.clip(b, idx, W - S + idx)
    return np.maximum.accumulate(b - idx) + idx


def uniform_view_numpy(f, S):
    """Vectorised unwarped aggregation of (..., W, 9) float64 rows to (..., S, 9).

    Zero-volume buckets take the mid of the last quote instead of NaN, as on the GPU path.
    """
    W = f.shape[-2]
    b = uniform_boundaries(W, S)
    starts, last = b[:-1], b[1:] - 1
    out = np.empty(f.shape[:-2] + (S, 9), dtype=np.float64)
    out[..., 0] = f[..., last, 0]
    out[..., 4] = f[..., last, 4]
    out[..., 5] = f[..., last, 5]
    out[..., 6] = f[..., last, 6]
    out[..., 2] = np.maximum.reduceat(f[..., 2], starts, axis=-1)
    out[..., 3] = np.minimum.reduceat(f[..., 3], starts, axis=-1)
    out[..., 7] = np.add.reduceat(f[..., 7], starts, axis=-1)
    out[..., 8] = np.add.reduceat(f[..., 8], starts, axis=-1)
    prod = np.add.reduceat(f[..., 1] * f[..., 7], starts, axis=-1)
    vs = out[..., 7]
    mid = (out[..., 0] + out[..., 4]) / 2
    out[..., 1] = np.where(vs > 0, prod / np.where(vs > 0, vs, 1.0), mid)
    return out


def warp_boundaries(W, S, noise, n_knots, strength):
    """Batched bucket boundaries (B, S+1) on the tensor's device, mirroring the reference.

    noise: (B, n_knots-1) uniform draws in [-1, 1]; scaled by strength here.
    The interpolation uses numpy's formula slope*(x - xp) + fp in float64.
    """
    device = noise.device
    kx = np.linspace(0.0, W, n_knots + 1)
    p = np.linspace(0.0, W, S + 1)
    j = np.clip(np.searchsorted(kx, p, side="right") - 1, 0, n_knots - 1)
    kx_t = torch.tensor(kx, dtype=torch.float64, device=device)
    p_t = torch.tensor(p, dtype=torch.float64, device=device)
    j_t = torch.tensor(j, dtype=torch.long, device=device)
    B = noise.shape[0]
    ky = torch.zeros(B, n_knots + 1, dtype=torch.float64, device=device)
    ky[:, 0] = 0.0
    ky[:, n_knots] = float(W)
    ky[:, 1:n_knots] = kx_t[1:n_knots] + noise.to(torch.float64) * strength * (W / n_knots)
    ky = torch.cummax(ky, dim=1).values
    slope = (ky[:, j_t + 1] - ky[:, j_t]) / (kx_t[j_t + 1] - kx_t[j_t])
    yp = slope * (p_t - kx_t[j_t]) + ky[:, j_t]
    b = torch.round(yp).to(torch.long)
    idx = torch.arange(S + 1, device=device)
    b = torch.minimum(torch.maximum(b, idx), W - S + idx)
    return torch.cummax(b - idx, dim=1).values + idx


def aggregate_torch(x, b):
    """Aggregate (B, W, 9) float32 rows into (B, S, 9) buckets with boundaries b (B, S+1)."""
    B, W, _ = x.shape
    S = b.shape[1] - 1
    starts = b[:, :-1].contiguous()
    last = b[:, 1:] - 1
    rows = torch.arange(W, device=x.device).expand(B, W).contiguous()
    ids = (torch.searchsorted(starts, rows, right=True) - 1).clamp_(0, S - 1)
    lastv = x.gather(1, last.unsqueeze(-1).expand(B, S, 9))
    out = torch.empty(B, S, 9, dtype=x.dtype, device=x.device)
    out[..., 0] = lastv[..., 0]
    out[..., 4] = lastv[..., 4]
    out[..., 5] = lastv[..., 5]
    out[..., 6] = lastv[..., 6]
    out[..., 2] = torch.full((B, S), -float("inf"), device=x.device, dtype=x.dtype).scatter_reduce(
        1, ids, x[..., 2], reduce="amax", include_self=True)
    out[..., 3] = torch.full((B, S), float("inf"), device=x.device, dtype=x.dtype).scatter_reduce(
        1, ids, x[..., 3], reduce="amin", include_self=True)
    vol = torch.zeros(B, S, device=x.device, dtype=x.dtype).scatter_add(1, ids, x[..., 7])
    out[..., 7] = vol
    out[..., 8] = torch.zeros(B, S, device=x.device, dtype=x.dtype).scatter_add(1, ids, x[..., 8])
    prod = torch.zeros(B, S, device=x.device, dtype=x.dtype).scatter_add(1, ids, x[..., 1] * x[..., 7])
    mid_last = (lastv[..., 0] + lastv[..., 4]) / 2
    out[..., 1] = torch.where(vol > 0, prod / vol.clamp_min(1e-30), mid_last)
    return out


def warp_views(x, noise, S, n_knots, strength):
    """Warped (or, with strength 0, unwarped) views (B, S, 9) float32 from rows (B, W, 9)."""
    b = warp_boundaries(x.shape[1], S, noise, n_knots, strength)
    return aggregate_torch(x.to(torch.float32), b)


def normalize_views(v):
    """Per-view normalisation of (B, S, 9) views -> (B, 9, S) model input.

    Input convention: channels 5-6 (quote sizes) already hold log1p(size), as stored by
    preprocess.py; channels 7-8 (volume, count) are linear and get log1p here.
    Prices: one mean and SD over the five price channels of the view.
    Each size group: one mean and SD over its channels and buckets. Clipped to +-10.
    """
    out = torch.empty_like(v)
    P = v[..., 0:5].reshape(v.shape[0], -1)
    mu = P.mean(1)
    sd = P.std(1, unbiased=False) + 1e-6
    out[..., 0:5] = (v[..., 0:5] - mu[:, None, None]) / sd[:, None, None]
    q_groups = {(5, 6): v[..., 5:7], (7,): torch.log1p(v[..., 7:8].clamp_min(0)),
                (8,): torch.log1p(v[..., 8:9].clamp_min(0))}
    for g, q in q_groups.items():
        m = q.mean((1, 2))
        d = q.std((1, 2), unbiased=False) + 1e-3
        out[..., list(g)] = (q - m[:, None, None]) / d[:, None, None]
    return out.clamp_(-10, 10).transpose(1, 2).contiguous()


def make_model_views(x, noise, S, n_knots, strength):
    """Rows (B, W, 9) -> normalised model input (B, 9, S)."""
    return normalize_views(warp_views(x, noise, S, n_knots, strength))
