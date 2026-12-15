"""Renderer and pixel functionals for E1 (identical to research/bench/e1_render.py; bias correction of DESIGN.md 13.9)."""
import numpy as np
from scipy import ndimage
from . import config as C


def render(xs, H=C.H, L_track=C.L_TRACK, R=C.R_PUCK, sigma=0.02, rng=None, ss=4):
    """xs: (N, F, K) object x-positions in metres -> uint8 frames (N, F, H, H)."""
    N, F, K = xs.shape
    ppm = H / L_track
    Rp = R * ppm
    g = (np.arange(H * ss) + 0.5) / ss
    gx, gy = np.meshgrid(g, g)
    cy = H / 2.0
    img = np.zeros((N, F, H * ss, H * ss), dtype=np.float32)
    for k in range(K):
        cx = xs[..., k] * ppm
        d2 = (gx[None, None] - cx[..., None, None]) ** 2 + (gy[None, None] - cy) ** 2
        img = np.maximum(img, (d2 <= Rp ** 2).astype(np.float32))
    img = img.reshape(N, F, H, ss, H, ss).mean(axis=(3, 5))
    if rng is not None and sigma > 0:
        img = img + rng.normal(0, sigma, img.shape).astype(np.float32)
    return np.clip(np.round(img * 255), 0, 255).astype(np.uint8)


def blob_centroids(frame_u8):
    f = frame_u8.astype(np.float32) / 255.0
    lab, n = ndimage.label(f > 0.5)
    out = []
    for c in range(1, n + 1):
        m = ndimage.binary_dilation(lab == c, structure=np.ones((3, 3))) & (f > 0.15)
        w = f * m
        ys, xs = np.nonzero(m)
        out.append(float((w[ys, xs] * (xs + 0.5)).sum() / w[ys, xs].sum()))
    return sorted(out)


def readout_B_raw(frame_u8, R_px=C.R_PX):
    f = frame_u8.astype(np.float32) / 255.0
    H = f.shape[0]
    p = f[H // 2 - 1:H // 2 + 1].mean(0)
    p = np.where(p > 0.15, p, 0.0)
    cols = np.nonzero(p > 0.5)[0]
    if cols.size == 0:
        return np.nan
    k = cols.max() - int(np.ceil(R_px)) + 1
    return float(k + p[k:].sum() - R_px)


def readout_B(frame_u8, R_px=C.R_PX):
    """Frozen E1 readout functional with the bias correction of 13.9 (+0.13 px at 32 px)."""
    return readout_B_raw(frame_u8, R_px) + C.READOUT_BIAS


def readout_B_batch(frames_u8, R_px=C.R_PX):
    """Vectorised readout over frames (..., H, H) -> (...,)."""
    f = frames_u8.astype(np.float32) / 255.0
    H = f.shape[-1]
    p = f[..., H // 2 - 1:H // 2 + 1, :].mean(-2)
    p = np.where(p > 0.15, p, 0.0)
    big = p > 0.5
    anyb = big.any(-1)
    chi = H - 1 - np.argmax(big[..., ::-1], axis=-1)
    k = chi - int(np.ceil(R_px)) + 1
    cols = np.arange(H)
    mask = cols >= k[..., None]
    out = k + (p * mask).sum(-1) - R_px + C.READOUT_BIAS
    return np.where(anyb, out, np.nan)
