"""Renderer and pixel readout functional for E1 (frozen definitions referenced by DESIGN.md Sec. 6 and 13).

Track of length L_track metres mapped to H pixels horizontally; pucks drawn on the middle row band as anti-aliased discs
(intensity 1 on background 0), Gaussian noise sigma, uint8 quantisation.
Readout functional `blob_centroids`: pixels with value > 0.5 (after /255) form 4-connected components; each component's
centroid is the intensity-weighted mean (weights = pixel value) over the component's pixels and their 8-neighbours with
value > 0.15. Components are sorted by x. Returns x-centroids in pixel units (pixel centres at integer + 0.5).
"""
import numpy as np
from scipy import ndimage


def render(xs, H=32, L_track=2.0, R=0.1, sigma=0.02, rng=None, ss=4):
    """xs: (N, F, K) object x-positions in metres. Returns uint8 frames (N, F, H, H)."""
    N, F, K = xs.shape
    ppm = H / L_track
    Rp = R * ppm
    # supersampled pixel grid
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


def readout_B(frame_u8, R_px):
    """Frozen E1 readout functional: x-position (pixels, pixel edges at integers) of the centre of puck B.
    Profile p(x) = mean of the two rows straddling the track centre line (rows H/2-1 and H/2), clipped below at 0.15
    (values <= 0.15 set to 0). c_hi = right-most column with p > 0.5. With k = c_hi - ceil(R_px) + 1 (a column inside B,
    right of A because A cannot pass B), the chord of B to the right of k is sum_{x >= k} p(x), so
    x_B = k + sum_{x>=k} p(x) - R_c, with R_c the chord half-length of the central rows (calibrated once on isolated
    renders). Returns nan if no pixel exceeds 0.5."""
    f = frame_u8.astype(np.float32) / 255.0
    H = f.shape[0]
    p = f[H // 2 - 1:H // 2 + 1].mean(0)
    p = np.where(p > 0.15, p, 0.0)
    cols = np.nonzero(p > 0.5)[0]
    if cols.size == 0:
        return np.nan
    k = cols.max() - int(np.ceil(R_px)) + 1
    return float(k + p[k:].sum() - R_px)
