"""Track-level models for the G2 benchmark (DESIGN_G2.md 3, 5): pi-WM (estimated or oracle gauge), the metric-calibrated
substep model B4 (same architecture, fixed metric units), and the pixel-space autoregressive baseline B1/B2.

All models receive the same observation: tracked centroids of the K context frames (px, image y down), tracked radius,
box extents (px), and the known action impulses (px/frame) for every frame. They predict the centroid at future
frames. Torch, CPU.
"""
import math
import numpy as np
import torch
import torch.nn as nn

H0 = 0.1   # target dimensionless substep


def mlp(i, o, h=128, depth=3):
    layers, d = [], i
    for _ in range(depth - 1):
        layers += [nn.Linear(d, h), nn.SiLU()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class SubstepWM(nn.Module):
    """Continuous-time substep model in a gauge (length unit L px, time unit T frames). Gravity is -1 in gauge units
    (hard-coded when known_g). Used for pi-WM (L = r_hat, T = sqrt(r_hat / g_hat)), its oracle, and B4 (L, T fixed
    by the camera calibration)."""

    def __init__(s, hidden=128, known_g=True, ctx=0, cond=0, gate=False):
        super().__init__()
        s.f = mlp(12 + ctx + cond, 2, hidden)
        s.known_g = known_g
        s.ctx = ctx
        s.gate = gate
        if gate and not known_g:   # v2 'gated' variant: ungated free-flight acceleration head (gravity in model units)
            s.g_head = nn.Linear(ctx + cond, 2) if ctx + cond else None
            s.g_const = nn.Parameter(torch.zeros(2))
        if ctx:   # context encoder for gauges in which gravity is not fixed (baselines A0 raw, A1 length-only)
            s.gru = nn.GRU(6, ctx, batch_first=True)
        nn.init.zeros_(s.f[-1].weight); nn.init.zeros_(s.f[-1].bias)

    def encode(s, P, a, hf):
        """P (B,K,2) context positions in gauge units, a (B,K,2) impulses, hf (B,)."""
        d1 = torch.diff(P, dim=1, prepend=P[:, :1]) / hf[:, None, None]
        d2 = torch.diff(d1, dim=1, prepend=d1[:, :1]) - a / hf[:, None, None]
        _, h = s.gru(torch.cat([P / 10, d1 / 3, d2 / 10], -1))
        return h[0]

    def rollout(s, p, v, W, Hb, rad, hf, act, n_fut, e=None):
        """p, v: (B,2) gauge units at the last context frame (impulse of that frame not yet applied); W, Hb, rad, hf: (B,);
        act: (B, n_fut_max, 2) impulses after frames K-1 .. K-2+n_fut; returns (B, n_fut_max, 2) positions."""
        B = p.shape[0]
        nmax = int(n_fut.max())
        nsub = torch.ceil(hf / H0 - 1e-6).clamp(min=1)
        h = hf / nsub
        Smax = int(nsub.max())
        out = []
        for k in range(nmax):
            v = v + act[:, k]
            for j in range(Smax):
                m = (j < nsub).float().unsqueeze(-1)
                dist = torch.stack([p[:, 0] - rad, W - rad - p[:, 0], p[:, 1] - rad, Hb - rad - p[:, 1]], -1)
                x = torch.cat([p / 10, v / 3, (W / 10).unsqueeze(-1), (Hb / 10).unsqueeze(-1), rad.unsqueeze(-1),
                               (h * 10).unsqueeze(-1), dist] + ([e] if e is not None else []), -1)
                dv = s.f(x)
                if s.gate:   # contact residual only near a wall (distance of the ball surface < ~1.5 units, smooth)
                    w = torch.sigmoid((1.5 - dist.min(-1).values / rad) / 0.25).unsqueeze(-1)   # in ball radii
                    dv = w * dv
                    if not s.known_g:
                        acc = s.g_const + (s.g_head(e) if s.g_head is not None else 0.0)
                        dv = dv + h.unsqueeze(-1) * acc
                if s.known_g:
                    dv = dv + torch.stack([torch.zeros_like(h), -h], -1)
                v = v + m * dv
                p = p + m * h.unsqueeze(-1) * v
            out.append(p)
        return torch.stack(out, 1)


def gauge_frame(cen, box, act_px, L, T):
    """Map pixel observations to a gauge with length unit L (px) and time unit T (frames).
    cen (B,F,2) px, box (B,4) [left, top, right, bottom], act_px (B,F,2) px/frame. Returns positions (B,F,2) with origin at
    the bottom-left box corner and y up, box size W, Hb, frame step hf = 1/T, impulses in gauge velocity units."""
    x = (cen[..., 0] - box[:, None, 0]) / L[:, None]
    y = (box[:, None, 3] - cen[..., 1]) / L[:, None]
    W = (box[:, 2] - box[:, 0]) / L
    Hb = (box[:, 3] - box[:, 1]) / L
    hf = 1.0 / T
    a = torch.stack([act_px[..., 0], -act_px[..., 1]], -1) * (T / L)[:, None, None]
    return torch.stack([x, y], -1), W, Hb, hf, a


def init_state(P, hf, K):
    """Position at frame K-1, velocity from the last two frames, exact for free flight under unit gravity."""
    p = P[:, K - 1]
    v = (P[:, K - 1] - P[:, K - 2]) / hf.unsqueeze(-1)
    v = v - 0.5 * torch.stack([torch.zeros_like(hf), hf], -1)
    return p, v


class PixelAR(nn.Module):
    """B1/B2: pixel-space autoregressive model with a GRU context encoder. Inputs standardised by fixed constants
    (S = 40 px, V = 3 px/frame, A = 1 px/frame^2); predicts the per-frame velocity increment."""
    S, V, A = 40.0, 3.0, 1.0

    def __init__(s, hidden=128, ctx=64):
        super().__init__()
        s.gru = nn.GRU(7, ctx, batch_first=True)
        s.f = mlp(11 + ctx, 2, hidden)
        nn.init.zeros_(s.f[-1].weight); nn.init.zeros_(s.f[-1].bias)

    def forward(s, cen, box, rad, act_px, K, n_fut):
        c = torch.stack([(box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2], -1)
        half = torch.stack([(box[:, 2] - box[:, 0]) / 2, (box[:, 3] - box[:, 1]) / 2], -1)
        q = cen[:, :K] - c[:, None]
        d1 = torch.diff(cen[:, :K], dim=1, prepend=cen[:, :1])
        d2 = torch.diff(d1, dim=1, prepend=d1[:, :1]) - act_px[:, :K]
        feat = torch.cat([q / s.S, d1 / s.V, d2 / s.A, rad[:, None, None].expand(-1, K, 1) / s.S], -1)
        _, hN = s.gru(feat)
        e = hN[0]
        p = cen[:, K - 1]
        v = cen[:, K - 1] - cen[:, K - 2]
        out = []
        for k in range(int(n_fut.max())):
            v = v + act_px[:, K - 1 + k]
            r_ = rad.unsqueeze(-1)
            dist = torch.cat([p - box[:, :2] - r_, box[:, 2:] - p - r_], -1)
            x = torch.cat([(p - c) / s.S, half / s.S, v / s.V, r_ / s.S, dist / s.S, e], -1)
            a = s.f(x) * s.A
            v = v + a
            p = p + v
            out.append(p)
        return torch.stack(out, 1)
