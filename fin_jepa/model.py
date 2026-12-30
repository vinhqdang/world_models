"""Encoder, projector, next-window predictor, SIGReg and the arm losses.

SIGReg class and the LeJEPA loss form are ported from market_jepa/modeling/modes/lejepa.py
(MIT License, Copyright (c) 2026 The TFWM authors; see LICENSE_TFWM.txt). Changes:
  - the batch factor is a constructor argument, fixed at 256 (PLAN.md section 3),
    instead of the number of samples in the batch;
  - the random projections take an optional torch.Generator so that every arm
    draws the same projections at the same step.
The transformer encoder is a reduced re-implementation (6 layers, width 192, 3 heads,
pre-norm, GELU) following the headroom check; it is not a port of TransformerBackbone.
"""
import math

import torch
import torch.nn as nn

from config import PATCH, N_INFO, N_CHANNELS, VIEW_LEN, SEQ_LEN


class SIGReg(nn.Module):
    """Characteristic-function regulariser. forward takes (V, N, D) projections."""

    def __init__(self, knots=17, t_max=3.0, n_projections=256, batch_factor=256):
        super().__init__()
        self._n_projections = n_projections
        self.batch_factor = batch_factor
        t = torch.linspace(0, t_max, knots, dtype=torch.float32)
        dt = t_max / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj, generator=None):
        D = proj.size(-1)
        A = torch.randn(D, self._n_projections, generator=generator, dtype=torch.float32)
        A = (A / A.norm(p=2, dim=0)).to(proj.device, proj.dtype)
        x_t = (proj @ A).unsqueeze(-1) * self.t.to(proj.dtype)
        err = (x_t.cos().mean(-3) - self.phi.to(proj.dtype)).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights.to(proj.dtype)) * self.batch_factor
        return statistic.mean()


class RMSNormMLP(nn.Module):
    """Projection head: Linear-RMSNorm-ReLU twice, then a linear output (as torchvision MLP)."""

    def __init__(self, d_in, d_hidden, d_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden), nn.RMSNorm(d_hidden), nn.ReLU(),
            nn.Linear(d_hidden, d_hidden), nn.RMSNorm(d_hidden), nn.ReLU(),
            nn.Linear(d_hidden, d_out),
        )

    def forward(self, x):
        return self.net(x)


class Encoder(nn.Module):
    """(B, 9, 128) view + (B, 8) info token -> (B, width) mean-pooled embedding."""

    def __init__(self, width=192, layers=6, heads=3):
        super().__init__()
        self.width = width
        self.n_patch = VIEW_LEN // PATCH
        self.patch = nn.Conv1d(N_CHANNELS, width, PATCH, PATCH)
        self.info = nn.Linear(N_INFO, width)
        T = self.n_patch + 1
        pos = torch.arange(T)[:, None]
        div = torch.exp(torch.arange(0, width, 2) * (-math.log(1e4) / width))
        pe = torch.zeros(T, width)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, 0.0, "gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, view, info):
        t = torch.cat([self.patch(view).transpose(1, 2), self.info(info)[:, None]], 1) + self.pe
        h = self.norm(self.blocks(t))
        return h[:, : self.n_patch].mean(1)


class Predictor(nn.Module):
    """Causal transformer over a half-day of projections: z[0..T-2] -> z[1..T-1]."""

    def __init__(self, d_z=64, width=192, layers=2, heads=3, T=SEQ_LEN):
        super().__init__()
        self.inp = nn.Linear(d_z, width)
        self.pos = nn.Parameter(torch.zeros(1, T, width))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, 0.0, "gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(width, d_z)
        self.T = T

    def forward(self, z):
        T = z.shape[1]
        mask = torch.triu(torch.full((T, T), float("-inf"), device=z.device), diagonal=1)
        h = self.blocks(self.inp(z) + self.pos[:, :T], mask=mask, is_causal=True)
        return self.out(h)


class Model(nn.Module):
    """Encoder, projector and (joint arms only) predictor. Build order fixes the init."""

    def __init__(self, arm, width=192, layers=6, d_proj=64):
        super().__init__()
        assert arm in ("A", "B", "C")
        self.arm = arm
        self.enc = Encoder(width, layers)
        self.proj = RMSNormMLP(width, 4 * width, d_proj)
        self.pred = Predictor(d_proj, width) if arm in ("B", "C") else None

    def embed(self, view, info):
        h = self.enc(view, info)
        return h, self.proj(h)


def invariance_loss(z):
    """Mean squared deviation from the view mean; z is (N, V, D)."""
    mu = z.mean(1, keepdim=True)
    return (mu - z).square().mean()


def arm_loss(arm, z, sigreg, lamb, generator):
    """SIGReg and invariance part of the loss for arms A, B, C (see PLAN.md section 3).

    z: (N, 2, D) projections of both views. Returns (total, parts) where total is
    the regulariser part only for A and B (B adds the next-window MSE in train.py)
    and only SIGReg for C. Parts are detached scalars for logging.
    """
    sig = sigreg(z.transpose(0, 1), generator=generator)
    parts = {"sigreg": sig.detach()}
    if arm == "C":
        return lamb * sig, parts
    inv = invariance_loss(z)
    parts["inv"] = inv.detach()
    return lamb * sig + (1 - lamb) * inv, parts


def next_window_mse(pred, za_seq):
    """MSE of predicting z[t+1] from z[..t] over a sequence batch (S, T, D)."""
    return (pred[:, :-1] - za_seq[:, 1:]).square().mean()
