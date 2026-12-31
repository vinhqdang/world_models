"""Conv encoder (latent 16), residual MLP predictor, Epps-Pulley Gaussianity penalty, and the training loop.

Loss = mean over 4 rollout steps of latent MSE between the predictor's rollout and the encoded target frames,
plus lam times the Epps-Pulley statistic on about 256 random projections of the batch latents.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LATENT = 16
ACTION = 2
ROLL = 4
N_PROJ = 256
_T = torch.linspace(0.0, 3.0, 17)
_DT = 3.0 / 16
_TRAP = torch.tensor([0.5] + [1.0] * 15 + [0.5]) * _DT          # trapezoid weights on [0, 3]
_EP_W = _TRAP * torch.exp(-_T ** 2 / 2)                          # times the Gaussian weight function
_EP_TARGET = torch.exp(-_T ** 2 / 2)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 4, 2, 1), nn.GELU(),
            nn.Conv2d(16, 32, 4, 2, 1), nn.GELU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.GELU(),
            nn.Flatten(), nn.Linear(64 * 4 * 4, LATENT))

    def forward(self, img_u8: torch.Tensor) -> torch.Tensor:
        x = img_u8.float() / 255.0 - 0.5
        return self.net(x)


class Predictor(nn.Module):
    def __init__(self, hidden: int = 64, blocks: int = 2):
        super().__init__()
        self.inp = nn.Linear(LATENT + ACTION, hidden)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden))
            for _ in range(blocks)])
        self.out = nn.Linear(hidden, LATENT)

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        h = self.inp(torch.cat([z, a], -1))
        for blk in self.blocks:
            h = h + blk(h)
        return z + self.out(F.gelu(h))


class WorldModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = Encoder()
        self.pred = Predictor()


def init_model(seed: int) -> WorldModel:
    torch.manual_seed(seed)
    return WorldModel()


def epps_pulley(z: torch.Tensor, n_proj: int = N_PROJ) -> torch.Tensor:
    """Epps-Pulley characteristic-function statistic against N(0, 1) on random unit projections, averaged."""
    d = z.shape[1]
    u = torch.randn(d, n_proj)
    u = u / u.norm(dim=0, keepdim=True)
    h = z @ u                                              # (N, P)
    ph = h[:, :, None] * _T[None, None, :]                 # (N, P, K)
    re = torch.cos(ph).mean(0)                              # (P, K)
    im = torch.sin(ph).mean(0)
    err = (re - _EP_TARGET) ** 2 + im ** 2
    return (err * _EP_W).sum(-1).mean()


def sample_batch(views, rng: np.random.Generator, n: int):
    """n windows of 5 consecutive frames and their 4 actions. Pooled training draws from each view equally."""
    k = len(views)
    per = [n // k + (1 if i < n % k else 0) for i in range(k)]
    frames, acts = [], []
    for v, m in zip(views, per):
        if m == 0:
            continue
        idx = v.windows[rng.integers(0, len(v.windows), m)]
        w, t = idx[:, 0][:, None], idx[:, 1][:, None]
        fr = v.obs[w, t + np.arange(ROLL + 1)[None]]         # (m, 5, 3, 32, 32)
        ac = v.act[w, t + np.arange(ROLL)[None]]               # (m, 4, 2)
        frames.append(fr); acts.append(ac)
    frames = np.concatenate(frames); acts = np.concatenate(acts)
    return torch.from_numpy(frames), torch.from_numpy(acts)


def train(model: WorldModel, views, steps: int, lam: float, seed: int, lr: float = 1e-3,
          batch: int = 32, log_every: int = 500):
    """Train in place on the given views for `steps` gradient steps. Returns a small log."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed + 1)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    hist = []
    for s in range(steps):
        frames, acts = sample_batch(views, rng, batch)
        b = frames.shape[0]
        z = model.enc(frames.reshape(b * (ROLL + 1), 3, 32, 32)).reshape(b, ROLL + 1, LATENT)
        zp = z[:, 0]
        preds = []
        for k in range(ROLL):
            zp = model.pred(zp, acts[:, k])
            preds.append(zp)
        pred = torch.stack(preds, 1)
        l_pred = F.mse_loss(pred, z[:, 1:])
        l_reg = epps_pulley(z.reshape(-1, LATENT))
        loss = l_pred + lam * l_reg
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if (s + 1) % log_every == 0 or s == steps - 1:
            hist.append({"step": s + 1, "pred": float(l_pred), "ep": float(l_reg)})
    model.eval()
    return hist


@torch.no_grad()
def encode(model: WorldModel, images: np.ndarray, batch: int = 1024) -> torch.Tensor:
    out = []
    for i in range(0, len(images), batch):
        out.append(model.enc(torch.from_numpy(np.ascontiguousarray(images[i:i + batch]))))
    return torch.cat(out) if out else torch.zeros(0, LATENT)


def average_models(a: WorldModel, b: WorldModel) -> WorldModel:
    m = copy.deepcopy(a)
    sa, sb = a.state_dict(), b.state_dict()
    m.load_state_dict({k: (sa[k] + sb[k]) / 2 for k in sa})
    m.eval()
    return m


def clone(m: WorldModel) -> WorldModel:
    c = copy.deepcopy(m)
    c.train()
    return c
