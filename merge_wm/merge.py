"""Merge arms. Each arm is an Ensemble over one or more models, each model being its own chart.

Single-model arms (A, B, pooled, avg, seq, distill) are an Ensemble with one chart and no switching.
gate  : two charts, identity maps, switching by typicality.
chart_orth / chart_affine / chart_mlp : two charts, maps fitted on the shared frames, switching by typicality
        and a mapped state that is less atypical in the other chart.

Typicality of a latent in chart k: Mahalanobis distance to model k's training latents (mean and covariance
stored with the model), divided by that model's 99th percentile on its training latents (ratio > 1 = atypical).
Goal and current observation are encoded by their more typical model (smallest ratio). Costs are computed in the
goal's native chart; states in another chart are mapped there first.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

import model as M
import world as W

ARMS = ("A", "B", "pooled", "avg", "seq", "gate", "distill", "chart_orth", "chart_affine", "chart_mlp")
NAIVE = ("A", "B", "avg", "seq", "gate")
CHART_ARMS = ("chart_orth", "chart_affine", "chart_mlp")


# ---------------------------------------------------------------- typicality statistics

@dataclass
class Stats:
    mu: torch.Tensor
    prec: torch.Tensor
    thr: float

    def dist(self, z: torch.Tensor) -> torch.Tensor:
        d = z - self.mu
        return ((d @ self.prec) * d).sum(-1).clamp_min(0).sqrt()

    def ratio(self, z: torch.Tensor) -> torch.Tensor:
        return self.dist(z) / self.thr


@torch.no_grad()
def fit_stats(model: M.WorldModel, images: np.ndarray, q: float = 0.99) -> Stats:
    z = M.encode(model, images).double()
    mu = z.mean(0)
    cov = torch.cov((z - mu).T) + 1e-6 * torch.eye(z.shape[1], dtype=torch.float64)
    prec = torch.linalg.inv(cov)
    d = ((z - mu) @ prec * (z - mu)).sum(-1).clamp_min(0).sqrt()
    thr = float(torch.quantile(d, q))
    return Stats(mu.float(), prec.float(), thr)


# ---------------------------------------------------------------- maps between charts

class ProcMap(nn.Module):
    """Orthogonal Procrustes with means: y = (x - mx) R + my."""
    def __init__(self, x: torch.Tensor, y: torch.Tensor):
        super().__init__()
        mx, my = x.mean(0), y.mean(0)
        u, _, vt = torch.linalg.svd((x - mx).T @ (y - my))
        self.register_buffer("mx", mx)
        self.register_buffer("my", my)
        self.register_buffer("R", u @ vt)

    def forward(self, x):
        return (x - self.mx) @ self.R + self.my


class AffineMap(nn.Module):
    """Ridge affine map on [x, 1]."""
    def __init__(self, x: torch.Tensor, y: torch.Tensor, lam: float = 1e-3):
        super().__init__()
        x1 = torch.cat([x, torch.ones(x.shape[0], 1)], 1).double()
        reg = lam * torch.eye(x1.shape[1], dtype=torch.float64)
        reg[-1, -1] = 0.0
        w = torch.linalg.solve(x1.T @ x1 + reg, x1.T @ y.double())
        self.register_buffer("W", w.float())

    def forward(self, x):
        return torch.cat([x, torch.ones(x.shape[0], 1)], 1) @ self.W


class MLPMap(nn.Module):
    """Linear skip plus a small tanh network. Early stopping on an internal validation split."""
    def __init__(self, x: torch.Tensor, y: torch.Tensor, seed: int = 0, hidden: int = 64,
                 steps: int = 3000, patience: int = 300, wd: float = 1e-4):
        super().__init__()
        torch.manual_seed(seed)
        d = x.shape[1]
        self.skip = nn.Linear(d, d)
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, d))
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(x.shape[0], generator=g)
        n_val = max(1, x.shape[0] // 5)
        va, tr = perm[:n_val], perm[n_val:]
        opt = torch.optim.Adam(self.parameters(), lr=1e-2, weight_decay=wd)
        best, best_state, bad = float("inf"), None, 0
        for _ in range(steps):
            opt.zero_grad()
            loss = ((self(x[tr]) - y[tr]) ** 2).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                v = float(((self(x[va]) - y[va]) ** 2).mean())
            if v < best - 1e-7:
                best, bad = v, 0
                best_state = copy.deepcopy(self.state_dict())
            else:
                bad += 1
                if bad >= patience:
                    break
        self.load_state_dict(best_state)
        self.eval()
        self.val_mse = best

    def forward(self, x):
        return self.skip(x) + self.net(x)


def fit_maps(zA: torch.Tensor, zB: torch.Tensor, kind: str, seed: int = 0):
    """Return (A to B, B to A) maps of the given kind fitted on the shared-frame latents."""
    if kind == "orth":
        return ProcMap(zA, zB), ProcMap(zB, zA)
    if kind == "affine":
        return AffineMap(zA, zB), AffineMap(zB, zA)
    if kind == "mlp":
        return MLPMap(zA, zB, seed), MLPMap(zB, zA, seed + 7)
    raise ValueError(kind)


class Identity(nn.Module):
    def forward(self, x):
        return x


# ---------------------------------------------------------------- ensemble

class Ensemble:
    """One or more charts. Each chart is a WorldModel with its own latent coordinates."""

    def __init__(self, models, stats=None, maps=None, switch=False):
        self.models = models
        self.K = len(models)
        self.stats = stats
        self.maps = maps or {}
        self.switch = switch and self.K > 1

    # --- encoding

    @torch.no_grad()
    def encode_native(self, obs_u8: np.ndarray, x=None):
        """Encode with the most typical chart for each image. Returns z (n, D), c (n,). x is unused here."""
        if self.K == 1:
            z = M.encode(self.models[0], obs_u8)
            return z, torch.zeros(z.shape[0], dtype=torch.long)
        zs = [M.encode(m, obs_u8) for m in self.models]
        r = torch.stack([self.stats[k].ratio(zs[k]) for k in range(self.K)], 1)
        c = r.argmin(1)
        z = torch.stack(zs, 1)[torch.arange(len(c)), c]
        return z, c

    @torch.no_grad()
    def encode_in(self, obs_u8: np.ndarray, c: torch.Tensor):
        zs = torch.stack([M.encode(m, obs_u8) for m in self.models], 1)
        return zs[torch.arange(len(c)), c]

    # --- dynamics

    @torch.no_grad()
    def predict(self, z, c, a):
        """Predictor of each row's own chart, no switching."""
        if self.K == 1:
            return self.models[0].pred(z, a)
        out = torch.empty_like(z)
        for k in range(self.K):
            m = c == k
            if m.any():
                out[m] = self.models[k].pred(z[m], a[m])
        return out

    @torch.no_grad()
    def _to_other(self, z, c):
        """Two charts: every row mapped from its chart to the other one."""
        out = z.clone()
        for k in range(self.K):
            m = c == k
            if m.any():
                out[m] = self.maps[(k, 1 - k)](z[m])
        return out

    @torch.no_grad()
    def step(self, z, c, a):
        zn = self.predict(z, c, a)
        if not self.switch:
            return zn, c
        d_cur = torch.empty(z.shape[0])
        for k in range(self.K):
            m = c == k
            if m.any():
                d_cur[m] = self.stats[k].ratio(zn[m])
        other = 1 - c
        zm = self._to_other(zn, c)
        d_oth = torch.empty(z.shape[0])
        for k in range(self.K):
            m = other == k
            if m.any():
                d_oth[m] = self.stats[k].ratio(zm[m])
        sw = (d_cur > 1.0) & (d_oth < d_cur)      # atypical here, and the mapped state is less atypical there
        z_out = torch.where(sw[:, None], zm, zn)
        c_out = torch.where(sw, other, c)
        return z_out, c_out

    @torch.no_grad()
    def to_chart(self, z, c, g):
        """Map each row from its chart c to its target chart g (tensor per row)."""
        if self.K == 1:
            return z
        out = z.clone()
        for src in range(self.K):
            for tgt in range(self.K):
                if src == tgt:
                    continue
                m = (c == src) & (g == tgt)
                if m.any():
                    out[m] = self.maps[(src, tgt)](z[m])
        return out

    def cost_maker(self, goal_z, goal_g):
        """goal_z (n, D) in each task's native chart goal_g (n,). Returns a factory that repeats per sample."""
        def make(N):
            gz = goal_z.repeat_interleave(N, 0)
            gg = goal_g.repeat_interleave(N, 0)

            def cost(z, c):
                zg = self.to_chart(z, c, gg)
                return ((zg - gz) ** 2).sum(-1)
            return cost
        return make



class Oracle:
    """True dynamics in latent = position. Used only by the planner test."""

    def encode_native(self, obs_u8, x=None):
        x = torch.as_tensor(x, dtype=torch.float32)
        return x, torch.zeros(x.shape[0], dtype=torch.long)

    def step(self, z, c, a):
        th = 1.5 * torch.sin(2 * torch.pi * z[:, 0])
        cs, sn = torch.cos(th), torch.sin(th)
        ax = cs * a[:, 0] - sn * a[:, 1]
        ay = sn * a[:, 0] + cs * a[:, 1]
        nz = z + W.STEP * torch.stack([ax, ay], -1)
        return nz.clamp(0.0, 1.0), c

    def cost_maker(self, goal_z, goal_g):
        def make(N):
            gz = goal_z.repeat_interleave(N, 0)

            def cost(z, c):
                return ((z - gz) ** 2).sum(-1)
            return cost
        return make


# ---------------------------------------------------------------- distillation

def distill(model_a: M.WorldModel, model_b: M.WorldModel, shared_images: np.ndarray, map_ba, steps: int,
            seed: int, lr: float = 1e-3, batch: int = 64):
    """Fine-tune a copy of A on the shared frames only: its encoder matches B's latents mapped to A's chart,
    and its one-step predictions at random actions match B's one-step predictions mapped to A's chart."""
    m = copy.deepcopy(model_a)
    m.train()
    zb = M.encode(model_b, shared_images)                              # B's latents, no grad
    with torch.no_grad():
        tgt_enc = map_ba(zb)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed + 3)
    imgs = torch.from_numpy(shared_images)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    n = imgs.shape[0]
    for _ in range(steps):
        idx = torch.from_numpy(rng.integers(0, n, batch))
        a = torch.from_numpy(rng.uniform(-1.0, 1.0, (batch, M.ACTION))).float()
        with torch.no_grad():
            zb_i = zb[idx]
            tgt_pred = map_ba(model_b.pred(zb_i, a))
        za = m.enc(imgs[idx])
        loss_enc = ((za - tgt_enc[idx]) ** 2).mean()
        loss_pred = ((m.pred(za, a) - tgt_pred) ** 2).mean()
        loss = loss_enc + loss_pred
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
        opt.step()
    m.eval()
    return m, {"enc": float(loss_enc), "pred": float(loss_pred)}


def build_arms(models: dict, stats: dict, maps: dict, distilled) -> dict:
    """models: {'A','B','pooled','avg','seq'}; stats: {'A','B'}; maps: {kind: (map_ab, map_ba)}."""
    arms = {
        "A": Ensemble([models["A"]]),
        "B": Ensemble([models["B"]]),
        "pooled": Ensemble([models["pooled"]]),
        "avg": Ensemble([models["avg"]]),
        "seq": Ensemble([models["seq"]]),
        "distill": Ensemble([distilled]),
        "gate": Ensemble([models["A"], models["B"]], stats=[stats["A"], stats["B"]],
                         maps={(0, 1): Identity(), (1, 0): Identity()}, switch=True),
    }
    for kind in ("orth", "affine", "mlp"):
        ab, ba = maps[kind]
        arms[f"chart_{kind}"] = Ensemble([models["A"], models["B"]], stats=[stats["A"], stats["B"]],
                                         maps={(0, 1): ab, (1, 0): ba}, switch=True)
    return arms
