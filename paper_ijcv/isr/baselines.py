"""Baselines B1-B9 (DESIGN.md 5.1, 13.11) on the E1 kill test: heads on in-context descriptors, conformalisation variants.

Operationalisations (design silent): head inputs are standardised with D_tr statistics; heads train 2500 steps (batch 512,
Adam, cosine) on the 4 (context-design ID trial, query-design ID trial) pairs of every D_tr episode; selection among the
4 tuning configurations by the head's own loss on D_des; B3-het uses the dropout backbone's (deterministic) descriptor;
-pi / -U conformalisation of B2, B3 and B9 is marginal CQR; B7 uses the test weight set to the maximum calibration weight."""
import os
import numpy as np
import torch
import torch.nn as nn
from scipy.special import ndtr
from . import config as C, models as Mo, training as Tr, priors
from .conformal import conformal_quantile, weighted_conformal_quantile

PRED_Q = (0.05, 0.95)
RANGE_Q = (0.005, 0.995)


# ---------------------------------------------------------------- loading
def load_ctx(seed, kind, cfg_idx, member=None):
    name = f"{kind}_seed{seed}_cfg{cfg_idx}" + (f"_m{member}" if member is not None else "")
    ck = torch.load(os.path.join(Tr.CK, name + ".pt"))
    m = Tr.CtxModel(kind, ck["hidden"])
    m.load_state_dict(ck["state"])
    return m.eval(), ck


@torch.no_grad()
def ctx_descriptor(model, traj, bs=2000):
    """traj (N,T-1,9) one trial each -> d (N,dphi) (posterior mean for B9; dropout state as the model is set)."""
    out = []
    for i in range(0, len(traj), bs):
        d, _ = model.describe(traj[i:i + bs].unsqueeze(1))
        out.append(d)
    return torch.cat(out)


@torch.no_grad()
def query_readout(model, d, qry_z, bs=4000):
    out = []
    for i in range(0, len(d), bs):
        z1 = qry_z[i:i + bs, 1]
        pred = Mo.rollout(model.f, z1, Tr.zeros_a(len(z1)), d[i:i + bs], C.READOUT_FRAME - 1)
        out.append(pred[:, -1, 1, 0])
    return torch.cat(out).numpy()


def feats(d, qry_z):
    """Head input (d, z^q_1 / H) as in 13.11 (standardised later)."""
    z1 = qry_z[:, 1].reshape(len(qry_z), -1)
    return torch.cat([d, z1 / C.H], -1).numpy()


# ---------------------------------------------------------------- heads
class Head(nn.Module):
    def __init__(self, din, hidden, dout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, dout))

    def forward(self, x):
        return self.net(x)


def pinball(pred, y, qs, w=None):
    loss = 0.0
    for i, q in enumerate(qs):
        e = y - pred[:, i]
        l = torch.maximum(q * e, (q - 1) * e)
        loss = loss + (l if w is None else l * w)
    return loss.mean()


def gauss_nll(pred, y, w=None):
    mu, lv = pred[:, 0], pred[:, 1].clamp(-8, 6)
    l = 0.5 * (lv + (y - mu) ** 2 / lv.exp())
    return (l if w is None else l * w).mean()


class FittedHead:
    def __init__(self, net, xm, xs, ym, ys, kind):
        self.net, self.xm, self.xs, self.ym, self.ys, self.kind = net, xm, xs, ym, ys, kind

    @torch.no_grad()
    def __call__(self, X):
        out = self.net(torch.as_tensor((X - self.xm) / self.xs, dtype=torch.float32)).numpy()
        if self.kind == "gauss":
            return out[:, 0] * self.ys + self.ym, np.exp(0.5 * np.clip(out[:, 1], -8, 6)) * self.ys
        return out * self.ys + self.ym        # (N, 2) quantile outputs, sorted


def fit_head(Xtr, ytr, Xdes, ydes, kind, qs=None, w=None, steps=2500, seed=0, grid=C.TUNE_GRID):
    """Train over the 4 tuning configurations, keep the one with lowest own loss on D_des."""
    xm, xs = Xtr.mean(0), Xtr.std(0) + 1e-6
    ym, ys = float(ytr.mean()), float(ytr.std())
    Xt = torch.as_tensor((Xtr - xm) / xs, dtype=torch.float32)
    yt = torch.as_tensor((ytr - ym) / ys, dtype=torch.float32)
    Xd = torch.as_tensor((Xdes - xm) / xs, dtype=torch.float32)
    yd = torch.as_tensor((ydes - ym) / ys, dtype=torch.float32)
    wt = None if w is None else torch.as_tensor(w / w.mean(), dtype=torch.float32)
    dout = 2
    best, bl = None, np.inf
    for ci, (lr, hidden) in enumerate(grid):
        torch.manual_seed(seed * 10 + ci)
        net = Head(Xt.shape[1], hidden, dout)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        g = torch.Generator().manual_seed(seed * 10 + ci)
        for it in range(steps):
            idx = torch.randint(0, len(Xt), (512,), generator=g)
            out = net(Xt[idx])
            if kind == "gauss":
                loss = gauss_nll(out, yt[idx], None if wt is None else wt[idx])
            else:
                out = torch.sort(out, 1)[0] if False else out
                loss = pinball(out, yt[idx], qs, None if wt is None else wt[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        with torch.no_grad():
            o = net(Xd)
            dl = float(gauss_nll(o, yd) if kind == "gauss" else pinball(o, yd, qs))
        if dl < bl:
            best, bl = net, dl
    return FittedHead(best.eval(), xm, xs, ym, ys, kind)


# ---------------------------------------------------------------- interval constructions
def mixture_quantile(mu, sd, q, iters=60):
    """Quantile q of an equal-weight Gaussian mixture; mu, sd (M, N)."""
    lo = (mu - 8 * sd).min(0); hi = (mu + 8 * sd).max(0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        cdf = ndtr((mid[None] - mu) / sd).mean(0)
        hi = np.where(cdf > q, mid, hi); lo = np.where(cdf > q, lo, mid)
    return 0.5 * (lo + hi)


def cqr_fit(lo, hi, y, groups, alpha=C.ALPHA):
    """Per-group CQR correction q_hat (groups array of ints; marginal: zeros)."""
    E = np.maximum(lo - y, y - hi)
    return {int(g): conformal_quantile(E[groups == g], alpha) for g in np.unique(groups)}


def cqr_apply(lo, hi, groups, qh):
    corr = np.array([qh.get(int(g), np.inf) for g in groups])
    return lo - corr, hi + corr


def residual_fit(res, groups, alpha=C.ALPHA):
    return {int(g): conformal_quantile(res[groups == g], alpha) for g in np.unique(groups)}


def kmeans_groups(d_fit, K=C.K_B):
    from sklearn.cluster import KMeans
    m, s = d_fit.mean(0), d_fit.std(0) + 1e-8
    km = KMeans(n_clusters=K, init="k-means++", n_init=10, random_state=0).fit((d_fit - m) / s)
    return lambda d: km.predict((d - m) / s)


def knn_flatten_weights(dbar, k=20, clip=20.0):
    """Label-free flattening weights ~ 1/p_hat(dbar) via the 20-NN density, clipped at clip x median (5.1 B6)."""
    from sklearn.neighbors import NearestNeighbors
    z = (dbar - dbar.mean(0)) / (dbar.std(0) + 1e-8)
    rk = NearestNeighbors(n_neighbors=k + 1).fit(z).kneighbors(z)[0][:, -1]
    w = rk ** z.shape[1]
    w = np.minimum(w, clip * np.median(w))
    return w / w.mean()
