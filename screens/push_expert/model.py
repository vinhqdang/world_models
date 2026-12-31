"""Ensemble state world models for the push-v3 kill test.

State s (7): [hand xyz (0:3), gripper (3), puck xyz (4:7)].
Block = 5 env steps. Window at env step t: input (s_t, s_t - s_{t-5}, executed action block 5x4 flattened),
target s_{t+5} - s_t. Windows: t = 0 (zero history) and every t in [5, 95].

Arms (see ARMS): rel=False -> absolute state input (34-d); rel=True -> relative input (32-d):
  [puck_x-hand_x, puck_y-hand_y, hand_z, gripper, puck_z, history(7), action(20)].
"""
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import BLOCK, DATA_DIR, HERE

CKPT_DIR = os.path.join(HERE, "ckpt")
N_ENS = 5
HIDDEN = 256
DEPTH = 3
STEPS = 20000
BATCH = 1024
LR = 1e-3
WD = 1e-4
STD_FLOOR = 1e-4
RECOMB_HAND_PUCK = 0.06   # m, "hand-puck distance > 6 cm at both ends"
RECOMB_STILL = 1e-3       # m, puck displacement within the block counted as "still" (assumption)

# arm -> config. E and F reuse / extend the B/F training described in PLAN.md.
ARMS = {
    "A": dict(data="expert", rel=False, mirror=False, recomb=False, model="A"),
    "B": dict(data="expert", rel=True, mirror=False, recomb=False, model="B"),
    "C": dict(data="expert", rel=True, mirror=True, recomb=False, model="C"),
    "D": dict(data="expert", rel=True, mirror=False, recomb=True, model="D"),
    "E": dict(data="expert", rel=True, mirror=False, recomb=False, model="B", pess=True),
    "F": dict(data="expert", rel=True, mirror=True, recomb=True, model="F", cond=True, pess=True),
    "X": dict(data="noisy", rel=False, mirror=False, recomb=False, model="X"),
    "Y": dict(data="noisy", rel=True, mirror=False, recomb=False, model="Y"),
}
MODEL_KEYS = ("A", "B", "C", "D", "F", "X", "Y")


# ----------------------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------------------
def rel_state(s):
    """Translation-invariant state: puck-hand xy, hand z, gripper, puck z. Works on np or torch."""
    if isinstance(s, np.ndarray):
        return np.stack([s[..., 4] - s[..., 0], s[..., 5] - s[..., 1], s[..., 2], s[..., 3], s[..., 6]], -1)
    return torch.stack([s[..., 4] - s[..., 0], s[..., 5] - s[..., 1], s[..., 2], s[..., 3], s[..., 6]], -1)


def features(s, dp, a, rel):
    base = rel_state(s) if rel else s
    if isinstance(s, np.ndarray):
        return np.concatenate([base, dp, a], -1)
    return torch.cat([base, dp, a], -1)


def mirror(S, DP, A, DS, axis):
    """Reflect the scene about the x=0 plane ('x': flips state x of hand and puck, and action x)
    or the y=0 plane ('y'). Works on raw window arrays (N,7) and (N,20). Involutive."""
    S, DP, A, DS = S.copy(), DP.copy(), A.copy(), DS.copy()
    idx, ai = ([0, 4], 0) if axis == "x" else ([1, 5], 1)
    for arr in (S, DP, DS):
        arr[:, idx] *= -1
    A3 = A.reshape(-1, BLOCK, 4)
    A3[:, :, ai] *= -1
    return S, DP, A3.reshape(-1, BLOCK * 4), DS


def mirror_augment(S, DP, A, DS):
    """Original + x-mirror + y-mirror + both (4x)."""
    parts = [(S, DP, A, DS), mirror(S, DP, A, DS, "x"), mirror(S, DP, A, DS, "y")]
    xy = mirror(*mirror(S, DP, A, DS, "x"), "y")
    parts.append(xy)
    return [np.concatenate([p[i] for p in parts], 0) for i in range(4)]


def windows(O7, A):
    """O7 (E,101,7), A (E,100,4) -> windows over t in {0} U [5,95]."""
    E = O7.shape[0]
    ts = np.array([0] + list(range(5, 96)))
    S = O7[:, ts]
    prev_idx = np.maximum(ts - BLOCK, 0)
    Sp = np.where((ts >= BLOCK)[None, :, None], O7[:, prev_idx], S)
    DP = S - Sp
    Ab = np.stack([A[:, t:t + BLOCK].reshape(E, BLOCK * 4) for t in ts], axis=1)
    DS = O7[:, ts + BLOCK] - S
    flat = lambda x: x.reshape(E * len(ts), *x.shape[2:])
    return flat(S), flat(DP), flat(Ab), flat(DS)


def recombine(S, DP, A, DS, rng):
    """For far (>6 cm at both block ends), still-puck windows i, replace the puck's relative xy
    by that of another far still window j. Puck displacement of the synthetic window is zero."""
    hand0, puck0 = S[:, 0:3], S[:, 4:7]
    end = S + DS
    d0 = np.linalg.norm(puck0 - hand0, axis=1)
    d1 = np.linalg.norm(end[:, 4:7] - end[:, 0:3], axis=1)
    still = np.linalg.norm(DS[:, 4:7], axis=1) < RECOMB_STILL
    elig = np.where((d0 > RECOMB_HAND_PUCK) & (d1 > RECOMB_HAND_PUCK) & still)[0]
    j = rng.choice(elig, size=len(elig))
    Sn = S[elig].copy()
    Sn[:, 4:6] = S[elig, 0:2] + (S[j, 4:6] - S[j, 0:2])
    DPn = DP[elig].copy()
    DPn[:, 4:7] = 0.0
    DSn = DS[elig].copy()
    DSn[:, 4:7] = 0.0
    return Sn, DPn, A[elig].copy(), DSn, len(elig)


def build_set(cfg, seed):
    z = np.load(os.path.join(DATA_DIR, "expert.npz" if cfg["data"] == "expert" else "noisy.npz"))
    S, DP, A, DS = windows(z["obs7"], z["act"])
    n_rec = 0
    if cfg["recomb"]:
        rng = np.random.default_rng(np.random.SeedSequence([seed, 77]))
        Sn, DPn, An, DSn, n_rec = recombine(S, DP, A, DS, rng)
        S, DP, A, DS = [np.concatenate([x, y], 0) for x, y in zip((S, DP, A, DS), (Sn, DPn, An, DSn))]
    if cfg["mirror"]:
        S, DP, A, DS = mirror_augment(S, DP, A, DS)
    return S, DP, A, DS, n_rec


# ----------------------------------------------------------------------------------------
# Ensemble network: N_ENS MLPs evaluated together with batched matmuls
# ----------------------------------------------------------------------------------------
class Ensemble(nn.Module):
    def __init__(self, din, dout=7, n=N_ENS, hidden=HIDDEN, depth=DEPTH):
        super().__init__()
        dims = [din] + [hidden] * depth + [dout]
        self.W = nn.ParameterList()
        self.b = nn.ParameterList()
        for i in range(len(dims) - 1):
            bound = 1.0 / np.sqrt(dims[i])
            self.W.append(nn.Parameter(torch.empty(n, dims[i], dims[i + 1]).uniform_(-bound, bound)))
            self.b.append(nn.Parameter(torch.empty(n, 1, dims[i + 1]).uniform_(-bound, bound)))

    def forward(self, x):  # x (n, N, din)
        h = x
        last = len(self.W) - 1
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = torch.baddbmm(b, h, W)
            if i < last:
                h = F.silu(h)
        return h


class Dyn(nn.Module):
    """Ensemble dynamics p(s_{t+5} - s_t | s_t, s_t - s_{t-5}, action block)."""

    def __init__(self, din, rel, n=N_ENS):
        super().__init__()
        self.rel = rel
        self.n = n
        self.ens = Ensemble(din, 7, n)
        self.register_buffer("xmu", torch.zeros(din))
        self.register_buffer("xsd", torch.ones(din))
        self.register_buffer("ymu", torch.zeros(7))
        self.register_buffer("ysd", torch.ones(7))
        self.pen = None  # dict of tensors for the conditional Gaussian (arm F)

    def set_pen(self, pen):
        self.pen = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in pen.items()}

    @torch.no_grad()
    def predict(self, s, dp, a):
        """s, dp: (N,7); a: (N,20). Returns ensemble-mean state delta (N,7) and
        ensemble disagreement (N,) = norm of member std of the predicted delta."""
        x = features(s, dp, a, self.rel)
        xn = (x - self.xmu) / self.xsd
        out = self.ens(xn.unsqueeze(0).expand(self.n, -1, -1).contiguous())
        d = out * self.ysd + self.ymu
        mean = d.mean(0)
        dis = d.std(0, unbiased=False).norm(dim=-1)
        return mean, dis

    @torch.no_grad()
    def pen_excess(self, s, a):
        """max(0, d2 - c) with d2 the Mahalanobis distance of the action block a from the
        conditional Gaussian p(a | relative state of s)."""
        p = self.pen
        r = rel_state(s)
        mu = p["mu_a"] + (r - p["mu_r"]) @ p["K"].T
        d = a - mu
        d2 = ((d @ p["M"]) * d).sum(-1)
        return (d2 - p["c"]).clamp(min=0.0)


def fit_conditional(S, A):
    """Joint Gaussian over [relative state (5), action block (20)], conditioned on the relative state."""
    R = rel_state(S).astype(np.float64)
    Z = np.concatenate([R, A.astype(np.float64)], 1)
    mu = Z.mean(0)
    cov = np.cov(Z, rowvar=False) + 1e-6 * np.eye(Z.shape[1])
    mu_r, mu_a = mu[:5], mu[5:]
    S_rr, S_ar = cov[:5, :5] + 1e-6 * np.eye(5), cov[5:, :5]
    S_aa = cov[5:, 5:]
    K = S_ar @ np.linalg.inv(S_rr)
    S_c = S_aa - K @ S_ar.T + 1e-4 * np.eye(20)
    M = np.linalg.inv(S_c)
    mu_c = mu_a + (R - mu_r) @ K.T
    d = A - mu_c
    d2 = np.einsum("ni,ij,nj->n", d, M, d)
    c = float(np.quantile(d2, 0.95))
    return dict(mu_a=mu_a, mu_r=mu_r, K=K, M=M, c=c)


def make_dyn(arm_cfg, din):
    return Dyn(din, arm_cfg["rel"])


def ckpt_path(model_key, seed):
    return os.path.join(CKPT_DIR, f"{model_key}_{seed}.pt")


def train_model(model_key, seed, steps=STEPS, log=print):
    """Train the ensemble for a model key (A,B,C,D,F,X,Y) with a given seed."""
    cfg = [v for k, v in ARMS.items() if v["model"] == model_key][0]
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.time()
    S, DP, A, DS, n_rec = build_set(cfg, seed)
    X = features(S, DP, A, cfg["rel"]).astype(np.float32)
    Y = DS.astype(np.float32)
    log(f"[{model_key} seed {seed}] samples {len(X)} (recombined {n_rec}) din {X.shape[1]}")
    dyn = make_dyn(cfg, X.shape[1])
    xmu, xsd = X.mean(0), np.maximum(X.std(0), STD_FLOOR)
    ymu, ysd = Y.mean(0), np.maximum(Y.std(0), STD_FLOOR)
    dyn.xmu.copy_(torch.as_tensor(xmu))
    dyn.xsd.copy_(torch.as_tensor(xsd))
    dyn.ymu.copy_(torch.as_tensor(ymu))
    dyn.ysd.copy_(torch.as_tensor(ysd))
    pen = fit_conditional(S, A) if cfg.get("cond") else None
    if pen is not None:
        dyn.set_pen(pen)
        log(f"[{model_key}] conditional Gaussian c95 = {pen['c']:.3f}")
    Xt = torch.as_tensor((X - xmu) / xsd)
    Yt = torch.as_tensor((Y - ymu) / ysd)
    N = Xt.shape[0]
    opt = torch.optim.AdamW(dyn.ens.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    dyn.train()
    run = 0.0
    for it in range(1, steps + 1):
        idx = torch.randint(0, N, (N_ENS, BATCH))
        pred = dyn.ens(Xt[idx])
        loss = ((pred - Yt[idx]) ** 2).mean(dim=(1, 2)).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * loss.item() / N_ENS if it > 1 else loss.item() / N_ENS
        if it % 2000 == 0:
            log(f"[{model_key} seed {seed}] it {it}/{steps} loss/member ~{run:.4f} "
                f"({time.time() - t0:.0f}s)")
    dyn.eval()
    os.makedirs(CKPT_DIR, exist_ok=True)
    torch.save({"state": dyn.state_dict(), "rel": cfg["rel"], "din": X.shape[1],
                "pen": pen, "model_key": model_key, "seed": seed, "steps": steps}, ckpt_path(model_key, seed))
    log(f"[{model_key} seed {seed}] done in {time.time() - t0:.0f}s")
    return dyn


def load_model(model_key, seed):
    ck = torch.load(ckpt_path(model_key, seed), weights_only=False)
    dyn = Dyn(ck["din"], ck["rel"])
    dyn.load_state_dict(ck["state"])
    if ck["pen"] is not None:
        dyn.set_pen(ck["pen"])
    dyn.eval()
    return dyn


if __name__ == "__main__":
    import sys

    torch.set_num_threads(int(os.environ.get("TT","4")))
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    keys = sys.argv[2:] or list(MODEL_KEYS)
    for k in keys:
        train_model(k, seed)
