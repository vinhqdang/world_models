"""Arms for the hidden-driver test. The authors' simulator and models are imported from their checkout (path in the
RWM_REPO environment variable); nothing from it is copied into this folder.

Every arm is fitted on the world's history (indices below ORIGIN) and scored with the authors' pc.score on the
original confounded world. The randomised arms are trained on a world in which 12 carts are pushed at random.
"""
from __future__ import annotations

import copy
import importlib.util
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

import ssm

PC_FILE = Path(os.environ["RWM_REPO"]) / "scripts" / "paper3_control.py"


def _load_authors_module(path: Path):
    spec = importlib.util.spec_from_file_location("paper3_control_authors", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pc = _load_authors_module(PC_FILE)
assert (pc.CARTS, pc.ORIGIN, pc.HORIZON, pc.DT) == (ssm.CARTS, ssm.ORIGIN, ssm.HORIZON, ssm.DT)

ARMS = ("base", "long", "jepa", "latent7", "lin26", "ssm_exo", "ssm_joint", "ssm_crude",
        "wind_hist", "wind_all", "rnd_mix", "rnd_ft", "rnd_only")
BASE_NAME = "wm_d32_s2000_h26"
N_RANDOM = 12
FT_STEPS, FT_LR = 500, 1e-3


def make_world(shape: str, strength: float, seed: int):
    return pc.World(shape, strength, seed)


def randomised_world(w, n: int = N_RANDOM, seed: int = 0):
    """Copy of w in which carts 0..n-1 get pushes drawn as the operator at strength 0. The wind, process noise,
    position noise and velocity noise are the same as in w; v, dx and vmeas are recomputed as World.__init__ does.
    The draws use their own random stream, so the other carts are unchanged."""
    out = copy.deepcopy(w)
    steps = w.push.shape[1]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x5EED]))
    give_prob = 1 / (1 + np.exp(-(-1.0)))  # operator at strength 0: sigmoid(-1 + 0 * head)
    give = rng.random((n, steps)) < give_prob
    size = 0.1 + 0.5 / (1 + np.exp(-(rng.normal(0, 0.5, (n, steps)))))  # strength 0 removes the head term
    push = out.push.copy()
    push[:n] = np.where(give, size, 0.0)
    out.push = push
    out.v = out.velocity(out.push)
    x = np.concatenate([np.zeros((pc.CARTS, 1)), np.cumsum(pc.DT * out.v, axis=1)], axis=1) + out.pos_noise
    out.dx = np.diff(x, axis=1)
    out.vmeas = out.v + out.vel_noise
    return out


def _view(w, rows: int):
    """World view with only the first `rows` carts (what the fit may read)."""
    return SimpleNamespace(dx=w.dx[:rows], push=w.push[:rows], vmeas=w.vmeas[:rows], wind=w.wind[:rows])


# ----------------------------------------------------------------------------------------- linear, 26 lags
class Lin26:
    LAGS = 26
    FIRST = 27

    def _feat(self, dx, push, t):
        cols = [push[:, t]] + [dx[:, t - k] for k in range(1, self.LAGS + 1)] \
            + [push[:, t - k] for k in range(1, self.LAGS + 1)] + [np.ones(dx.shape[0])]
        return np.stack(cols, axis=1)

    def fit(self, w):
        X = np.concatenate([self._feat(w.dx, w.push, t) for t in range(self.FIRST, pc.ORIGIN)])
        y = np.concatenate([w.dx[:, t] for t in range(self.FIRST, pc.ORIGIN)])
        self.coef = np.linalg.lstsq(X, y, rcond=None)[0]
        return self

    def predict(self, w, push) -> np.ndarray:
        dx = np.concatenate([w.dx[:, :pc.ORIGIN], np.zeros((pc.CARTS, pc.HORIZON))], axis=1)
        out = np.zeros((pc.CARTS, pc.HORIZON))
        for j, t in enumerate(range(pc.ORIGIN, pc.ORIGIN + pc.HORIZON)):
            dx[:, t] = self._feat(dx, push, t) @ self.coef
            out[:, j] = dx[:, t]
        return out


# ----------------------------------------------------------------------------------------- wind-channel models
class WindWorldModel(pc.WorldModel):
    """The authors' world model with optional wind inputs. enc_extra: wind as an encoder channel (history).
    cell_extra: the true wind at each rollout step, fed to the GRU cell with the push. Same training settings as
    the base model; the loop mirrors pc.WorldModel.fit without the rule and latent options."""
    enc_extra = 0
    cell_extra = 0

    def _build(self):
        torch.manual_seed(self.seed)
        d = self.d
        self.enc = nn.GRU(2 + self.enc_extra, d, batch_first=True)
        self.cell = nn.GRUCell(1 + self.cell_extra, d)
        self.read = nn.Linear(d, 1)
        self.pred = nn.Sequential(nn.Linear(d + pc.HORIZON, d), nn.ReLU(), nn.Linear(d, d))
        self.mods = nn.ModuleList([self.enc, self.cell, self.read, self.pred])
        self.extra = []

    def _inputs(self, w, t0, idx):
        x = pc.WorldModel._inputs(self, w, t0, idx)
        if self.enc_extra:
            sl = slice(t0 - self.hist, t0)
            x = np.concatenate([x, w.wind[idx, sl][..., None]], axis=-1)
        return x

    def _roll_wind(self, h, push, wind):
        outs = []
        for j in range(pc.HORIZON):
            a = push[:, j:j + 1]
            inp = torch.cat([a, wind[:, j:j + 1]], 1) if self.cell_extra else a
            h = self.cell(inp, h)
            outs.append(self.read(h))
        return torch.cat(outs, 1)

    def fit(self, w):
        torch.set_num_threads(1)
        rng = np.random.default_rng(self.seed)
        self.sx = float(w.dx[:, :pc.ORIGIN].std())
        self.sv = float(w.vmeas[:, :pc.ORIGIN].std())
        self._build()
        opt = torch.optim.Adam(list(self.mods.parameters()), lr=3e-3)
        lo, hi = self.hist + 1, pc.ORIGIN - pc.HORIZON - 1
        for _ in range(self.steps):
            idx = rng.integers(0, pc.CARTS, 128)
            t0 = rng.integers(lo, hi + 1, 128)
            x = np.stack([self._inputs(w, t, np.array([i]))[0] for t, i in zip(t0, idx)])
            a = np.stack([w.push[i, t:t + pc.HORIZON] for t, i in zip(t0, idx)])
            wd = np.stack([w.wind[i, t:t + pc.HORIZON] for t, i in zip(t0, idx)])
            y = np.stack([w.dx[i, t:t + pc.HORIZON] for t, i in zip(t0, idx)]) / self.sx
            xt = torch.as_tensor(x, dtype=torch.float32)
            h = self._encode(xt)
            out = self._roll_wind(h, torch.as_tensor(a, dtype=torch.float32),
                                  torch.as_tensor(wd, dtype=torch.float32))
            loss = ((out - torch.as_tensor(y, dtype=torch.float32)) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return self

    def predict(self, w, push) -> np.ndarray:
        idx = np.arange(pc.CARTS)
        with torch.no_grad():
            x = self._inputs(w, pc.ORIGIN, idx)
            a = torch.as_tensor(push[:, pc.ORIGIN:pc.ORIGIN + pc.HORIZON], dtype=torch.float32)
            wd = torch.as_tensor(w.wind[:, pc.ORIGIN:pc.ORIGIN + pc.HORIZON], dtype=torch.float32)
            out = self._roll_wind(self._encode(x), a, wd)
        return out.numpy() * self.sx


class WindHist(WindWorldModel):
    enc_extra = 1


class WindAll(WindWorldModel):
    enc_extra = 1
    cell_extra = 1


# ----------------------------------------------------------------------------------------- continued training
def finetune(model, view, steps: int = FT_STEPS, lr: float = FT_LR, seed: int = 0):
    """Further Adam steps on batches drawn from the rows of `view` only. Same batch construction and loss as the
    authors' fit (base settings: hist, horizon, normalisation constants of the fitted model)."""
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(list(model.mods.parameters()) + model.extra, lr=lr)
    lo, hi = model.hist + 1, pc.ORIGIN - pc.HORIZON - 1
    n = view.dx.shape[0]
    for _ in range(steps):
        idx = rng.integers(0, n, 128)
        t0 = rng.integers(lo, hi + 1, 128)
        x = np.stack([model._inputs(view, t, np.array([i]))[0] for t, i in zip(t0, idx)])
        a = np.stack([view.push[i, t:t + pc.HORIZON] for t, i in zip(t0, idx)])
        y = np.stack([view.dx[i, t:t + pc.HORIZON] for t, i in zip(t0, idx)]) / model.sx
        h = model._encode(torch.as_tensor(x, dtype=torch.float32))
        out, _ = model._roll(h, torch.as_tensor(a, dtype=torch.float32), None)
        loss = ((out - torch.as_tensor(y, dtype=torch.float32)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


# ----------------------------------------------------------------------------------------- dispatch
SSM_MODE = {"ssm_exo": "exo", "ssm_joint": "joint", "ssm_crude": "crude"}


def build_fitted(arm: str, w, seed: int):
    """Fit the named arm on the training data for this world and return the fitted model."""
    if arm == "base":
        return pc.build(BASE_NAME, seed).fit(w)
    if arm == "long":
        return pc.WorldModel(d=64, steps=8000, hist=26, seed=seed).fit(w)
    if arm == "jepa":
        return pc.build("wm_jepa", seed).fit(w)
    if arm == "latent7":
        return pc.build("wm_latent7", seed).fit(w)
    if arm == "lin26":
        return Lin26().fit(w)
    if arm in SSM_MODE:
        return ssm.StateSpace(mode=SSM_MODE[arm], seed=seed).fit(w)
    if arm == "wind_hist":
        return WindHist(d=32, steps=2000, hist=26, seed=seed).fit(w)
    if arm == "wind_all":
        return WindAll(d=32, steps=2000, hist=26, seed=seed).fit(w)
    if arm == "rnd_mix":
        return pc.build(BASE_NAME, seed).fit(randomised_world(w, N_RANDOM, seed))
    if arm == "rnd_ft":
        rw = randomised_world(w, N_RANDOM, seed)
        m = pc.build(BASE_NAME, seed).fit(w)  # base on the original log, as in PLAN.md
        return finetune(m, _view(rw, N_RANDOM), FT_STEPS, FT_LR, seed)
    if arm == "rnd_only":
        rw = randomised_world(w, N_RANDOM, seed)
        saved = pc.CARTS
        pc.CARTS = N_RANDOM  # the authors' batch sampler draws rows from range(CARTS)
        try:
            return pc.build(BASE_NAME, seed).fit(_view(rw, N_RANDOM))
        finally:
            pc.CARTS = saved
    raise ValueError(arm)


def timed_fit_score(arm: str, shape: str, strength: float, seed: int) -> dict:
    """Fit, score with the authors' pc.score on the original world, and add the derived fields."""
    w = make_world(shape, strength, seed)
    t0 = time.time()
    model = build_fitted(arm, w, seed)
    rec = pc.score(w, model)
    rec["seconds"] = round(time.time() - t0, 1)
    rec.update(arm=arm, shape=shape, strength=strength, seed=seed)
    rec["err_in"] = float(np.mean([rec["err_steady_30"], rec["err_light_15"], rec["err_no_push"]]))
    rec["err_out"] = float(np.mean([rec["err_push_80"], rec["err_push_100"]]))
    if hasattr(model, "report"):
        rec["ssm"] = model.report
    return rec
