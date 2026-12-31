"""Differentiable state-space model for the hidden-driver test (torch, float64).

Latent state per cart: a hidden wind-like force w_t (AR(1), unit stationary variance) and a velocity v_t.

    w_t = rho * w_{t-1} + sqrt(1 - rho^2) * eta_t
    a_t | w_t   policy: give ~ Bernoulli(sigmoid(a0 + a1 w_t)); if given, the size is modelled on a transform
                (joint: logit((size - 0.1) / 0.5) ~ N(b0 + b1 w_t, tau^2); crude: size ~ N(b0 + b1 w_t, tau^2))
    v_t = v_{t-1} + DT * (g(a_t) + bias - d1 v_{t-1} - d2 v_{t-1} |v_{t-1}| + c w_t + sp xi_t)
    dx_t = DT * v_t + r * eps_t            (iid observation noise, an approximation)

Order inside a step: w_t is predicted, the action update uses a_t (joint and crude only), v_t is predicted
(drag linearised at the mean), then dx_t is observed. Gaussian assumed-density filter over (w, v).

Modes: 'exo' (push treated as exogenous, no action update), 'joint' (the action also informs the hidden force,
correct policy family), 'crude' (action informs the hidden force through a plain Gaussian, linear model of the raw
size).

Restarts are batched: every parameter has a leading restart dimension, and the filter runs all restarts at once.
The restarts share no state, and Adam is elementwise, so this is the same optimisation as separate runs.

The fit reads dx and push at indices below ORIGIN only. predict reads dx and push below ORIGIN plus the push plan
passed in for the forecast window.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

DT = 0.1          # time step (matches the simulator)
ORIGIN = 280      # first forecast index; the model may read indices below this only
HORIZON = 8
CARTS = 240
WIN = 70          # training window length; ORIGIN must be a multiple of it
BURN = 10         # first steps of each window left out of the loss
N_ITER = 1000     # Adam iterations (all restarts together); see the report for convergence
LR = 0.03
KNOTS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])  # g has knots 0, 0.1, ..., 0.6 with g(0) = 0
D = torch.float64
LOG2PI = math.log(2.0 * math.pi)
MODES = ("exo", "joint", "crude")

_gh_t, _gh_w = np.polynomial.hermite.hermgauss(21)
GH_T = torch.tensor(_gh_t, dtype=D)                                    # nodes for weight exp(-t^2)
LOG_GH_W = torch.tensor(np.log(_gh_w / math.sqrt(math.pi)), dtype=D)   # normalised weights

# Restart initialisations. Only the starting point differs; selection is by training likelihood.
RESTARTS = (
    dict(slope=0.0, a1=0.5, b1=0.5, seed=0),
    dict(slope=-1.0, a1=-0.5, b1=-0.5, seed=1),
    dict(slope=2.0, a1=0.5, b1=-0.5, seed=2),
)
_DEFAULTS = dict(slope=0.0, a1=0.5, b1=0.5, c=0.5, d1=0.3, d2=0.1, rho=0.9, sp=0.2, r=0.01,
                 a0=0.0, b0=0.0, tau=0.5, bias=0.0, seed=0)


def _isp(x: float) -> float:
    """Inverse of softplus."""
    return math.log(math.expm1(x))


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


class StateSpace(nn.Module):
    def __init__(self, mode: str = "joint", inits=None, **kw):
        super().__init__()
        assert mode in MODES
        self.mode = mode
        rows = [dict(_DEFAULTS, **kw)] if inits is None else [dict(_DEFAULTS, **x) for x in inits]
        R = len(rows)

        def col(key, f):
            return nn.Parameter(torch.tensor([f(r[key]) for r in rows], dtype=D))

        self.r_rho = col("rho", _logit)
        self.r_c = col("c", _isp)
        self.r_d1 = col("d1", _isp)
        self.r_d2 = col("d2", _isp)
        self.r_sp = col("sp", _isp)
        self.r_r = col("r", _isp)
        self.r_tau = col("tau", _isp)
        self.a0 = col("a0", float)
        self.a1 = col("a1", float)
        self.b0 = col("b0", float)
        self.b1 = col("b1", float)
        self.bias = col("bias", float)
        gh = [r["slope"] * KNOTS + 0.01 * np.random.default_rng(r["seed"]).standard_normal(len(KNOTS))
              for r in rows]
        self.gh = nn.Parameter(torch.tensor(np.array(gh), dtype=D).reshape(R, len(KNOTS)))

    # ------------------------------------------------------------------ parameters (each (R, 1) or (R, 6))
    def pars(self) -> dict:
        s = F.softplus
        col = lambda t: t[:, None]  # noqa: E731
        return dict(rho=col(torch.sigmoid(self.r_rho)), c=col(s(self.r_c)), d1=col(s(self.r_d1)),
                    d2=col(s(self.r_d2)), sp=col(s(self.r_sp)), r=col(s(self.r_r)), tau=col(s(self.r_tau)),
                    a0=col(self.a0), a1=col(self.a1), b0=col(self.b0), b1=col(self.b1), bias=col(self.bias))

    def g(self, a: torch.Tensor) -> torch.Tensor:
        """Piecewise-linear push curve, shape (R, N) for a of shape (N,). Beyond 0.6 it extends linearly with
        the last slope."""
        G = torch.cat([self.gh.new_zeros(self.gh.shape[0], 1), self.gh], 1)
        i = torch.clamp(torch.floor(a / 0.1), 0, len(KNOTS) - 1).long()
        frac = (a - 0.1 * i.to(D)) / 0.1
        return G[:, i] + (G[:, i + 1] - G[:, i]) * frac

    def params_dict(self, row: int = 0) -> dict:
        p = {k: float(v[row, 0]) for k, v in self.pars().items()}
        p.update(a0=float(self.a0[row]), a1=float(self.a1[row]), b0=float(self.b0[row]),
                 b1=float(self.b1[row]), bias=float(self.bias[row]))
        p["g_heights"] = [float(x) for x in self.gh[row].detach()]
        return p

    # ------------------------------------------------------------------ filter
    def _action_update(self, mw, Pww, a, given, p):
        """Quadrature update of w from the action: 21-point Gauss-Hermite on the marginal of w.
        mw, Pww: (R, N). Returns the tilted mean and variance of w and the log normaliser, all (R, N)."""
        x = mw[..., None] + torch.sqrt(2.0 * Pww)[..., None] * GH_T          # (R, N, K)
        z1 = p["a0"][..., None] + p["a1"][..., None] * x
        gv = given[:, None]                                                  # (N, 1)
        logL = torch.where(gv, F.logsigmoid(z1), F.logsigmoid(-z1))
        mu = p["b0"][..., None] + p["b1"][..., None] * x
        tau2 = (p["tau"] ** 2)[..., None]
        if self.mode == "joint":
            a_s = torch.where(given, a, torch.full_like(a, 0.3))             # placeholder where no push
            u = (a_s - 0.1) / 0.5
            obs = (torch.log(u) - torch.log1p(-u))[:, None]
        else:
            obs = a[:, None]
        size_ll = -0.5 * (LOG2PI + torch.log(tau2) + (obs - mu) ** 2 / tau2)
        logL = logL + torch.where(gv, size_ll, torch.zeros_like(size_ll))
        lw = LOG_GH_W + logL
        logZ = torch.logsumexp(lw, dim=-1)
        pi = torch.exp(lw - logZ[..., None])
        mwn = (pi * x).sum(-1)
        Pn = (pi * (x - mwn[..., None]) ** 2).sum(-1).clamp_min(1e-12)
        return mwn, Pn, logZ

    def run_filter(self, dx, push, mv0, Pvv0, mw0, Pww0, burn: int = 0, action: bool = True):
        """Gaussian filter over N sequences for every restart at once. dx, push: (N, L); initial states (N,).
        Likelihood terms are summed over steps with index >= burn. Returns (ll_dx, ll_act, (mw, mv, Pww, Pwv, Pvv))
        where the likelihoods and states are (R, N), the states after the last step."""
        p = self.pars()
        rho, c, d1, d2, sp, r = p["rho"], p["c"], p["d1"], p["d2"], p["sp"], p["r"]
        R = rho.shape[0]
        N, L = dx.shape
        use_act = action and self.mode != "exo"
        ones = torch.ones(R, N, dtype=D)
        mw, Pww = mw0 * ones, Pww0 * ones
        mv, Pvv = mv0 * ones, Pvv0 * ones
        Pwv = torch.zeros(R, N, dtype=D)
        ll_dx = torch.zeros(R, N, dtype=D)
        ll_act = torch.zeros(R, N, dtype=D)
        for t in range(L):
            keep = t >= burn
            a = push[:, t]
            given = a > 0
            # predict w
            mw = rho * mw
            Pww = rho * rho * Pww + (1.0 - rho * rho)
            Pwv = rho * Pwv
            # action update (joint and crude only); propagate the change to v through the regression slope
            if use_act:
                mwn, Pn, logZ = self._action_update(mw, Pww, a, given, p)
                beta = Pwv / Pww
                mv = mv + beta * (mwn - mw)
                Pvv = Pvv + beta * beta * (Pn - Pww)
                Pwv = beta * Pn
                mw, Pww = mwn, Pn
                if keep:
                    ll_act = ll_act + logZ
            # predict v, drag linearised at the current mean
            am = mv.abs()
            fm = d1 * mv + d2 * mv * am
            k = d1 + 2.0 * d2 * am
            mv_new = mv + DT * (self.g(a) + p["bias"] + c * mw - fm)
            Fv = 1.0 - DT * k
            Fw = DT * c
            Pvv_new = Fv * Fv * Pvv + 2.0 * Fv * Fw * Pwv + Fw * Fw * Pww + (DT * sp) ** 2
            Pwv_new = Fv * Pwv + Fw * Pww
            mv, Pvv, Pwv = mv_new, Pvv_new, Pwv_new
            # observe dx
            S = DT * DT * Pvv + r * r
            innov = dx[:, t] - DT * mv
            if keep:
                ll_dx = ll_dx - 0.5 * (LOG2PI + torch.log(S) + innov * innov / S)
            Kw = DT * Pwv / S
            Kv = DT * Pvv / S
            Pww_n = Pww - Kw * DT * Pwv
            Pwv_n = Pwv - Kw * DT * Pvv
            Pvv_n = Pvv - Kv * DT * Pvv
            mw = mw + Kw * innov
            mv = mv + Kv * innov
            Pww, Pwv, Pvv = Pww_n, Pwv_n, Pvv_n
        return ll_dx, ll_act, (mw, mv, Pww, Pwv, Pvv)

    # ------------------------------------------------------------------ fit
    def fit(self, w, n_iter: int = N_ITER, lr: float = LR, restarts=RESTARTS):
        """Maximise the total log-likelihood of the windows of history (indices below ORIGIN) for each restart.
        The restart with the best final training likelihood is kept in this module."""
        dx_all = torch.tensor(np.asarray(w.dx[:, :ORIGIN]), dtype=D)
        pu_all = torch.tensor(np.asarray(w.push[:, :ORIGIN]), dtype=D)
        nW = ORIGIN // WIN
        assert nW * WIN == ORIGIN
        dxw = dx_all.reshape(CARTS, nW, WIN).reshape(-1, WIN)
        puw = pu_all.reshape(CARTS, nW, WIN).reshape(-1, WIN)
        prev = torch.zeros(CARTS, nW, dtype=D)
        for s in range(1, nW):
            prev[:, s] = dx_all[:, s * WIN - 1] / DT   # velocity implied by the step before the window
        mv0 = prev.reshape(-1)
        start = torch.arange(nW).repeat(CARTS)
        Pvv0 = torch.where(start == 0, torch.tensor(1e-6, dtype=D), torch.tensor(0.1, dtype=D))
        mw0 = torch.zeros_like(mv0)
        Pww0 = torch.ones_like(mv0)
        count = dxw.shape[0] * (WIN - BURN)

        m = StateSpace(mode=self.mode, inits=list(restarts)).double()
        R = len(restarts)
        opt = torch.optim.Adam(m.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iter, eta_min=lr * 0.01)
        trace = []
        for it in range(n_iter):
            opt.zero_grad()
            ll_dx, ll_act, _ = m.run_filter(dxw, puw, mv0, Pvv0, mw0, Pww0, burn=BURN)
            ll = (ll_dx + ll_act).sum(1)                       # (R,)
            (-(ll / count)).sum().backward()
            opt.step()
            sched.step()
            if it % 20 == 0 or it == n_iter - 1:
                trace.append((it, [float(v) for v in ll.detach()]))
        with torch.no_grad():
            ll_dx, ll_act, _ = m.run_filter(dxw, puw, mv0, Pvv0, mw0, Pww0, burn=BURN)
            final = (ll_dx + ll_act).sum(1)
        best = int(torch.argmax(final))
        for name, p in m.named_parameters():
            self._parameters[name] = nn.Parameter(p.detach()[best:best + 1].clone())
        best_trace = [(it, v[best]) for it, v in trace]
        tr = [v for _, v in best_trace]
        last = tr[-max(2, len(tr) // 10):]
        self.report = dict(
            mode=self.mode,
            ll_train=float(final[best]),
            ll_per_obs=float(final[best]) / count,
            restarts=[dict(slope=float(restarts[i].get("slope", 0.0)), ll=float(final[i])) for i in range(R)],
            best_restart=best,
            ll_trace=best_trace,
            ll_last_decile_change=float(last[-1] - last[0]),
            params=self.params_dict(0),
        )
        return self

    # ------------------------------------------------------------------ predict
    def predict(self, w, push) -> np.ndarray:
        """Filter the history of every cart, then roll the mean forward under the push plan. Returns DT * v mean
        over the horizon, shape (CARTS, HORIZON). The push plan is read only from ORIGIN on."""
        assert self.r_rho.shape[0] == 1
        with torch.no_grad():
            dx = torch.tensor(np.asarray(w.dx[:, :ORIGIN]), dtype=D)
            pu = torch.tensor(np.asarray(w.push[:, :ORIGIN]), dtype=D)
            z = torch.zeros(dx.shape[0], dtype=D)
            o = torch.ones(dx.shape[0], dtype=D)
            _, _, (mw, mv, _, _, _) = self.run_filter(dx, pu, z, torch.full_like(z, 1e-8), z, o, burn=ORIGIN)
            plan = torch.tensor(np.asarray(push[:, ORIGIN:ORIGIN + HORIZON]), dtype=D)
            p = self.pars()
            outs = []
            for j in range(HORIZON):
                mw = p["rho"] * mw
                am = mv.abs()
                fm = p["d1"] * mv + p["d2"] * mv * am
                mv = mv + DT * (self.g(plan[:, j]) + p["bias"] + p["c"] * mw - fm)
                outs.append(DT * mv)
        return torch.stack(outs, -1)[0].numpy()
