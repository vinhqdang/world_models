"""Simulation-only references (DESIGN.md 5.1): R2 = sim-ISR on a theta grid, R3 = noise-free identified set by
continuation, and the Fisher information of the state-level keypoint map (7.4, 13.16).

Operationalisations: R2 observed 'keypoints' are blob centroids of the context frames (frames with a single merged blob
contribute 2*(mean(x_A, x_B) - centroid)^2, as in bench/e1_r2_check.py); R2 scores all T=12 frames because the true
simulator starts from the known initial state; the Fisher map uses the T-2=10 frames t=2..11 and both pucks' x positions.
"""
import numpy as np
from . import config as C, priors
from .sim import simulate, survivors
from .render import blob_centroids, render

NG = 96


def grid_theta(n=NG):
    g = np.linspace(0, 1, n)
    UR, UM = np.meshgrid(g, g, indexing="ij")
    u = np.stack([UR.ravel(), UM.ravel()], -1)
    r, mu = priors.from_unit(u)
    return u, r, mu


def observed_centroids(ctx_frames):
    """ctx_frames (T,H,H) uint8 -> obs (T,2), merged (T,) bool; merged frames hold the single centroid in both columns."""
    T = ctx_frames.shape[0]
    obs = np.zeros((T, 2)); merged = np.zeros(T, bool)
    for t in range(T):
        c = blob_centroids(ctx_frames[t])
        if len(c) >= 2:
            obs[t] = [c[0], c[-1]]
        elif len(c) == 1:
            obs[t] = [c[0], c[0]]; merged[t] = True
        else:
            obs[t] = np.nan
    return obs, merged


def r2_context(ctx_frames, v, gap, qv, qgap, grid):
    """Raw squared residual of every grid member for one context (unnormalised sse), and the query readout (px) of every
    grid member. grid = (u, r, mu)."""
    u, r, mu = grid
    n = r.size
    gp, _ = simulate(np.full(n, v), np.full(n, gap), r, mu, n_frames=C.T)
    gp = gp * C.PPM
    obs, merged = observed_centroids(ctx_frames)
    sse = np.zeros(n)
    for t in range(C.T):
        if np.isnan(obs[t]).any():
            continue
        if merged[t]:
            sse += 2 * (gp[:, t, :].mean(1) - obs[t, 0]) ** 2
        else:
            sse += ((gp[:, t, :] - obs[t][None]) ** 2).sum(1)
    qp, _ = simulate(np.full(n, qv), np.full(n, qgap), r, mu, n_frames=C.Q_FRAMES)
    return sse.astype(np.float32), (qp[:, C.READOUT_FRAME, 1] * C.PPM).astype(np.float32)


def r3_set(v, gap, r0, mu0, qv, qgap, tol=0.05, n_grid=512, n_line=2000):
    """R3 by continuation. Returns (unit coords (m,2) of the set incl. the truth, readouts (m,) in px)."""
    truth, _ = simulate([v], [gap], [r0], [mu0], n_frames=C.T)
    tp = truth[0] * C.PPM
    g = np.linspace(0, 1, n_grid)
    UR, UM = np.meshgrid(g, g, indexing="ij")
    ug = np.stack([UR.ravel(), UM.ravel()], -1)
    u0 = priors.to_unit(np.array([r0]), np.array([mu0]))[0]
    lr_ = np.linspace(0, 1, n_line)
    line_r = np.stack([lr_, np.full(n_line, u0[1])], -1)      # null coordinate r, mu fixed at truth
    line_m = np.stack([np.full(n_line, u0[0]), lr_], -1)      # null coordinate mu, r fixed at truth
    cand = np.concatenate([ug, line_r, line_m, u0[None]], 0)
    rr, mm = priors.from_unit(cand)
    keep = survivors(v, gap, rr, mm, tp, tol)
    keep = np.union1d(keep, [cand.shape[0] - 1])
    uk = cand[keep]
    rk, mk = rr[keep], mm[keep]
    qp, _ = simulate(np.full(len(rk), qv), np.full(len(rk), qgap), rk, mk, n_frames=C.Q_FRAMES)
    return uk.astype(np.float32), (qp[:, C.READOUT_FRAME, 1] * C.PPM).astype(np.float32)


def fisher(v, gap, theta, sigma_c, step=1e-3):
    """Fisher information (2x2) in unit coordinates for contexts (N,), theta (N,2) true (r, mu). Returns (N,2,2)."""
    N = len(v)
    u = priors.to_unit(theta[:, 0], theta[:, 1])
    J = np.zeros((N, 2 * (C.T - 2), 2))
    for d in range(2):
        up, um = u.copy(), u.copy()
        up[:, d] += step; um[:, d] -= step
        out = []
        for uu in (up, um):
            r, mu = priors.from_unit(uu)
            p, _ = simulate(v, gap, r, mu, n_frames=C.T)
            out.append((p[:, 2:, :] * C.PPM).reshape(N, -1))
        J[:, :, d] = (out[0] - out[1]) / (2 * step)
    return np.einsum("nki,nkj->nij", J, J) / sigma_c ** 2


def measure_centroid_sd(n=400, seed=7):
    rng = np.random.default_rng(seed)
    xs = rng.uniform(0.3, 1.7, (n, 1, 1))
    fr = render(xs, rng=rng)
    err = np.array([blob_centroids(fr[i, 0])[0] - xs[i, 0, 0] * C.PPM for i in range(n)])
    return float(err.std())
