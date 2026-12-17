"""W1 worlds and bases (PREREG_v4_2.md section 3). NL1, NL2, NL3, NL3b are copied unchanged from w1_nonlinear.py (prereg_w1 and
its amendment); NL4 is the PREREG_v4 definition. Bases: 1-D actions lin, poly2, poly3, poly4, rff6 (as w1_nonlinear.py);
2-D actions (NL3b, NL4) lin2, poly2_2d (total degree 2), poly3_2d (total degree 3), rff6_2d (1 + sqrt2 cos(W x + c), 6 features)."""
import numpy as np

d = 2
R_DIM = 3
NOISE = 0.02 * np.eye(d)
TWO_D = ("NL3b", "NL4")
_wr = np.random.default_rng(777)                                   # world constants (fixed across seeds), as w1_nonlinear.py
W2 = dict(w=_wr.normal(0, 2, 6), c=_wr.uniform(0, 2 * np.pi, 6), B=_wr.standard_normal((6, 2, 3)) / np.sqrt(6))
B3 = _wr.standard_normal((3, 2, 3)) / np.sqrt(3) * np.array([1.0, 0.8, 0.6])[:, None, None]
TSD = np.sqrt(np.mean(np.tanh(np.random.default_rng(5).standard_normal(10 ** 6)) ** 2))
RFFW = np.random.default_rng(99).normal(0, 1.0, 6)
RFFC = np.random.default_rng(98).uniform(0, 2 * np.pi, 6)
RFFW2 = np.random.default_rng(97).normal(0, 1.0, (6, 2))
RFFC2 = np.random.default_rng(96).uniform(0, 2 * np.pi, 6)


def rot(t):
    c, s = np.cos(t), np.sin(t)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def g_fn(world, a, xi):
    """a (n,) or (n, 2), xi (n, 3) -> (n, 2)"""
    if world == "NL1":
        D = np.stack([1 + 0.5 * np.sin(np.pi * a), 1 - 0.3 * a], -1)
        out = np.einsum("nij,nj->ni", rot(1.2 * np.tanh(2 * a)), D * xi[:, :2])
        out[:, 0] += 0.5 * a ** 2 * xi[:, 2]
        return out
    if world == "NL2":
        F = np.cos(a[:, None] * W2["w"][None] + W2["c"][None])
        return np.einsum("nm,mdr,nr->nd", F, W2["B"], xi)
    if world == "NL3":
        t = np.tanh(xi) / TSD
        P = np.stack([np.ones_like(a), a, a ** 2], -1)
        out = np.einsum("ns,sdr,nr->nd", P, B3, t)
        out[:, 0] += a * xi[:, 0] * xi[:, 1]
        return out
    if world == "NL3b":
        t = np.tanh(xi) / TSD
        P = np.c_[np.ones(len(a)), a]
        out = np.einsum("ns,sdr,nr->nd", P, B3, t)
        out[:, 0] += a[:, 0] * xi[:, 0] * xi[:, 1]
        return out
    if world == "NL4":
        x1, x2 = a[:, 0], a[:, 1]
        v = np.einsum("nij,nj->ni", rot(0.8 * x1 * x2), xi[:, :2])
        out = np.stack([(1 + 0.6 * np.tanh(2 * x1)) * v[:, 0], (1 - 0.4 * np.tanh(2 * x2)) * v[:, 1]], -1)
        out[:, 0] += 0.5 * x2 * (xi[:, 2] ** 2 - 1)
        return out
    raise KeyError(world)


def _poly2d(a, deg):
    a = np.atleast_2d(a)
    cols = [np.ones(len(a))]
    for t in range(1, deg + 1):
        for i in range(t + 1):
            cols.append(a[:, 0] ** (t - i) * a[:, 1] ** i)
    return np.stack(cols, 1)


BASES_1D = {"lin": lambda a: np.stack([np.ones_like(a), a], -1),
            "poly2": lambda a: np.stack([a ** k for k in range(3)], -1),
            "poly3": lambda a: np.stack([a ** k for k in range(4)], -1),
            "poly4": lambda a: np.stack([a ** k for k in range(5)], -1),
            "rff6": lambda a: np.c_[np.ones(len(np.atleast_1d(a))), np.sqrt(2) * np.cos(np.atleast_1d(a)[:, None] * RFFW + RFFC)]}
BASES_2D = {"lin2": lambda a: np.c_[np.ones(len(a)), a],
            "poly2_2d": lambda a: _poly2d(a, 2),
            "poly3_2d": lambda a: _poly2d(a, 3),
            "rff6_2d": lambda a: np.c_[np.ones(len(a)), np.sqrt(2) * np.cos(a @ RFFW2.T + RFFC2)]}
WORLD_BASES = {"NL1": BASES_1D, "NL2": BASES_1D, "NL3": BASES_1D, "NL3b": {"lin2": BASES_2D["lin2"]}, "NL4": BASES_2D}
LIN = {"NL1": "lin", "NL2": "lin", "NL3": "lin", "NL3b": "lin2", "NL4": "lin2"}


def draw_actions(world, n, rng):
    return rng.uniform(-1, 1, (n, 2)) if world in TWO_D else rng.uniform(-1, 1, n)


def sample(world, n, rng):
    a = draw_actions(world, n, rng)
    rho = g_fn(world, a, rng.standard_normal((n, R_DIM))) + rng.multivariate_normal(np.zeros(d), NOISE, n)
    return a, rho


def truth_pair(world, a0, a1, xs):
    n = len(xs)
    g0 = g_fn(world, np.broadcast_to(a0, (n,) + np.shape(a0)).copy(), xs)
    g1 = g_fn(world, np.broadcast_to(a1, (n,) + np.shape(a1)).copy(), xs)
    return g1.T @ g0 / n, g1.T @ g1 / n, g0.T @ g0 / n + NOISE        # K, C, M


def risk(L, K, C, M):
    return float(np.trace(C) - 2 * np.trace(L @ K.T) + np.trace(L @ M @ L.T))
