"""Priors over theta = (r, mu) (DESIGN.md 6.1) and their densities w.r.t. Lebesgue measure in (log r, mu)."""
import numpy as np
from . import config as C

LR_LO, LR_HI = np.log(C.R_LO), np.log(C.R_HI)


def sample(name, n, rng):
    """Returns (r, mu)."""
    if name == "pi":
        mode = rng.random(n) < 0.9
        lr = np.where(mode, rng.normal(0, 0.1, n), rng.uniform(LR_LO, LR_HI, n))
        mu = np.where(mode, rng.normal(0.3, 0.03, n), rng.uniform(C.MU_LO, C.MU_HI, n))
    elif name == "P1":
        lo = rng.random(n) < 0.5
        lr = np.where(lo, rng.uniform(LR_LO, np.log(0.35), n), rng.uniform(np.log(2.5), LR_HI, n))
        mu = rng.uniform(C.MU_LO, C.MU_HI, n)
    elif name == "P2":
        lr = rng.uniform(LR_LO, LR_HI, n)
        mu = rng.uniform(0.05, 0.15, n)
    elif name == "U":
        lr = rng.uniform(LR_LO, LR_HI, n)
        mu = rng.uniform(C.MU_LO, C.MU_HI, n)
    else:
        raise ValueError(name)
    lr = np.clip(lr, LR_LO, LR_HI)
    mu = np.clip(mu, C.MU_LO, C.MU_HI)
    return np.exp(lr), mu


def _norm(x, m, s):
    return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))


def density(name, r, mu):
    lr = np.log(r)
    area_u = (LR_HI - LR_LO) * (C.MU_HI - C.MU_LO)
    if name == "U":
        return np.full(np.shape(r), 1.0 / area_u)
    if name == "pi":
        return 0.9 * _norm(lr, 0, 0.1) * _norm(mu, 0.3, 0.03) + 0.1 / area_u
    if name == "P1":
        len_lo, len_hi = np.log(0.35) - LR_LO, LR_HI - np.log(2.5)
        dl = np.where(lr <= np.log(0.35), 0.5 / len_lo, np.where(lr >= np.log(2.5), 0.5 / len_hi, 0.0))
        return dl / (C.MU_HI - C.MU_LO)
    raise ValueError(name)


def to_unit(r, mu):
    """Coordinates in [0,1]^2 (log scale for r)."""
    return np.stack([(np.log(r) - LR_LO) / (LR_HI - LR_LO), (mu - C.MU_LO) / (C.MU_HI - C.MU_LO)], -1)


def from_unit(u):
    return np.exp(LR_LO + u[..., 0] * (LR_HI - LR_LO)), C.MU_LO + u[..., 1] * (C.MU_HI - C.MU_LO)
