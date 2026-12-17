"""Finite-sample and asymptotic one-sided upper confidence bounds for the mean of i.i.d. bounded variables in [lo, hi]."""
import numpy as np
from math import log, sqrt


def ucb_clt(g, delta=0.05):
    from scipy.stats import norm
    g = np.asarray(g, float)
    return float(g.mean() + norm.ppf(1 - delta) * g.std(ddof=1) / sqrt(len(g)))


def ucb_boot(g, delta=0.05, B=2000, seed=0):
    g = np.asarray(g, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (B, len(g)))
    return float(np.quantile(g[idx].mean(1), 1 - delta))


def ucb_hoeffding(g, lo, hi, delta=0.05):
    g = np.asarray(g, float)
    return float(g.mean() + (hi - lo) * sqrt(log(1 / delta) / (2 * len(g))))


def ucb_eb(g, lo, hi, delta=0.05):
    """Maurer & Pontil (2009) Thm 4, one-sided: E X <= mean + sqrt(2 V ln(2/delta)/n) + 7 R ln(2/delta) / (3 (n-1))."""
    g = np.asarray(g, float)
    n, R = len(g), hi - lo
    x = (g - lo) / R
    V = x.var(ddof=1)
    u = x.mean() + sqrt(2 * V * log(2 / delta) / n) + 7 * log(2 / delta) / (3 * (n - 1))
    return float(lo + R * min(u, 1.0))


def _logcap(x, m, delta, c):
    """max_t log K_t(m), K_t(m) = prod (1 + lambda_i (m - x_i)), predictable plug-in lambda (Waudby-Smith & Ramdas 2023, fixed n)."""
    n = len(x)
    t = np.arange(1, n + 1)
    mu = (0.5 + np.concatenate([[0.0], np.cumsum(x)[:-1]])) / t              # mu_{t-1} hat with prior 1/2
    dev = (x - (0.5 + np.cumsum(x)) / (t + 1)) ** 2
    sig2 = (0.25 + np.concatenate([[0.0], np.cumsum(dev)[:-1]])) / t
    lam = np.sqrt(2 * log(1 / delta) / (n * sig2))
    lam = np.minimum(lam, c / max(1 - m, 1e-12))
    lc = np.cumsum(np.log1p(lam * (m - x)))
    return lc.max()


def ucb_bet(g, lo, hi, delta=0.05, c=0.5, seed=0, tol=1e-6):
    """One-sided-capital betting upper bound (predictable plug-in betting, Waudby-Smith & Ramdas 2024), data in a fixed
    random order. The capital is the one-sided capital prod (1 + lambda_i (m - x_i)), not the two-sided "hedged" capital of
    that paper (renamed after PROOF_REVIEW.md section 3.12; the computation is unchanged).
    Valid: P(E g > UCB) <= delta for i.i.d. g with g <= hi almost surely (Ville's inequality; the capital is nondecreasing in
    m). The lower clip at lo is conservative."""
    g = np.asarray(g, float)
    R = hi - lo
    x = np.clip((g - lo) / R, 0.0, 1.0)
    x = x[np.random.default_rng(seed).permutation(len(x))]
    thr = log(1 / delta)
    a, b = float(x.mean()), 1.0
    if _logcap(x, b - 1e-9, delta, c) < thr:
        return float(hi)
    while b - a > tol:
        m = (a + b) / 2
        if _logcap(x, m, delta, c) >= thr:
            b = m
        else:
            a = m
    return float(lo + R * b)


ALL = dict(CLT=lambda g, lo, hi, d: ucb_clt(g, d), BOOT=lambda g, lo, hi, d: ucb_boot(g, d),
           HOEF=ucb_hoeffding, EB=ucb_eb, BET=ucb_bet)
