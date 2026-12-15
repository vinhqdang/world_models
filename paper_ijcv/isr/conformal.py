"""Conformal and interval-statistics utilities (DESIGN.md 3.3, 7)."""
import numpy as np


def conformal_quantile(x, alpha):
    """Order-statistic quantile Q_alpha(x_1..x_n) = x_(ceil((n+1)(1-alpha))); +inf if the index exceeds n."""
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = x.size
    k = int(np.ceil((n + 1) * (1 - alpha) - 1e-12))
    if n == 0 or k > n:
        return np.inf
    return float(x[k - 1])


def weighted_conformal_quantile(x, w, w_test, alpha):
    """Weighted split-conformal quantile (Tibshirani et al. 2019): smallest x_i with cumulative normalised weight
    >= 1 - alpha, the test point carrying weight w_test at +inf."""
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    o = np.argsort(x)
    x, w = x[o], w[o]
    p = w / (w.sum() + w_test)
    c = np.cumsum(p)
    k = np.searchsorted(c, 1 - alpha - 1e-12)
    return float(x[k]) if k < x.size else np.inf


def wilson(k, n, z=1.959964):
    """Wilson score interval (lower, upper) for k successes in n trials."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def interval_score(y, lo, hi, alpha=0.1):
    """Winkler interval score IS_alpha = W + (2/alpha) dist(y, [lo, hi])."""
    y, lo, hi = map(np.asarray, (y, lo, hi))
    dist = np.maximum(lo - y, 0) + np.maximum(y - hi, 0)
    return (hi - lo) + (2 / alpha) * dist
