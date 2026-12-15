"""Evaluation: per-cell statistics, structure metrics, criteria P1-P4/S, controls, gates, kill conditions K1-K3 and the
section 8.5 outcome table, all computed mechanically from stored predictions (DESIGN.md 7, 8)."""
import numpy as np
from . import config as C, priors
from .conformal import wilson, interval_score

STRATA = {"C1": 1, "C0": 0, "late": -1}
PI_SET = ["B2", "B3MCD", "B3het", "B4a", "B4b", "B4d", "B5b", "B5d", "B9"]            # P4 / K1 set, -pi variants
FLAT_SET = [("B2", "U"), ("B3MCD", "U"), ("B3het", "U"), ("B4a", "U"), ("B4b", "U"), ("B4d", "U"), ("B5b", "U"),
            ("B5d", "U"), ("B6U", "U"), ("B6O", "U"), ("B7", "oracle"), ("B9", "U")]
MIN_N = 300


def cell_stats(y, lo, hi, mask):
    n = int(mask.sum())
    if n == 0:
        return dict(n=0)
    cov_hit = (y[mask] >= lo[mask]) & (y[mask] <= hi[mask])
    k = int(cov_hit.sum())
    lb, ub = wilson(k, n)
    w = hi[mask] - lo[mask]
    return dict(n=n, k=k, cov=k / n, lb=lb, ub=ub, med_w=float(np.median(w)), mean_w=float(np.mean(w)),
                mean_is=float(np.mean(interval_score(y[mask], lo[mask], hi[mask], C.ALPHA))))


class Evaluator:
    """Holds test-set metadata and answers cell queries with the n >= 300 rule (pooled P0 u P3 otherwise, logged)."""

    def __init__(self, meta, preds, y_scale):
        self.meta, self.preds, self.Ys = meta, preds, y_scale   # meta[prior] = dict(y, stratum, flag, theta)
        self.pool_log = []

    def get(self, key, prior):
        return self.preds[key + (prior,)]

    def stat(self, key, prior, stratum, allow_pool=True):
        m = self.meta[prior]
        lo, hi = self.get(key, prior)
        mask = m["stratum"] == STRATA[stratum]
        if mask.sum() >= MIN_N or not allow_pool:
            return cell_stats(m["y"], lo, hi, mask)
        # pooled P0 u P3 for that stratum
        ys, los, his, ms = [], [], [], []
        for p in ("P0", "P3"):
            ys.append(self.meta[p]["y"]); a, b = self.get(key, p); los.append(a); his.append(b)
            ms.append(self.meta[p]["stratum"] == STRATA[stratum])
        self.pool_log.append((key, prior, stratum, int(mask.sum())))
        return cell_stats(np.concatenate(ys), np.concatenate(los), np.concatenate(his), np.concatenate(ms))


def widths(ev, key, prior, stratum):
    m = ev.meta[prior]
    lo, hi = ev.get(key, prior)
    mask = m["stratum"] == STRATA[stratum]
    return (hi - lo)[mask], mask


# ------------------------------------------------------------------ structure (7.4)
def structure_metrics(theta_lib, I_mask, theta_true, F, stratum, nmov, r3, sigma_ratio=1e-3):
    """Per P0 context metrics on C0 contexts with a 1-D Fisher null space.
    theta_lib (S,2) true theta of library members; I_mask (N,S); theta_true (N,2); F (N,2,2) Fisher (unit coords);
    r3 = (u (m,2), offs) R3 sets for contexts 0..len(offs)-2. Returns dict of arrays (nan where not eligible)."""
    N = len(theta_true)
    ul = priors.to_unit(theta_lib[:, 0], theta_lib[:, 1])
    u0 = priors.to_unit(theta_true[:, 0], theta_true[:, 1])
    ang = np.full(N, np.nan); rec = np.full(N, np.nan); elig = np.zeros(N, bool)
    u3, offs = r3
    for i in range(min(N, len(offs) - 1)):
        w, V = np.linalg.eigh(F[i])
        if not (stratum[i] == 0 and nmov[i] >= 3 and w[0] / max(w[1], 1e-300) < sigma_ratio):
            continue
        elig[i] = True
        nvec = V[:, 0]
        pts = ul[I_mask[i]]
        if len(pts) >= 5:
            c = pts - pts.mean(0)
            _, _, vt = np.linalg.svd(c, full_matrices=False)
            ang[i] = np.degrees(np.arccos(min(1.0, abs(float(vt[0] @ nvec)))))
        t_r3 = (u3[offs[i]:offs[i + 1]] - u0[i]) @ nvec
        bins_r3 = np.unique(np.floor(t_r3 / 0.05).astype(int))
        bins_isr = np.unique(np.floor(((pts - u0[i]) @ nvec) / 0.05).astype(int)) if len(pts) else np.array([], int)
        rec[i] = np.isin(bins_r3, bins_isr).mean()
    return dict(angle=ang, recovery=rec, eligible=elig)


# ------------------------------------------------------------------ criteria
def p_criteria(ev, isr_key, r2_key, Ys):
    """P1-P3 for one ISR key (seed-specific). Returns dict with values and pass flags."""
    out = {}
    cells = {}
    for p in ("P0", "P1"):
        for s in ("C1", "C0"):
            cells[(s, p)] = ev.stat(isr_key, p, s)
    out["P1_cells"] = {f"{s}|{p}": c for (s, p), c in cells.items()}
    out["P1_pass"] = all(c["lb"] >= C.WILSON_VALID for c in cells.values())
    out["K3_fire"] = any(c["ub"] < C.WILSON_KILL for c in cells.values())
    # P2
    wI1, m1 = widths(ev, isr_key, "P0", "C1"); wR1, _ = widths(ev, r2_key, "P0", "C1")
    X = (wI1 - wR1) / Ys
    wI0, m0 = widths(ev, isr_key, "P0", "C0"); wR0, _ = widths(ev, r2_key, "P0", "C0")
    sel = wR0 >= 0.2 * Ys
    Eff = wI0[sel] / wR0[sel]
    out["medX_C1"] = float(np.median(X)); out["medEff_C0"] = float(np.median(Eff)); out["n_eff"] = int(sel.sum())
    out["P2_pass"] = bool(out["medX_C1"] <= 0.30 and out["medEff_C0"] <= 1.5)
    # P3
    dI = float(np.median(wI0) - np.median(wI1)); dR = float(np.median(wR0) - np.median(wR1))
    out["delta_isr"], out["delta_r2"] = dI, dR
    out["P3_pass"] = bool(dI >= 0.5 * dR)
    out["K2_fire"] = bool(dI < 0.25 * dR)
    return out
