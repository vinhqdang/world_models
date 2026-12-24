"""How much of the individual effect of insulin-delivery mode is stable in AIDE T1D?

Usage: python aide_reliability.py "<Data Tables dir>"   (JAEB public dataset; not stored here)
Exploratory. Three randomised 12-week periods (HCL, PLGS, SAP); outcomes are weeks 5-12.

A. Block reliability: weeks 5-8 vs 9-12 of the same period. Same-period halves share the
   period, so this is an optimistic upper value, not a repeat of the treatment.
B. Repeat-based estimate: people who used HCL again in the extension give a second HCL period.
   Var(HCL_ext - HCL) = 2 * noise;  Var(HCL - SAP) = 2 * noise + individual effect.
   rho = 1 - Var(HCL_ext - HCL) / Var(HCL - SAP).
   Assumes equal period noise in all modes; HCL in the extension was chosen, not randomised.
All contrasts are adjusted for period (and extension) mean shifts by least squares.
"""
import csv, sys
import numpy as np

D = sys.argv[1]
rd = lambda f: list(csv.DictReader(open(f"{D}/{f}", encoding="latin1"), delimiter="|"))
num = lambda s: float(s.strip("%")) if s.strip("%. ") else np.nan
LOG = "log time below 70"  # log(x + 0.5): checks whether a floor effect drives the raw result
METRICS = {"gluMean": "mean glucose", "gluInRange": "time in range", "gluBelow70": "time below 70", "log": LOG, "gluSD": "glucose SD"}
T = ("HCL", "PLGS", "SAP")
g = [r for r in rd("gluIndices.txt") if r["timeOfDay"].startswith("1.24")]
x = [r for r in rd("gluIndicesExt.txt") if r["timeOfDay"].startswith("1.24") and r["extSystemActual"].endswith("Control-IQ")]
for r in g + x:
    r["log"] = str(np.log(num(r["gluBelow70"]) + 0.5))
rng = np.random.default_rng(1)


def resid(y, X):
    ok = np.isfinite(y)
    r = np.full(len(y), np.nan)
    r[ok] = y[ok] - X[ok] @ np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
    return r, ok.sum() - np.linalg.matrix_rank(X[ok])


def table(m, weeks):
    return {(r["PtID"], r["treatment"]): (num(r[m]), int(r["period"])) for r in g if r["weeks"] == weeks}


def contrast(tab, ids, a, b):
    y = np.array([tab[i, a][0] - tab[i, b][0] for i in ids])
    X = np.array([[1.0] + [(tab[i, a][1] == k) - (tab[i, b][1] == k) for k in (2, 3)] for i in ids])
    return y, X


def ci(f, n, B=2000):
    v = [f(rng.integers(0, n, n)) for _ in range(B)]
    return np.nanpercentile(v, [2.5, 97.5])


for m, name in METRICS.items():
    print(f"\n== {name}")
    full = table(m, "Weeks 5-12")
    blocks = [table(m, w) for w in ("Weeks 5-6", "Weeks 7-8", "Weeks 9-10", "Weeks 11-12")]
    for a, b in (("HCL", "SAP"), ("PLGS", "SAP"), ("HCL", "PLGS")):
        ids = sorted({i for i, _ in full if all((i, t) in tb for tb in blocks for t in (a, b))})
        h = [np.mean([contrast(tb, ids, a, b)[0] for tb in blocks[k:k + 2]], 0) for k in (0, 2)]
        X = contrast(full, ids, a, b)[1]

        def blk(ix):
            r1, r2 = resid(h[0][ix], X[ix])[0], resid(h[1][ix], X[ix])[0]
            r = np.corrcoef(r1, r2)[0, 1]
            return 2 * r / (1 + r)  # full-period reliability from two halves
        lo, hi = ci(blk, len(ids))
        print(f"A {a}-{b}: n={len(ids)} mean effect {np.mean(contrast(full, ids, a, b)[0]):.2f}; "
              f"same-period reliability {blk(np.arange(len(ids))):.2f} [{lo:.2f}, {hi:.2f}]")
    ext = {r["PtID"]: num(r[m]) for r in x}
    for b in ("SAP", "PLGS"):
        ids = sorted(i for i in ext if (i, "HCL") in full and (i, b) in full)
        y, X = contrast(full, ids, "HCL", b)
        ye = np.array([ext[i] - full[i, "HCL"][0] for i in ids])
        Xe = np.array([[1.0] + [full[i, "HCL"][1] == k for k in (2, 3)] for i in ids], float)

        def rep(ix, parts=False):
            r, d = resid(y[ix], X[ix]); q, e = resid(ye[ix], Xe[ix])
            vc, vn = np.nansum(r**2) / d, np.nansum(q**2) / e
            return (vc, vn) if parts else 1 - vn / vc
        lo, hi = ci(rep, len(ids)); vc, vn = rep(np.arange(len(ids)), True)
        print(f"B HCL-{b}: n={len(ids)} SD of contrast {vc**.5:.2f}, SD of HCL repeat difference {vn**.5:.2f}, "
              f"rho {1 - vn / vc:.2f} [{lo:.2f}, {hi:.2f}]")

print("\nWithin-period spread of 2-week blocks (SD), by mode: unequal values break the equal-noise assumption in B")
for m, name in METRICS.items():
    out = []
    for t in T:
        d = {}
        for r in g:
            if r["treatment"] == t and r["weeks"] != "Weeks 5-12":
                d.setdefault(r["PtID"], []).append(num(r[m]))
        out.append(f"{t} {np.sqrt(np.nanmean([np.nanvar(v, ddof=1) for v in d.values() if np.isfinite(v).sum() > 1])):.2f}")
    print(f"  {name}: " + ", ".join(out))
