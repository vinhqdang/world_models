"""TRU: cluster-bootstrap test of the A2 excess tr U on G2F (PREREG_v4_4.md section 4.4).
The rule is out_v44_prefreeze/TRU_RULE_v44.txt, committed and pushed alone (commit 7986111) BEFORE this file was written.

One fold function (`tru_fold`) and one study function (`tru_test`) are used by the confirmatory runner (real G2F data,
after the freeze) and by the pre-freeze synthetic check (`w44_tru_synth.py`, synthetic data only).

usage (confirmatory, after the freeze):  python3 -I w44_tru.py --pair {1,2} --idx K            K = 0..24
       (smoke, synthetic data only):     python3 -I w44_tru.py --smoke --idx K [--scenario A|B|C] [--pairs 50]
Writes strengthen/out_v44/tru/p<pair>_cf_<K>.json (smoke: out_v44_smoke/tru[_B|_C]/). In confirmatory mode an existing
output file is a refusal (exit 2), never a silent skip. Prints status and timing only.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import genkd as GK  # noqa: E402
import g2f_core as C  # noqa: E402
import w43_kncov as K  # noqa: E402

d = 2
DELTA = 0.03                 # rule section 3 (decide_v4_4.TRU_DELTA holds the same constant; tested equal)
ZQ = 1.645                   # one-sided 95 %
NBOOT = 1999
BOOT_SEED = 4321
NFOLDS = 25


# ---------------------------------------------------------------------------------------------- one fold (rule section 2)
def _kappa_prep(F):
    """s_h,g of rule section 2 on the fold's training plots: (hybrid index map, s (H, G, 2), A_h = sum_g ||s_h,g||^2, factor)."""
    trn = F.trn
    y = trn[["y0", "y1"]].values
    hc, hy = pd.factorize(trn.Hybrid)
    gc, gl = pd.factorize(trn["loc"].astype(str))
    H, G = len(hy), len(gl)
    n_h = np.bincount(hc, minlength=H).astype(float)
    ybar = np.zeros((H, 2))
    np.add.at(ybar, hc, y)
    ybar /= n_h[:, None]
    S = np.zeros((H, G, 2))
    np.add.at(S, (hc, gc), y - ybar[hc])
    s = S / n_h[:, None, None]
    return {h: i for i, h in enumerate(hy)}, s, np.einsum("hgk,hgk->h", s, s), G / (G - 1)


def tru_fold(df, envs, idx, npairs=C.PAIRS_PER_ENV):
    t0 = time.time()
    test = C.cf_test_envs(envs, idx) & set(df.Env.unique())
    F = C.Fold(df, test, with_hh=False, with_oracle=False, with_ec=False, light=True, seed=idx)
    M, info = K.kn_model(F)
    Gc, _ = M.centre()                                      # tau-centre (does not depend on eta_n)
    hmap, s, A, fac = _kappa_prep(F)
    em = df.groupby("Env").agg(loc=("loc", "first"), year=("year", "first"))
    rng = np.random.default_rng(C.PAIR_SEED0 + idx)
    trN = float(np.trace(F.N_rep))
    I2 = np.eye(d)
    cells = {}
    n_missing = 0
    for e in sorted(test):
        key = f"{em.loc[e, 'loc']}|{em.loc[e, 'year']}"
        acc = cells.setdefault(key, dict(n=0, e=0.0, e_raw=0.0, kappa=0.0, blind=0.0))
        for p in C.sample_pairs(F, e, rng, npairs):
            u, v = np.array([1.0, p["ma"]]), np.array([1.0, p["mb"]])
            ia, ib = hmap.get(p["a"]), hmap.get(p["b"])
            if ia is None or ib is None:                       # cannot happen after the hybrid filter; counted
                n_missing += 1
                continue
            kap = fac * float(A[ia] + A[ib] - 2.0 * np.sum(s[ia] * s[ib]))
            loss = float(np.sum((p["rho_b"] - p["rho_a"]) ** 2))
            pi = float(np.sum(GK.GenKD.Q_of(I2, u, v, d) * Gc)) + trN + trN / p["nb"]
            lb = float(np.sum(p["rho_b"] ** 2))
            pib = float(np.sum(GK.GenKD.Q_of(np.zeros((d, d)), u, v, d) * Gc)) + trN / p["nb"]
            acc["n"] += 1
            acc["e"] += (loss - pi - kap) / 2
            acc["e_raw"] += (loss - pi) / 2
            acc["kappa"] += kap
            acc["blind"] += lb - pib
    cells = {k: v for k, v in cells.items() if v["n"] > 0}
    P = sum(v["n"] for v in cells.values())
    return dict(idx=idx, n_test_env=len(test), n_pairs=P, n_missing=n_missing, cells=cells,
                fold_mean_e=sum(v["e"] for v in cells.values()) / P, model=info, N_rep=F.N_rep.tolist(),
                solver=dict(GK.STATS), seconds=time.time() - t0)


# ---------------------------------------------------------------------------------------------- test (rule section 3)
def _boot(Se, Nn, mult_g, mult_y):
    """T* for each resample: weights w = m_g (location bootstrap; mult_y = None) or m_g m_y (two-way)."""
    if mult_y is None:
        num = mult_g @ Se.sum(1)
        den = mult_g @ Nn.sum(1)
    else:
        num = np.einsum("bg,gy,by->b", mult_g, Se, mult_y)
        den = np.einsum("bg,gy,by->b", mult_g, Nn, mult_y)
    return num, den


def _resample(rng, n, B):
    return rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(float)


def tru_test(folds, delta=DELTA, z=ZQ, nboot=NBOOT, seed=BOOT_SEED, field="e"):
    """Statistic, cluster-bootstrap se = max(se_2w, se_loc) and TRU_reject of rule section 3 from the fold records."""
    if len(folds) != NFOLDS:
        raise ValueError(f"expected {NFOLDS} TRU folds, got {len(folds)}")
    agg = {}
    for f in folds:
        for k, v in f["cells"].items():
            a = agg.setdefault(k, dict(n=0, val=0.0))
            a["n"] += v["n"]
            a["val"] += v[field]
    locs = sorted({k.split("|")[0] for k in agg})
    yrs = sorted({k.split("|")[1] for k in agg})
    li, yi = {x: i for i, x in enumerate(locs)}, {x: i for i, x in enumerate(yrs)}
    Se, Nn = np.zeros((len(locs), len(yrs))), np.zeros((len(locs), len(yrs)))
    for k, a in agg.items():
        g, y = k.split("|")
        Se[li[g], yi[y]] += a["val"]
        Nn[li[g], yi[y]] += a["n"]
    T = float(Se.sum() / Nn.sum())
    rng = np.random.default_rng(seed)
    out = {}
    for scheme in ("loc", "2w"):
        vals = []
        while len(vals) < nboot:
            mg = _resample(rng, len(locs), nboot - len(vals))
            my = _resample(rng, len(yrs), nboot - len(vals)) if scheme == "2w" else None
            num, den = _boot(Se, Nn, mg, my)
            ok = den > 0                                       # a resample with zero total weight is redrawn
            vals += list(num[ok] / den[ok])
        out[scheme] = float(np.std(vals, ddof=1))
    se = max(out["loc"], out["2w"])
    return dict(T=T, se_loc=out["loc"], se_2w=out["2w"], se=se, lower95_1s=T - z * se, ci95=[T - 1.96 * se, T + 1.96 * se],
                TRU_reject=bool(T - z * se > delta), n_pairs=int(Nn.sum()), n_loc=len(locs), n_year=len(yrs))


def study_report(folds):
    """Criterion (field e) plus the reported quantities of rule section 3."""
    res = tru_test(folds)
    P = sum(f["n_pairs"] for f in folds)
    res["reported"] = dict(
        T_uncorrected=tru_test(folds, field="e_raw")["T"],
        mean_kappa=sum(v["kappa"] for f in folds for v in f["cells"].values()) / P,
        blind_control=dict((k, v) for k, v in tru_test(folds, field="blind").items() if k in ("T", "se_loc", "se_2w", "se")),
        fold_mean_e=[f["fold_mean_e"] for f in folds])
    return res


# ---------------------------------------------------------------------------------------------- CLI
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", type=int, default=1)
    ap.add_argument("--idx", type=int, default=0)
    ap.add_argument("--pairs", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--scenario", default="A")
    ap.add_argument("--out", default="/home/user/world_models/strengthen/out_v44/tru")
    a = ap.parse_args()
    if a.smoke:
        a.out = a.out.replace("out_v44", "out_v44_smoke") + ("" if a.scenario == "A" else f"_{a.scenario}")
        df = K.synthetic_g2f(99, a.scenario)
        envs = np.array(sorted(df.Env.unique()))
        npairs = a.pairs or 50
    else:
        df = C.load(a.pair)
        envs = C.all_envs()
        npairs = a.pairs or C.PAIRS_PER_ENV
    os.makedirs(a.out, exist_ok=True)
    tag = f"p{a.pair}_cf_{a.idx:02d}"
    path = f"{a.out}/{tag}.json"
    if os.path.exists(path):
        if not a.smoke:
            print("REFUSED:", path, "exists (confirmatory outputs are never reused)", flush=True)
            sys.exit(2)
        os.remove(path)
    res = tru_fold(df, envs, a.idx, npairs)
    res.update(pair=a.pair, smoke=a.smoke, scenario=a.scenario if a.smoke else None, pairs_per_env=npairs)
    json.dump(res, open(path + ".tmp", "w"), default=float)
    os.replace(path + ".tmp", path)
    print(tag, "done", f"{res['seconds']:.0f}s", f"pairs={res['n_pairs']}", flush=True)
