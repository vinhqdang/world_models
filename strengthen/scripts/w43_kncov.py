"""KNCOV: failable real-data validity test of the known-noise (A2) identified-risk interval (PREREG_v4_3.md section 4.3).
The rule is out_v43_prefreeze/KNCOV_RULE_v43.txt, committed and pushed (commit b4e3e71) BEFORE this file was written.

One function, `kncov_fold`, is used by the confirmatory runner (real G2F data, after the freeze) and by the pre-freeze
synthetic check (`w43_kncov_synth.py`, synthetic data only). `synthetic_g2f` is the generator of rule section 5.

usage (confirmatory, after the freeze):  python3 -I w43_kncov.py --pair {1,2} --idx K          K = 0..24
       (smoke, synthetic data only):     python3 -I w43_kncov.py --smoke --idx K [--scenario A|B|C] [--pairs 50]
Writes strengthen/out_v43/kncov/p<pair>_cf_<K>.json (smoke: out_v43_smoke/kncov[_B or _C]/); prints status and timing only.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import chi2  # noqa: E402
import genkd as GK  # noqa: E402
import g2f_core as C  # noqa: E402

d = 2
Z = 1.96                     # rule section 3 (decide_v4_3.KNCOV_Z holds the same constant; tested equal)
PASS = 20                    # of 25 folds (decide_v4_3.KNCOV_PASS)
NFOLDS = 25
RULES = ("kn_lid", "shrunk_reuse", "blind", "reuse")

# ---------------------------------------------------------------------------------------------- synthetic generator (rule 5)
GAMMA00 = np.array([[0.554, 0.167], [0.167, 0.651]])
GAMMA11 = np.array([[0.006, 0.002], [0.002, 0.035]])
N_REP = np.array([[0.320, -0.008], [-0.008, 0.113]])
U_G2F = np.array([[0.084, -0.006], [-0.006, 0.142]])
SCENARIO_U = {"A": np.zeros((2, 2)), "B": U_G2F, "C": U_G2F / 4}
SHARE = dict(loc=0.5, year=0.1, env=0.4)


def synthetic_g2f(seed, scenario="A", n_env=217, n_loc=45, n_year=8, n_hyb=900, hyb_per_env=260, single_frac=0.15):
    """G2F-shaped synthetic data of KNCOV_RULE_v43.txt section 5 (no real outcome is read)."""
    r = np.random.default_rng(seed)
    U = SCENARIO_U[scenario]
    locs = [f"L{i:02d}" for i in range(n_loc)]
    years = list(range(2014, 2014 + n_year))
    combos = r.choice(n_loc * n_year, n_env, replace=False)
    m = r.normal(0, 1, n_hyb)
    m = (m - m.mean()) / m.std()
    tester = np.where(r.uniform(size=n_hyb) < 0.2, "LH195", "PHZ51")
    base = r.normal(0, np.sqrt(0.5), (n_hyb, 2))
    ch = {j: np.linalg.cholesky(G + 1e-12 * np.eye(2)) for j, G in ((0, GAMMA00), (1, GAMMA11))}

    def draw(n, part):                       # (n, 2 basis functions, 2 traits)
        return np.stack([r.normal(0, 1, (n, 2)) @ ch[j].T * np.sqrt(SHARE[part]) for j in (0, 1)], 1)
    b_loc, b_year, b_env = draw(n_loc, "loc"), draw(n_year, "year"), draw(n_env, "env")
    cu = np.linalg.cholesky(U + 1e-12 * np.eye(2))
    cn = np.linalg.cholesky(N_REP)
    cols = {k: [] for k in ("Env", "year", "loc", "Hybrid", "Hybrid_Parent2", "Silk_DAP_days", "y0", "y1")}
    for e, cb in enumerate(combos):
        li, yi = divmod(int(cb), n_year)
        b = b_loc[li] + b_year[yi] + b_env[e]
        hy = r.choice(n_hyb, hyb_per_env, replace=False)
        nplot = np.where(r.uniform(size=hyb_per_env) < single_frac, 1, 2)
        h = np.repeat(hy, nplot)
        u = np.repeat(r.normal(0, 1, (hyb_per_env, 2)) @ cu.T, nplot, axis=0)
        eps = r.normal(0, 1, (len(h), 2)) @ cn.T
        y = base[h] + b[0][None, :] + m[h][:, None] * b[1][None, :] + u + eps
        cols["Env"] += [f"{locs[li]}_{years[yi]}"] * len(h)
        cols["year"] += [years[yi]] * len(h)
        cols["loc"] += [locs[li]] * len(h)
        cols["Hybrid"] += [f"H{x}" for x in h]
        cols["Hybrid_Parent2"] += list(tester[h])
        cols["Silk_DAP_days"] += list(70 + 5 * m[h] + r.normal(0, 1, len(h)))
        cols["y0"] += list(y[:, 0])
        cols["y1"] += list(y[:, 1])
    return pd.DataFrame(cols)


# ---------------------------------------------------------------------------------------------- radius (rule 2, review S-3)
def _radius(M, cov):
    iu = np.triu_indices(M.d)
    mult = np.where(iu[0] == iu[1], 1.0, 2.0)
    wv = np.sqrt((M.w[:, None] * mult[None, :]).reshape(-1))
    lam = float(np.linalg.eigvalsh(cov * wv[:, None] * wv[None, :]).max())
    return float(np.sqrt(chi2.ppf(0.95, len(wv)) * max(lam, 0.0)))


def kn_model(F):
    """Known-noise model of rule section 2 with eta_n = max(eta_2w, eta_loc)."""
    warm = F.hy[~F.hy.cold]
    M = GK.GenKD(np.c_[np.ones(len(warm)), warm.m.values], d, "known", N0=F.N_rep)
    trn = F.trn
    codes = {k: pd.factorize(trn[k].astype(str))[0] for k in ("loc", "year", "Env")}
    t, eta_loc, V_loc = M.fit_moments(F.phi1, F.rho, 0.05, codes["loc"])
    _, eta_year, V_year = M.fit_moments(F.phi1, F.rho, 0.05, codes["year"])
    _, eta_env, V_env = M.fit_moments(F.phi1, F.rho, 0.05, codes["Env"])
    eta_2w = _radius(M, V_loc + V_year - V_env)
    assert abs(_radius(M, V_loc) - eta_loc) <= 1e-9 * (1 + eta_loc)        # same radius map as genkd.fit_moments
    eta_n = max(eta_2w, eta_loc)
    M.set(t, eta_n)
    M.ker = M.kerD_basis()
    info = dict(eta_loc=eta_loc, eta_year=eta_year, eta_env=eta_env, eta_2w=eta_2w, eta_n=eta_n, eta=float(M.eta_val),
                tau=float(M.tau), r=int(M.r), ker_dim=len(M.ker))
    return M, info


# ---------------------------------------------------------------------------------------------- one fold (rule sections 1-3)
def kncov_fold(df, envs, idx, npairs=C.PAIRS_PER_ENV):
    t0 = time.time()
    test = C.cf_test_envs(envs, idx) & set(df.Env.unique())
    F = C.Fold(df, test, with_hh=False, with_oracle=False, with_ec=False, light=True, seed=idx)
    M, info = kn_model(F)
    em = df.groupby("Env").agg(loc=("loc", "first"))
    rng = np.random.default_rng(C.PAIR_SEED0 + idx)
    trN = float(np.trace(F.N_rep))
    Qs = {r: np.zeros((2 * d, 2 * d)) for r in RULES}
    cs = {r: 0.0 for r in RULES}
    losses = {r: [] for r in RULES}
    locs, invn = [], []
    n_lid_empty = 0
    Lfix = dict(shrunk_reuse=F.L_sr, blind=np.zeros((d, d)), reuse=np.eye(d))
    for e in sorted(test):
        for p in C.sample_pairs(F, e, rng, npairs):
            u, v = np.array([1.0, p["ma"]]), np.array([1.0, p["mb"]])
            L_id, ok = M.L_id(u, v, ker=M.ker)
            n_lid_empty += not ok
            for r_ in RULES:
                L = L_id if r_ == "kn_lid" else Lfix[r_]
                Qs[r_] += GK.GenKD.Q_of(L, u, v, d)
                cs[r_] += float(np.trace(L @ F.N_rep @ L.T))
                losses[r_].append(float(np.sum((p["rho_b"] - L @ p["rho_a"]) ** 2)))
            locs.append(str(em.loc[e, "loc"]))
            invn.append(1.0 / p["nb"])
    P = len(locs)
    locs = np.array(locs)
    floor = trN * float(np.mean(invn))
    ug, gi = np.unique(locs, return_inverse=True)
    G = len(ug)
    Gc, _ = M.centre()                        # tau-centre: point prediction, reported only (an addition to the rule's list)
    out = {}
    for r_ in RULES:
        Qbar, c = Qs[r_] / P, cs[r_] / P + floor
        ls = np.array(losses[r_])
        lhat = float(ls.mean())
        S = np.zeros(G)
        np.add.at(S, gi, ls - lhat)
        se = float(np.sqrt(G / (G - 1) * np.sum(S ** 2) / P ** 2))
        rec = dict(real=lhat, se=se, ok=True, centre=float(np.sum(Qbar * Gc) + c))
        try:
            rec["lo"] = float(M.support(Qbar, None, -1)[0] + c)
            rec["hi"] = float(M.support(Qbar, None, +1)[0] + c)
        except RuntimeError:
            rec.update(ok=False, lo=float("nan"), hi=float("nan"))
        out[r_] = rec
    denom = out["blind"]["real"] - floor
    rep = dict(denominator=denom, floor=floor,
               implied_trU=(out["reuse"]["real"] - (out["reuse"]["lo"] + out["reuse"]["hi"]) / 2) / 2,
               share={r_: {k: 100 * (out["blind"]["real"] - out[r_][k]) / denom for k in ("real", "lo", "hi")} for r_ in RULES},
               implied_trU_centre=(out["reuse"]["real"] - out["reuse"]["centre"]) / 2,
               lid_excess_share=100 * (out["kn_lid"]["real"] - out["kn_lid"]["hi"]) / denom)
    return dict(idx=idx, n_test_env=len(test), n_pairs=P, n_test_loc=G, rules=out, reported=rep, model=info,
                N_rep=F.N_rep.tolist(), n_lid_empty=n_lid_empty, solver=dict(GK.STATS), seconds=time.time() - t0)


def fold_events(rec, z=Z):
    """covered / above / below of rule section 3 for one rule record."""
    if not rec["ok"]:
        return dict(covered=False, above=False, below=False)
    lo, hi = rec["lo"] - z * rec["se"], rec["hi"] + z * rec["se"]
    return dict(covered=bool(lo <= rec["real"] <= hi), above=bool(rec["real"] > hi), below=bool(rec["real"] < lo))


def study_criteria(folds, z=Z, pass_n=PASS):
    """Criteria of rule section 4 from the 25 fold records (decide_v4_3.kncov_criteria is the frozen copy; tested equal)."""
    if len(folds) != NFOLDS:
        raise ValueError(f"expected {NFOLDS} folds, got {len(folds)}")
    ev = {r_: [fold_events(f["rules"][r_], z) for f in folds] for r_ in ("kn_lid", "shrunk_reuse", "blind")}
    cnt = {r_: sum(e["covered"] for e in v) for r_, v in ev.items()}
    above = sum(e["above"] for e in ev["kn_lid"])
    below = sum(e["below"] for e in ev["kn_lid"])
    return dict(KNCOV_valid=cnt["blind"] >= pass_n, KNCOV_pass=cnt["kn_lid"] >= pass_n, KNCOV_sr=cnt["shrunk_reuse"] >= pass_n,
                KNCOV_above=above > below, covered=cnt, lid_above=above, lid_below=below)


# ---------------------------------------------------------------------------------------------- CLI
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", type=int, default=1)
    ap.add_argument("--idx", type=int, default=0)
    ap.add_argument("--pairs", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--scenario", default="A")
    ap.add_argument("--out", default="/home/user/world_models/strengthen/out_v43/kncov")
    a = ap.parse_args()
    if a.smoke:
        a.out = a.out.replace("out_v43", "out_v43_smoke") + ("" if a.scenario == "A" else f"_{a.scenario}")
        df = synthetic_g2f(99, a.scenario)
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
            print("REFUSED: output exists (v4.4: confirmatory outputs are never reused or skipped):", path, flush=True); sys.exit(2)
        os.remove(path)
    res = kncov_fold(df, envs, a.idx, npairs)
    res.update(pair=a.pair, smoke=a.smoke, scenario=a.scenario if a.smoke else None, pairs_per_env=npairs)
    json.dump(res, open(path + ".tmp", "w"), default=float)
    os.replace(path + ".tmp", path)
    print(tag, "done", f"{res['seconds']:.0f}s", f"pairs={res['n_pairs']}", f"solver={res['solver']}", flush=True)
