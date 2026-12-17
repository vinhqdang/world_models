"""v5 go/no-go power check for the G2F design with hybrid genomic features, basis B5 = (1, m, z1, z2).
The design and verdict rule were written BEFORE this script: strengthen/out_v5_gonogo/RULE_written_before_running.txt.
Template: g2f_prefreeze_v42.py (same pseudo-study seeds, folds, thresholds and bootstrap).

TRAINING DATA ONLY: repetition 0, fold 0 of the primary cross-fitting (seed 5100); the 44 test environments of that fold are
dropped first. Pseudo-test environments are training environments of the real fold 0.

usage: python3 -I g2f_prefreeze_v5.py [--smoke]
  --smoke: synthetic G2F-shaped data (g2f_core.synthetic) with random features; reads no trait.csv outcome.
-> strengthen/out_v5_gonogo/g2f_prefreeze_v5{_smoke}.json
"""
import json
import multiprocessing as mp
import os
import sys
import time

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
sys.path.insert(0, "/home/user/world_models/strengthen/scripts")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import genkd as GK  # noqa: E402
import g2f_core as C  # noqa: E402
import g2f_core_v5 as C5  # noqa: E402
import decide_v4_2 as DEC  # noqa: E402  thresholds imported, not copied

SMOKE = "--smoke" in sys.argv
OUT = os.environ.get("PC_OUT", "/home/user/world_models/strengthen/out_v5_gonogo")
os.makedirs(OUT, exist_ok=True)
d = 2
N_STUDY = int(os.environ.get("PC_NSTUDY", 2 if SMOKE else 20))
N_REP_PS, N_FOLD_PS = (1, 3) if SMOKE else (5, 5)
PAIRS_PS = int(os.environ.get("PC_PAIRS", 5 if SMOKE else 40))
B_BOOT = 200 if SMOKE else 2000
STUDY_SEED0 = 5950
ARMS = ("pi_un", "pi_un_1m", "kn_lid", "shrunk_reuse", "pi_un_q1", "blind", "oracle")
MODES = ("model", "real")


def get_Z():
    if SMOKE:
        hyb = [f"H{h}" for h in range(150)]
        r = np.random.default_rng(1)
        return pd.DataFrame(r.normal(size=(150, C5.N_PC)), index=hyb, columns=[f"z{i + 1}" for i in range(C5.N_PC)])
    return C5.hybrid_pcs()


def load_universe():
    if SMOKE:
        return C.synthetic(seed=3, n_env=40)
    df = C.load(1)
    envs = C.all_envs()
    test0 = C.cf_test_envs(envs, 0)
    return df[~df.Env.isin(test0)].reset_index(drop=True)      # the 44 test environments of fold 0 are dropped here


def agg_QW(Ls, UVs):
    Q = sum(GK.GenKD.Q_of(L, u, v, d) for L, (u, v) in zip(Ls, UVs)) / len(UVs)
    W = sum(L.T @ L for L in Ls) / len(UVs)
    return Q, W


# ---------------------------------------------------------------------------------------------------------------- part B
def part_B(tr, Z):
    FV = C5.FoldV5(tr, set(), Z, seed=0)
    F = FV.F
    trn = F.trn
    cols = ["m"] + [f"z{i + 1}" for i in range(C5.N_PC)]
    P_rich = np.c_[np.ones(len(trn)), FV.hy.loc[trn.Hybrid, cols].values.astype(float)]
    _, G_rich = C5.oracle_gamma_q(F.rho, P_rich, trn.Hybrid.values, trn.Env.values, np.random.default_rng(6100))
    N_rich = F.N_rep + C5.psd_clip(C5.factual_intercept(F.rho, P_rich) - G_rich[:d, :d] - F.N_rep)
    feat_rich = {h: np.r_[1.0, FV.hy.loc[h, cols].values.astype(float)] for h in FV.hy.index}
    rng = np.random.default_rng(5900)
    envs_pc = rng.choice(sorted(F.df.Env.unique()), min(10, F.df.Env.nunique()), replace=False)
    arms = ARMS + ("oracle_rich",)
    Ls = {k: [] for k in arms}
    UV5, UVr, inv_n = [], [], []
    for e in envs_pc:
        sub = F.df[F.df.Env == e]
        cnt = sub.Hybrid.value_counts()
        uh = cnt.index.values
        if len(uh) < 3:
            continue
        for _ in range(100 if not SMOKE else 10):
            ha, hb = rng.choice(uh, 2, replace=False)
            R, _, u, v = FV.rules(ha, hb)
            ur, vr = feat_rich[ha], feat_rich[hb]
            Ur, Vr = GK.UV(ur, d), GK.UV(vr, d)
            R["oracle_rich"] = Vr @ G_rich @ Ur.T @ np.linalg.inv(Ur @ G_rich @ Ur.T + N_rich)
            for k in arms:
                Ls[k].append(R[k])
            UV5.append((u, v)); UVr.append((ur, vr)); inv_n.append(1.0 / cnt[hb])
    out = {}
    for pn, (G, N, UV) in {"B5_oracle_point": (FV.G_or, FV.N_or, UV5), "rich_oracle_point": (G_rich, N_rich, UVr)}.items():
        QW = {k: agg_QW(Ls[k], UV) for k in arms}
        risk = {k: float(np.sum(Q * G) + np.sum(W * N)) for k, (Q, W) in QW.items()}
        den = risk["blind"] + float(np.trace(N - F.N_rep))
        share = {k: 100 * (risk["blind"] - r_) / den for k, r_ in risk.items()}
        out[pn] = dict(denominator=den, share=share,
                       gain={f"{a} - shrunk_reuse": share[a] - share["shrunk_reuse"] for a in arms})
    g = FV.G_or
    info = dict(n_env=int(trn.Env.nunique()), n_plots=int(len(trn)), n_hybrids=int(len(FV.hy)), n_pairs=len(UV5),
                N_rep=F.N_rep.round(4).tolist(), L_sr=F.L_sr.round(4).tolist(), L_q1=F.L_q1.round(4).tolist(),
                models=FV.minfo, G_oracle_B5=g.round(4).tolist(), N_oracle_B5=FV.N_or.round(4).tolist(),
                G_oracle_B5_block_traces=[[float(np.trace(g[p * d:(p + 1) * d, q * d:(q + 1) * d])) for q in range(4)] for p in range(4)],
                G_rich_diag_block_traces=[float(np.trace(G_rich[p * d:(p + 1) * d, p * d:(p + 1) * d])) for p in range(len(cols) + 1)],
                N_rich=N_rich.round(4).tolist())
    return dict(points=out, info=info)


# ---------------------------------------------------------------------------------------------------------------- part C
def pseudo_fold(dfb, test_envs, seed, Z):
    FV = C5.FoldV5(dfb, test_envs, Z, seed=seed)
    F = FV.F
    rng = np.random.default_rng(seed)
    M5 = FV.models["un5"]
    rows = []
    Qf = {k: 0 for k in ("pi_un", "pi_un_q1")}
    Wf = {k: 0 for k in Qf}
    wsum, invn_f = 0.0, 0.0
    nfail = 0
    for e in sorted(test_envs):
        sub = F.df[F.df.Env == e]
        uh = sub.Hybrid.unique()
        if len(uh) < 3:
            continue
        rho_e = sub[["r0", "r1"]].values
        hyb_e = sub.Hybrid.values
        P_e = np.stack([FV.feat[h] for h in hyb_e])
        G_e, N_e = C5.env_truth_q(rho_e, P_e, hyb_e, rng)
        by_h = sub.groupby("Hybrid").indices
        w = min(C.PAIRS_PER_ENV, len(uh) * (len(uh) - 1)) / C.PAIRS_PER_ENV
        Ls, UV, invn = {k: [] for k in ARMS}, [], []
        real = {k: 0.0 for k in ARMS}
        for _ in range(PAIRS_PS):
            ha, hb = rng.choice(uh, 2, replace=False)
            ia, ib = by_h[ha], by_h[hb]
            ra = rho_e[ia[rng.integers(len(ia))]]
            rb = rho_e[ib].mean(0)
            R, fl, u, v = FV.rules(ha, hb)
            nfail += len(fl)
            UV.append((u, v)); invn.append(1.0 / len(ib))
            for k in ARMS:
                Ls[k].append(R[k])
                real[k] += float(np.sum((rb - R[k] @ ra) ** 2)) / PAIRS_PS
        floor = float(np.trace(F.N_rep)) * float(np.mean(invn))
        row = dict(env=e, loc=sub["loc"].iloc[0], year=int(sub["year"].iloc[0]), w=w)
        extra = float(np.trace(N_e - F.N_rep))
        for k in ARMS:
            Q, W = agg_QW(Ls[k], UV)
            row[f"model_{k}"] = float(np.sum(Q * G_e) + np.sum(W * N_e))
            row[f"real_{k}"] = real[k]
            if k in Qf:
                Qf[k] = Qf[k] + w * Q
                Wf[k] = Wf[k] + w * W
        row["den_model"] = row["model_blind"] + extra
        row["den_real"] = row["real_blind"] - floor
        for k in Qf:                                   # expected realised loss (MODEL) / observed mean loss (REAL), for G_GUAR
            row[f"obsloss_model_{k}"] = row[f"model_{k}"] + extra + floor
            row[f"obsloss_real_{k}"] = row[f"real_{k}"]
        rows.append(row)
        wsum += w
        invn_f += w * float(np.mean(invn))
    bound = {}
    for k in Qf:
        val, _, _ = M5.support(Qf[k] / wsum, Wf[k] / wsum + np.eye(d), +1)
        bound[k] = float(val - np.trace(F.N_rep) + np.trace(F.N_rep) * invn_f / wsum)
    return dict(rows=rows, bound=bound, minfo=FV.minfo, nfail=nfail, solver=dict(GK.STATS))


def pigeonhole_weights(loc, year, B, rng):
    ul, li = np.unique(loc, return_inverse=True)
    uy, yi = np.unique(year, return_inverse=True)
    cl = np.stack([np.bincount(rng.integers(0, len(ul), len(ul)), minlength=len(ul)) for _ in range(B)])
    cy = np.stack([np.bincount(rng.integers(0, len(uy), len(uy)), minlength=len(uy)) for _ in range(B)])
    return cl[:, li] * cy[:, yi]


def boot_p(dvals, w, loc, year, rng, B=B_BOOT):
    """One-sided p for H0: mean d >= 0 vs mean d < 0 (d = loss_rule - loss_comparator): recentred two-way pigeonhole bootstrap."""
    stat = np.sum(w * dvals) / np.sum(w)
    Wb = pigeonhole_weights(loc, year, B, rng) * w[None, :]
    ok = Wb.sum(1) > 0
    sb = (Wb[ok] @ dvals) / Wb[ok].sum(1)
    return float((1 + np.sum(sb - stat <= stat)) / (ok.sum() + 1)), float(stat)


def run_study(b):
    t0 = time.time()
    Z = get_Z()
    tr = load_universe()
    rng = np.random.default_rng(STUDY_SEED0 + b)
    em = tr.groupby("Env").agg(loc=("loc", "first"), year=("year", "first"))
    if b == 0:
        mult = pd.Series(1, index=em.index)
    else:
        mult = pd.Series(pigeonhole_weights(em["loc"].values, em["year"].values, 1, rng)[0], index=em.index)
    parts = []
    for e, k in mult.items():
        for c in range(int(k)):
            s_ = tr[tr.Env == e].copy()
            s_["Env"] = f"{e}#{c}"
            parts.append(s_)
    dfb = pd.concat(parts, ignore_index=True)
    origs = np.array(sorted(mult[mult > 0].index))
    folds = []
    for r in range(N_REP_PS):
        fo = np.random.default_rng(STUDY_SEED0 * 10 + 100 * b + r).permutation(len(origs)) % N_FOLD_PS
        for k in range(N_FOLD_PS):
            te_orig = set(origs[fo == k])
            te = set(dfb.Env[dfb.Env.str.split("#").str[0].isin(te_orig)].unique())
            res = pseudo_fold(dfb, te, seed=100000 * b + 10 * r + k, Z=Z)
            res.update(rep=r, fold=k)
            folds.append(res)
    print(f"study {b} done {time.time() - t0:.0f}s", flush=True)
    return dict(study=b, n_env_copies=int(mult.sum()), n_env_unique=int((mult > 0).sum()), folds=folds, seconds=time.time() - t0)


def decide_study(st, mode):
    rng = np.random.default_rng(777 + st["study"] + (0 if mode == "model" else 50000))
    fs = []
    for f in st["folds"]:
        R = pd.DataFrame(f["rows"])
        W = R.w.values
        den = np.sum(W * R[f"den_{mode}"].values)
        val = {k: np.sum(W * R[f"{mode}_{k}"].values) for k in ARMS}
        sh = {k: 100 * (val["blind"] - val[k]) / den for k in ARMS}
        guar = {k: np.sum(W * R[f"obsloss_{mode}_{k}"]) / np.sum(W) <= f["bound"][k] for k in ("pi_un", "pi_un_q1")}
        fs.append(dict(sh=sh, beats={k: val["pi_un"] < val[k] for k in ARMS}, q1_beats_sr=val["pi_un_q1"] < val["shrunk_reuse"],
                       guar=guar))
    nf = len(fs)
    need = DEC.G_FOLD_PASS if nf == DEC.G_FOLDS else int(np.ceil(DEC.G_FOLD_PASS / DEC.G_FOLDS * nf))
    out = {}
    out["R1"] = sum(f["sh"]["oracle"] >= DEC.G_ORACLE_MIN for f in fs) >= need
    out["mean_gain_sr"] = float(np.mean([f["sh"]["pi_un"] - f["sh"]["shrunk_reuse"] for f in fs]))
    out["mean_gain_oracle_sr"] = float(np.mean([f["sh"]["oracle"] - f["sh"]["shrunk_reuse"] for f in fs]))
    out["mean_gain_1m"] = float(np.mean([f["sh"]["pi_un"] - f["sh"]["pi_un_1m"] for f in fs]))
    out["mean_gain_q1"] = float(np.mean([f["sh"]["pi_un"] - f["sh"]["pi_un_q1"] for f in fs]))
    out["folds_beat"] = {k: int(sum(f["beats"][k] for f in fs)) for k in ("shrunk_reuse", "pi_un_q1", "pi_un_1m", "blind")}
    out["P1"] = out["folds_beat"]["shrunk_reuse"] >= need and out["mean_gain_sr"] >= DEC.G_MEAN_GAIN
    out["P2"] = sum(f["sh"]["pi_un"] >= DEC.G_SHARE_MIN for f in fs) >= need
    out["folds_guar"] = {k: int(sum(f["guar"][k] for f in fs)) for k in ("pi_un", "pi_un_q1")}
    out["GUAR"] = out["folds_guar"]["pi_un"] >= need
    out["GUAR_q1"] = out["folds_guar"]["pi_un_q1"] >= need
    tests = {"sr": ("pi_un", "shrunk_reuse", 0.0), "blind": ("pi_un", "blind", 0.0), "ni": ("pi_un", "shrunk_reuse", DEC.G_NI_MARGIN),
             "q1": ("pi_un", "pi_un_q1", 0.0), "1m": ("pi_un", "pi_un_1m", 0.0),
             "ni_q1": ("pi_un_q1", "shrunk_reuse", DEC.G_NI_MARGIN), "blind_q1": ("pi_un_q1", "blind", 0.0)}
    ps = {k: [] for k in tests}
    for r in range(N_REP_PS):
        R = pd.concat([pd.DataFrame(f["rows"]) for f in st["folds"] if f["rep"] == r], ignore_index=True)
        W, loc, yr = R.w.values, R["loc"].values, R.year.values
        for k, (a, c, mg) in tests.items():
            dv = R[f"{mode}_{a}"] - R[f"{mode}_{c}"] - mg / 100 * R[f"den_{mode}"]
            ps[k].append(boot_p(dv.values, W, loc, yr, rng)[0])
    pm = {k: max(v) for k, v in ps.items()}
    out["p"] = pm
    h = DEC.holm({"H_G1": pm["sr"], "H_G2": pm["blind"]})
    out["G_primary"] = bool(out["R1"] and out["P1"] and out["P2"] and h["H_G1"] and h["H_G2"])
    h2 = DEC.holm({"H_NI": pm["ni"], "H_G2": pm["blind"]})
    out["G_alt"] = bool(out["R1"] and out["GUAR"] and h2["H_NI"] and h2["H_G2"])
    h3 = DEC.holm({"H_NI": pm["ni_q1"], "H_G2": pm["blind_q1"]})
    out["G_alt_placebo_q1"] = bool(out["R1"] and out["GUAR_q1"] and h3["H_NI"] and h3["H_G2"])
    out["G_FEAT"] = bool(out["folds_beat"]["pi_un_q1"] >= need and pm["q1"] <= DEC.G_SEC_ALPHA)
    out["G_vs_1m"] = bool(out["folds_beat"]["pi_un_1m"] >= need and pm["1m"] <= DEC.G_SEC_ALPHA)
    out["mean_share"] = {k: float(np.mean([f["sh"][k] for f in fs])) for k in ARMS}
    out["fold_share_sd"] = {k: float(np.std([f["sh"][k] for f in fs], ddof=1)) for k in ARMS}
    return {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in out.items()}


def verdict_of(P):
    return "UNWINNABLE" if P < 0.10 else ("WEAK" if P < 0.50 else "ADEQUATE")


if __name__ == "__main__":
    t_start = time.time()
    Z = get_Z()
    tr = load_universe()
    B = part_B(tr, Z)
    print("part B done", round(time.time() - t_start), "s", flush=True)
    with mp.Pool(4) as pool:
        studies = pool.map(run_study, range(N_STUDY + 1), chunksize=1)
    res = {}
    for mode in MODES:
        dec = [decide_study(s_, mode) for s_ in studies]
        rs = [x for x, s_ in zip(dec, studies) if s_["study"] > 0]
        frac = {k: float(np.mean([x[k] for x in rs])) for k in ("G_primary", "G_alt", "G_alt_placebo_q1", "G_FEAT", "G_vs_1m",
                                                                  "R1", "P1", "P2", "GUAR", "GUAR_q1")}
        res[mode] = dict(study0_unresampled=dec[0], studies=rs, frac=frac)
    P = min(res[m]["frac"]["G_primary"] for m in MODES)
    P_alt = min(res[m]["frac"]["G_alt"] for m in MODES)
    P_plac = max(res[m]["frac"]["G_alt_placebo_q1"] for m in MODES)
    alt_adoptable = bool(P_alt >= 0.10 and P_plac < 0.50)
    out = dict(smoke=SMOKE, partB=B, partC=dict(n_studies=N_STUDY, pairs_per_env=PAIRS_PS, boot=B_BOOT, modes=res,
                                                seconds_per_study=[s_["seconds"] for s_ in studies],
                                                n_env_copies=[s_["n_env_copies"] for s_ in studies],
                                                minfo_first=[s_["folds"][0]["minfo"] for s_ in studies],
                                                ker_dims=sorted({f["minfo"]["un5"]["ker_dim"] for s_ in studies for f in s_["folds"]}),
                                                r_vals=sorted({f["minfo"]["un5"]["r"] for s_ in studies for f in s_["folds"]}),
                                                minimax_fail_pairs=int(sum(f["nfail"] for s_ in studies for f in s_["folds"])),
                                                solver_last=[s_["folds"][-1]["solver"] for s_ in studies]),
               P_model=res["model"]["frac"]["G_primary"], P_real=res["real"]["frac"]["G_primary"], P=P, verdict=verdict_of(P),
               P_alt=P_alt, verdict_alt=verdict_of(P_alt), P_alt_placebo_q1_max=P_plac, alt_adoptable=alt_adoptable,
               seconds=time.time() - t_start)
    fn = f"{OUT}/g2f_prefreeze_v5{'_smoke' if SMOKE else ''}.json"
    json.dump(out, open(fn, "w"), indent=1, default=float)
    print("written", fn, "seconds", round(time.time() - t_start))
    if SMOKE:
        print("smoke: plumbing only")
    else:
        print("verdict", out["verdict"], "P_model", out["P_model"], "P_real", out["P_real"], "P_alt", P_alt,
              "placebo", P_plac, "alt_adoptable", alt_adoptable)
