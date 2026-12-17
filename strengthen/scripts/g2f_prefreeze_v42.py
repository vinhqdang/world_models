"""v4.2 pre-freeze power check for the G2F primary (PREREG_v4_2.md section 0.2(b); review round 2, N-1, N-2, N-12).
The verdict rule was written BEFORE this script: strengthen/out_v42_prefreeze/POWER_RULE_v42_written_before_running.txt.

TRAINING DATA ONLY: repetition 0, fold 0 of the primary cross-fitting (seed 5100); the 44 test environments of that fold are
dropped first. No rule is scored against an observed outcome of a held-out test environment. Part C uses the free-Gamma
least-squares fit on cross-hybrid plot pairs of PSEUDO-test environments (which are training environments of the real fold
0, and test environments of other real folds): disclosed in PREREG_v4_2 section 0.3.

usage: python3 -I g2f_prefreeze_v42.py [--smoke]  -> strengthen/out_v42_prefreeze/g2f_prefreeze_v42.json
"""
import json
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, "/home/user/world_models/strengthen/scripts")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import cvxpy as cp  # noqa: E402
import genkd as GK  # noqa: E402
import g2f_core as C  # noqa: E402

SMOKE = "--smoke" in sys.argv
OUT = os.environ.get("PC_OUT", "/home/user/world_models/strengthen/out_v42_prefreeze")   # run-order step 0c writes elsewhere
os.makedirs(OUT, exist_ok=True)
d = 2
N_STUDY = 2 if SMOKE else 20
N_REP_PS, N_FOLD_PS = (1, 3) if SMOKE else (5, 5)
PAIRS_PS = 5 if SMOKE else 40
B_BOOT = 200 if SMOKE else 2000
TRUTH_PAIRS = 3000
STUDY_SEED0 = 5950
# decide_v4_2 thresholds (imported, not copied)
import decide_v4_2 as DEC  # noqa: E402


def load_universe():
    df = C.load(1)
    envs = C.all_envs()
    test0 = C.cf_test_envs(envs, 0)
    tr = df[~df.Env.isin(test0)].reset_index(drop=True)      # the 44 test environments of fold 0 are dropped here
    if SMOKE:
        keep = sorted(tr.Env.unique())[::4]
        tr = tr[tr.Env.isin(keep)].reset_index(drop=True)
    return tr


# ---------------------------------------------------------------------------------------------------------------- model helpers
def agg_QW(Ls, UVs):
    Q = sum(GK.GenKD.Q_of(L, u, v, d) for L, (u, v) in zip(Ls, UVs)) / len(UVs)
    W = sum(L.T @ L for L in Ls) / len(UVs)
    return Q, W


def frac_range(M, num, den):
    """[min, max] over S_eta of 100 num/den (Charnes-Cooper), as in g2f_prefreeze.py (v4.1)."""
    (A, B), (Cg, E, e0) = num, den
    out = []
    for sense in (-1, 1):
        G = cp.Variable((M.n, M.n), PSD=True)
        Np = cp.Variable((d, d), PSD=True) if M.noise == "unknown" else None
        t = cp.Variable(nonneg=True)
        De = M._Dexpr(G, Np)
        tt = [M.tp[l].value for l in range(M.r)]
        res = cp.hstack([np.sqrt(M.w[l]) * cp.vec(De[l] - t * tt[l], order="F") for l in range(M.r)])
        Nfull = t * M.Nfix + (Np if Np is not None else 0)
        numx = cp.trace(A @ G) + cp.trace(B @ Nfull)
        denx = cp.trace(Cg @ G) + cp.trace(E @ Nfull) + e0 * t
        prob = cp.Problem(cp.Maximize(sense * numx), [cp.norm(res, 2) <= t * M.eta_val, denx == 1])
        try:
            out.append(100 * sense * GK._solve(prob))
        except RuntimeError:                      # unbounded ratio (denominator can reach 0 on the set): reported as inf
            out.append(sense * float("inf"))
    return out


def at_point(num, den, G, N):
    (A, B), (Cg, E, e0) = num, den
    return 100 * (np.sum(A * G) + np.sum(B * N)) / (np.sum(Cg * G) + np.sum(E * N) + e0)


# ---------------------------------------------------------------------------------------------------------------- parts A and B
def parts_AB(tr):
    F = C.Fold(tr, set(), light=True, seed=0)
    M1, Mk = F.models["un1"], F.models["kn1"]
    # old (v4.1) shrunk reuse: the max-min-eigenvalue point of the eta-ball of the q = 1 known-noise model
    Mk0 = GK.GenKD(np.ones((10, 1)), d, "known", N0=F.N_rep)
    t, eta_n, _ = Mk0.fit_moments(np.ones((len(F.trn), 1)), F.rho, 0.05, F.env_code)
    Mk0.set(t, eta_n)
    G0e, _ = Mk0.centre("eta")
    L_sr_old = G0e @ np.linalg.inv(G0e + F.N_rep)
    rng = np.random.default_rng(5900)
    envs_pc = rng.choice(sorted(F.df.Env.unique()), min(10, F.df.Env.nunique()), replace=False)
    UV, inv_n, R = [], [], {k: [] for k in ("pi_un", "kn_lid", "lid_un", "oracle")}
    for e in envs_pc:
        sub = F.df[F.df.Env == e]
        cnt = sub.Hybrid.value_counts()
        uh = cnt.index.values
        if len(uh) < 3:
            continue
        for _ in range(100 if not SMOKE else 10):
            ha, hb = rng.choice(uh, 2, replace=False)
            u, v = np.array([1, F.hy.m[ha]]), np.array([1, F.hy.m[hb]])
            UV.append((u, v)); inv_n.append(1.0 / cnt[hb])
            R["pi_un"].append(M1.minimax(u, v)[0])
            R["kn_lid"].append(Mk.L_id(u, v, ker=Mk.ker)[0])
            L, ok = M1.L_id(u, v, ker=M1.ker)
            R["lid_un"].append(L if ok else R["pi_un"][-1])
            U, V = GK.UV(u, d), GK.UV(v, d)
            R["oracle"].append(V @ F.G_or @ U.T @ np.linalg.inv(U @ F.G_or @ U.T + F.N_or))
    P = len(UV)
    inv_n = np.array(inv_n)
    R.update(pi_un_q1=[F.L_q1] * P, shrunk_reuse=[F.L_sr] * P, shrunk_reuse_old=[L_sr_old] * P,
             reuse=[np.eye(d)] * P, blind=[np.zeros((d, d))] * P)
    QW = {k: agg_QW(v, UV) for k, v in R.items()}
    Qbl, Wbl = QW["blind"]
    # (A) v4.1 table with the pre-registered SR; old (v4.1) denominator, so that only the comparator changes
    den_old = (Qbl, np.mean(inv_n) * np.eye(d), -np.mean(inv_n) * np.trace(F.N_rep))
    A = {}
    for Mname, M in (("unknown_noise_set", M1), ("A2_set", Mk)):
        Gt, Nt = M.centre("tau")
        Ge, Ne = M.centre("eta")
        rows = {}
        for lab, (p_, c_) in {"share[pi_un]": ("pi_un", "blind"), "gain[pi_un - shrunk_reuse(pre-registered)]": ("pi_un", "shrunk_reuse"),
                              "gain[pi_un - shrunk_reuse(v4.1 script)]": ("pi_un", "shrunk_reuse_old"),
                              "gain[pi_un - blind]": ("pi_un", "blind"), "gain[pi_un - reuse]": ("pi_un", "reuse"),
                              "gain[pi_un - pi_un_q1]": ("pi_un", "pi_un_q1"),
                              "gain[kn_lid - shrunk_reuse(pre-registered)]": ("kn_lid", "shrunk_reuse"),
                              "gain[shrunk_reuse(pre-registered) - reuse]": ("shrunk_reuse", "reuse")}.items():
            (Qp, Wp), (Qc, Wc) = QW[p_], QW[c_]
            num = (Qc - Qp, Wc - Wp)
            lo, hi = frac_range(M, num, den_old)
            rows[lab] = dict(min=lo, max=hi, tau_centre=at_point(num, den_old, Gt, Nt), eta_centre=at_point(num, den_old, Ge, Ne))
        A[Mname] = rows
    # (B) plug-in points, corrected denominator <Qbl, G> + tr(N - N_rep)
    Gk, _ = Mk.centre("tau")
    pts = {"A2_point": (Gk, F.N_rep.copy()), "oracle_point": (F.G_or, F.N_or)}
    B = {}
    for pn, (G, N) in pts.items():
        den = float(np.sum(Qbl * G) + np.trace(N - F.N_rep))
        risk = {k: float(np.sum(Q * G) + np.sum(W * N)) for k, (Q, W) in QW.items()}
        share = {k: 100 * (risk["blind"] - r_) / den for k, r_ in risk.items()}
        B[pn] = dict(denominator=den, share=share,
                     gain={f"{a} - {b}": share[a] - share[b] for a, b in (("pi_un", "shrunk_reuse"), ("pi_un", "blind"),
                                                                          ("pi_un", "pi_un_q1"), ("kn_lid", "shrunk_reuse"),
                                                                          ("pi_un", "shrunk_reuse_old"))},
                     N_minus_Nrep_trace=float(np.trace(N - F.N_rep)))
    info = dict(n_env=int(F.trn.Env.nunique()), n_plots=int(len(F.trn)), n_hybrids=int((~F.hy.cold).sum()), n_pairs=P,
                envs_pc=[str(e) for e in envs_pc], N_rep=F.N_rep.round(4).tolist(), m0_hat=F.m0_hat.round(4).tolist(),
                G00_sr=F.G00_sr.round(4).tolist(), L_sr=F.L_sr.round(4).tolist(), L_sr_v41_script=L_sr_old.round(4).tolist(),
                L_q1=F.L_q1.round(4).tolist(), G_oracle=F.G_or.round(4).tolist(), N_oracle=F.N_or.round(4).tolist(),
                models=F.minfo, het=F.het, timing=F.timing)
    return dict(info=info, A=A, B=B)


# ---------------------------------------------------------------------------------------------------------------- part C
def env_truth(sub, rng):
    """Gamma_e: unclipped free-Gamma LS on up to 3000 cross-hybrid plot pairs of e; N_e = t0_e - Gamma_e,00."""
    rho, m, hyb = sub[["r0", "r1"]].values, sub.m.values, sub.Hybrid.values
    n = len(sub)
    i = rng.integers(0, n, 4 * TRUTH_PAIRS)
    j = rng.integers(0, n, 4 * TRUTH_PAIRS)
    keep = hyb[i] != hyb[j]
    i, j = i[keep][:TRUTH_PAIRS], j[keep][:TRUTH_PAIRS]
    X = np.stack([np.ones(len(i)), m[i], m[j], m[i] * m[j]], 1)
    Yp = (rho[j][:, :, None] * rho[i][:, None, :]).reshape(len(i), -1)
    Bc = np.linalg.lstsq(X, Yp, rcond=None)[0]
    G = np.zeros((4, 4))
    for c, (p, q) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        G[p * d:(p + 1) * d, q * d:(q + 1) * d] = Bc[c].reshape(d, d)
    G = (G + G.T) / 2
    H = np.c_[np.ones(n), m, m ** 2]
    iu = np.triu_indices(d)
    Yf = (rho[:, :, None] * rho[:, None, :])[:, iu[0], iu[1]]
    b0 = np.linalg.lstsq(H, Yf, rcond=None)[0][0]
    T0 = np.zeros((d, d)); T0[iu] = b0; T0 = T0 + T0.T - np.diag(np.diag(T0))
    return G, T0 - G[:d, :d]


ARMS = ("pi_un", "shrunk_reuse", "pi_un_q1", "blind", "oracle", "kn_lid")


def pseudo_fold(dfb, test_envs, seed):
    F = C.Fold(dfb, test_envs, light=True, seed=seed)
    rng = np.random.default_rng(seed)
    M1, Mk = F.models["un1"], F.models["kn1"]
    rows = []
    Qf = {k: 0 for k in ARMS}
    Wf = {k: 0 for k in ARMS}
    wsum, invn_f = 0.0, 0.0
    for e in sorted(test_envs):
        sub = F.df[F.df.Env == e]
        uh = sub.Hybrid.unique()
        if len(uh) < 3:
            continue
        cnt = sub.Hybrid.value_counts()
        G_e, N_e = env_truth(sub, rng)
        w = min(C.PAIRS_PER_ENV, len(uh) * (len(uh) - 1)) / C.PAIRS_PER_ENV
        Ls, UV, invn = {k: [] for k in ARMS}, [], []
        for _ in range(PAIRS_PS):
            ha, hb = rng.choice(uh, 2, replace=False)
            u, v = np.array([1, F.hy.m[ha]]), np.array([1, F.hy.m[hb]])
            UV.append((u, v)); invn.append(1.0 / cnt[hb])
            Ls["pi_un"].append(M1.minimax(u, v)[0])
            Ls["kn_lid"].append(Mk.L_id(u, v, ker=Mk.ker)[0])
            U, V = GK.UV(u, d), GK.UV(v, d)
            Ls["oracle"].append(V @ F.G_or @ U.T @ np.linalg.inv(U @ F.G_or @ U.T + F.N_or))
        Ls["shrunk_reuse"] = [F.L_sr] * PAIRS_PS
        Ls["pi_un_q1"] = [F.L_q1] * PAIRS_PS
        Ls["blind"] = [np.zeros((d, d))] * PAIRS_PS
        risk = {}
        for k in ARMS:
            Q, W = agg_QW(Ls[k], UV)
            risk[k] = float(np.sum(Q * G_e) + np.sum(W * N_e))
            Qf[k] = Qf[k] + w * Q
            Wf[k] = Wf[k] + w * W
        den = risk["blind"] + float(np.trace(N_e - F.N_rep))
        loss_un = risk["pi_un"] + float(np.trace(N_e - F.N_rep)) + float(np.trace(F.N_rep)) * float(np.mean(invn))
        loc, yr = sub["loc"].iloc[0], sub["year"].iloc[0]
        rows.append(dict(env=e, orig=e.split("#")[0], loc=loc, year=int(yr), w=w, den=den, loss_un=loss_un, **{f"r_{k}": risk[k] for k in ARMS}))
        wsum += w
        invn_f += w * float(np.mean(invn))
    # G_GUAR bound: sup over the pseudo-training identified set of the expected loss of PI-UN (aggregated over the fold)
    Q, W = Qf["pi_un"] / wsum, Wf["pi_un"] / wsum
    val, _, _ = M1.support(Q, W + np.eye(d), +1)
    bound = val - float(np.trace(F.N_rep)) + float(np.trace(F.N_rep)) * invn_f / wsum
    return dict(rows=rows, bound_un=float(bound), solver=dict(GK.STATS))


def pigeonhole_weights(loc, year, B, rng):
    ul, li = np.unique(loc, return_inverse=True)
    uy, yi = np.unique(year, return_inverse=True)
    cl = np.stack([np.bincount(rng.integers(0, len(ul), len(ul)), minlength=len(ul)) for _ in range(B)])
    cy = np.stack([np.bincount(rng.integers(0, len(uy), len(uy)), minlength=len(uy)) for _ in range(B)])
    return cl[:, li] * cy[:, yi]


def boot_p(dvals, w, loc, year, rng, B=B_BOOT):
    """One-sided p for H0: mean d >= 0 vs mean d < 0 (d = loss_PI-UN - loss_comparator): recentred two-way pigeonhole bootstrap."""
    stat = np.sum(w * dvals) / np.sum(w)
    Wb = pigeonhole_weights(loc, year, B, rng) * w[None, :]
    ok = Wb.sum(1) > 0
    sb = (Wb[ok] @ dvals) / Wb[ok].sum(1)
    return float((1 + np.sum(sb - stat <= stat)) / (ok.sum() + 1)), float(stat)


def run_study(b):
    t0 = time.time()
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
            res = pseudo_fold(dfb, te, seed=100000 * b + 10 * r + k)
            res.update(rep=r, fold=k)
            folds.append(res)
    print(f"study {b} done {time.time() - t0:.0f}s", flush=True)
    return dict(study=b, n_env_copies=int(mult.sum()), n_env_unique=int((mult > 0).sum()), folds=folds, seconds=time.time() - t0)


def decide_study(st):
    rng = np.random.default_rng(777 + st["study"])
    fs = []
    for f in st["folds"]:
        R = pd.DataFrame(f["rows"])
        W = R.w.values
        den = np.sum(W * R.den.values)
        sh = {k: 100 * np.sum(W * (R.r_blind.values - R[f"r_{k}"].values)) / den for k in ARMS}
        fs.append(dict(sh=sh, un_beats_sr=np.sum(W * R.r_pi_un) < np.sum(W * R.r_shrunk_reuse),
                       un_beats_q1=np.sum(W * R.r_pi_un) < np.sum(W * R.r_pi_un_q1),
                       guar=np.sum(W * R.loss_un) / np.sum(W) <= f["bound_un"]))
    nf = len(fs)
    need = DEC.G_FOLD_PASS if nf == DEC.G_FOLDS else int(np.ceil(DEC.G_FOLD_PASS / DEC.G_FOLDS * nf))
    out = {}
    out["R1"] = sum(f["sh"]["oracle"] >= DEC.G_ORACLE_MIN for f in fs) >= need
    out["mean_gain_sr"] = float(np.mean([f["sh"]["pi_un"] - f["sh"]["shrunk_reuse"] for f in fs]))
    out["folds_beat_sr"] = int(sum(f["un_beats_sr"] for f in fs))
    out["P1"] = out["folds_beat_sr"] >= need and out["mean_gain_sr"] >= DEC.G_MEAN_GAIN
    out["P2"] = sum(f["sh"]["pi_un"] >= DEC.G_SHARE_MIN for f in fs) >= need
    out["folds_guar"] = int(sum(f["guar"] for f in fs))
    out["GUAR"] = out["folds_guar"] >= need
    out["folds_beat_q1"] = int(sum(f["un_beats_q1"] for f in fs))
    ps = {k: [] for k in ("sr", "blind", "ni", "q1")}
    stats = {k: [] for k in ps}
    for r in range(N_REP_PS):
        R = pd.concat([pd.DataFrame(f["rows"]) for f in st["folds"] if f["rep"] == r], ignore_index=True)
        W, loc, yr = R.w.values, R["loc"].values, R.year.values
        for k, dv in (("sr", R.r_pi_un - R.r_shrunk_reuse), ("blind", R.r_pi_un - R.r_blind),
                      ("ni", R.r_pi_un - R.r_shrunk_reuse - DEC.G_NI_MARGIN / 100 * R.den), ("q1", R.r_pi_un - R.r_pi_un_q1)):
            p, s_ = boot_p(dv.values, W, loc, yr, rng)
            ps[k].append(p); stats[k].append(s_)
    pm = {k: max(v) for k, v in ps.items()}
    out["p"] = pm
    h = DEC.holm({"H_G1": pm["sr"], "H_G2": pm["blind"]})
    out["G_primary"] = bool(out["R1"] and out["P1"] and out["P2"] and h["H_G1"] and h["H_G2"])
    h2 = DEC.holm({"H_NI": pm["ni"], "H_G2": pm["blind"]})
    out["G_primary_redesign"] = bool(out["R1"] and out["GUAR"] and h2["H_NI"] and h2["H_G2"])
    out["G_FEAT"] = bool(out["folds_beat_q1"] >= need and pm["q1"] <= DEC.G_SEC_ALPHA)
    out["G_NONINF"] = bool(pm["ni"] <= DEC.G_SEC_ALPHA)
    out["mean_share"] = {k: float(np.mean([f["sh"][k] for f in fs])) for k in ARMS}
    out["fold_share_sd"] = {k: float(np.std([f["sh"][k] for f in fs], ddof=1)) for k in ARMS}
    out["mean_gain_q1"] = float(np.mean([f["sh"]["pi_un"] - f["sh"]["pi_un_q1"] for f in fs]))
    return {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in out.items()}


if __name__ == "__main__":
    t_start = time.time()
    tr = load_universe()
    AB = parts_AB(tr)
    print("parts A/B done", round(time.time() - t_start), "s", flush=True)
    with mp.Pool(4) as pool:
        studies = pool.map(run_study, range(N_STUDY + 1), chunksize=1)
    dec = [decide_study(s_) for s_ in studies]
    res = [x for x, s_ in zip(dec, studies) if s_["study"] > 0]
    P_hat = float(np.mean([x["G_primary"] for x in res]))
    P_red = float(np.mean([x["G_primary_redesign"] for x in res]))
    verdict = "UNWINNABLE" if P_hat < 0.10 else ("WEAK" if P_hat < 0.50 else "ADEQUATE")
    out = dict(smoke=SMOKE, partA=AB["A"], partB=AB["B"], info=AB["info"],
               partC=dict(n_studies=N_STUDY, pairs_per_env=PAIRS_PS, boot=B_BOOT, study0_unresampled=dec[0],
                          studies=dec[1:], P_hat_G_primary=P_hat, P_hat_redesign=P_red,
                          P_hat_G_FEAT=float(np.mean([x["G_FEAT"] for x in res])),
                          P_hat_G_NONINF=float(np.mean([x["G_NONINF"] for x in res])),
                          P_components={k: float(np.mean([x[k] for x in res])) for k in ("R1", "P1", "P2", "GUAR")},
                          seconds_per_study=[s_["seconds"] for s_ in studies],
                          n_env_copies=[s_["n_env_copies"] for s_ in studies],
                          solver_last=[s_["folds"][-1]["solver"] for s_ in studies]),
               verdict=verdict, seconds=time.time() - t_start)
    fn = f"{OUT}/g2f_prefreeze_v42{'_smoke' if SMOKE else ''}.json"
    json.dump(out, open(fn, "w"), indent=1, default=float)
    print("verdict", verdict, "P_hat", P_hat, "P_redesign", P_red, "seconds", round(time.time() - t_start))
