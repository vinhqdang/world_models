"""SUPERSEDED (PREREG_v4_2, review round 2 item N-1): its "shrunk reuse" used the max-min-eigenvalue centre of the q = 1
eta-ball instead of the pre-registered PSD-clip(m0_hat - N_rep), and its verdict rule could not fail (N-2). Kept unchanged
below as the record of the v4.1 check; the v4.2 check is g2f_prefreeze_v42.py.

Pre-freeze checks for PREREG_v4_1.md (section 0.2): G2F model-based worst-case power check and SDP timing.

TRAINING DATA ONLY. Repetition 0 of the primary cross-fitting (fold-assignment seed 5100), fold 0: the 80 % training
environments. No test-environment outcome is read. No rule is evaluated against an observed outcome: every risk printed here is
a model-based functional <Q_L, Gamma> + tr(L N L^T) evaluated over the identified set S built from training second moments.

usage: python3 -I g2f_prefreeze.py  -> strengthen/out_v41_prefreeze/g2f_prefreeze.json (+ printed summary)
The csv is untrusted input; this (trusted) script reads it as data only.
"""
import json
import os
import sys
import time

sys.path.insert(0, "/home/user/world_models/strengthen/scripts")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import cvxpy as cp  # noqa: E402
import genkd as GK  # noqa: E402

OUT = "/home/user/world_models/strengthen/out_v41_prefreeze"
os.makedirs(OUT, exist_ok=True)
CSV = "/home/user/world_models/strengthen/ext/g2f/trait.csv"
TR = ["Yield_Mg_ha", "Grain_Moisture"]
FOLD_SEED, NFOLD, REP_FOLD = 5100, 5, 0
PAIR_SEED = 5900
N_ENV_PC, N_PAIR_ENV = 10, 100            # power-check pair sample: 10 training environments x 100 pairs
d = 2
t_start = time.time()

# ---------------------------------------------------------------------------------------------------------------- data (training only)
df = pd.read_csv(CSV, low_memory=False, usecols=["Env", "Hybrid", "Hybrid_Parent2", "Silk_DAP_days"] + TR)
df = df.dropna(subset=TR).reset_index(drop=True)
envs = np.array(sorted(df.Env.unique()))
fold_of = np.random.default_rng(FOLD_SEED).permutation(len(envs)) % NFOLD
tr_env = set(envs[fold_of != REP_FOLD])
df = df[df.Env.isin(tr_env)].reset_index(drop=True)          # test environments of this fold are dropped here, before anything else
sd = df[TR].std().values
df[TR] = df[TR].values / sd
hy = df.groupby("Hybrid").agg(n_env=("Env", "nunique"), silk=("Silk_DAP_days", "mean"))
hy = hy[(hy.n_env >= 3) & hy.silk.notna()]
hy["m"] = (hy.silk - hy.silk.mean()) / hy.silk.std()
tester = df.groupby("Hybrid").Hybrid_Parent2.first()
hy["s"] = np.where(tester.reindex(hy.index).values == "LH195", 1.0, -1.0)
df = df[df.Hybrid.isin(hy.index)].reset_index(drop=True)
df["m"] = hy.m.reindex(df.Hybrid).values
df["s"] = hy.s.reindex(df.Hybrid).values
Y = df[TR].values
eh = df.groupby(["Hybrid", "Env"])[TR].agg(["sum", "count"])
eh.columns = ["y0s", "y0n", "y1s", "y1n"]
hs = eh.groupby(level=0).sum()
own = eh.reindex(list(zip(df.Hybrid, df.Env))).values
tot = hs.reindex(df.Hybrid).values
mu = np.c_[(tot[:, 0] - own[:, 0]) / np.maximum(tot[:, 1] - own[:, 1], 1), (tot[:, 2] - own[:, 2]) / np.maximum(tot[:, 3] - own[:, 3], 1)]
ok = (tot[:, 1] - own[:, 1]) >= 2
df, Y, mu = df[ok].reset_index(drop=True), Y[ok], mu[ok]
rho = Y - mu
env_code = pd.factorize(df.Env)[0]
dev, dof = [], 0
for _, idx in df.groupby(["Env", "Hybrid"]).indices.items():
    if len(idx) >= 2:
        r_ = rho[idx]; dev.append(r_ - r_.mean(0)); dof += len(idx) - 1
Dv = np.vstack(dev)
N_rep = Dv.T @ Dv / dof
phi1 = np.c_[np.ones(len(df)), df.m.values]
phi2 = np.c_[np.ones(len(df)), df.m.values, df.s.values]
phi0 = np.ones((len(df), 1))
sup1 = np.c_[np.ones(len(hy)), hy.m.values]
sup2 = np.c_[np.ones(len(hy)), hy.m.values, hy.s.values]
t_data = time.time() - t_start

# ---------------------------------------------------------------------------------------------------------------- models
def model(sup, phi, noise):
    m = GK.GenKD(sup, d, noise, N0=N_rep, N_lb=N_rep)
    t, eta_n, _ = m.fit_moments(phi, rho, 0.05, env_code)
    eta = m.set(t, eta_n)
    return m, dict(eta_n=eta_n, tau=m.tau, eta=eta, r=m.r, ker_dim=len(m.kerD_basis()))


t0 = time.time()
M_un1, i_un1 = model(sup1, phi1, "unknown")      # PI-UN primary (1, m)
M_kn1, i_kn1 = model(sup1, phi1, "known")        # KN (1, m)
M_un2, i_un2 = model(sup2, phi2, "unknown")      # secondary (1, m, s)
M_kn2, i_kn2 = model(sup2, phi2, "known")
M_un0, i_un0 = model(np.ones((10, 1)), phi0, "unknown")   # q = 1 PI-UN
M_kn0, i_kn0 = model(np.ones((10, 1)), phi0, "known")     # q = 1 known noise: shrunk reuse
t_models = time.time() - t0
G0c, N0c = M_kn0.centre()
L_sr = G0c @ np.linalg.inv(G0c + N_rep)            # shrunk reuse: BLUP of the common environment effect
L_un0, _ = M_un0.minimax([1.0], [1.0])           # q = 1 PI-UN (pair-independent)

# ---------------------------------------------------------------------------------------------------------------- power-check pairs (training environments)
rng = np.random.default_rng(PAIR_SEED)
envs_pc = rng.choice(sorted(df.Env.unique()), N_ENV_PC, replace=False)
pairs = []
for e in envs_pc:
    sub = df[df.Env == e]
    cnt = sub.Hybrid.value_counts()
    uh = cnt.index.values
    if len(uh) < 3:
        continue
    for _ in range(N_PAIR_ENV):
        ha, hb = rng.choice(uh, 2, replace=False)
        pairs.append((ha, hb, int(cnt[hb])))

TIM = {k: [] for k in ("mm_un1", "mm_kn1", "mm_un2", "mm_kn2", "cert_un1", "interval_un1", "lid_closed")}
rules = {k: [] for k in ("pi_un", "kn_lid", "kn_mm", "lid_un", "sec_pi_un", "sec_kn_lid", "sec_lid_un")}
lid_un_empty = {"primary": 0, "secondary": 0}
UV1, UV2, inv_n = [], [], []
ker_un1, ker_kn1, ker_un2, ker_kn2 = (M.kerD_basis() for M in (M_un1, M_kn1, M_un2, M_kn2))
for k, (ha, hb, nb) in enumerate(pairs):
    u1, v1 = np.array([1, hy.m[ha]]), np.array([1, hy.m[hb]])
    u2, v2 = np.array([1, hy.m[ha], hy.s[ha]]), np.array([1, hy.m[hb], hy.s[hb]])
    UV1.append((u1, v1)); UV2.append((u2, v2)); inv_n.append(1.0 / nb)
    t = time.perf_counter(); L, _ = M_un1.minimax(u1, v1); TIM["mm_un1"].append(time.perf_counter() - t); rules["pi_un"].append(L)
    t = time.perf_counter(); L, _ = M_kn1.minimax(u1, v1); TIM["mm_kn1"].append(time.perf_counter() - t); rules["kn_mm"].append(L)
    t = time.perf_counter(); L, _ = M_un2.minimax(u2, v2); TIM["mm_un2"].append(time.perf_counter() - t); rules["sec_pi_un"].append(L)
    t = time.perf_counter(); M_kn2.minimax(u2, v2); TIM["mm_kn2"].append(time.perf_counter() - t)
    t = time.perf_counter()
    L, _ = M_kn1.L_id(u1, v1, ker=ker_kn1); rules["kn_lid"].append(L)
    TIM["lid_closed"].append(time.perf_counter() - t)
    L, okk = M_un1.L_id(u1, v1, ker=ker_un1); rules["lid_un"].append(L if okk else None); lid_un_empty["primary"] += not okk
    L, _ = M_kn2.L_id(u2, v2, ker=ker_kn2); rules["sec_kn_lid"].append(L)
    L, okk = M_un2.L_id(u2, v2, ker=ker_un2); rules["sec_lid_un"].append(L if okk else None); lid_un_empty["secondary"] += not okk
    if k < 100:
        t = time.perf_counter(); M_un1.certificate(rules["pi_un"][-1], u1, v1); TIM["cert_un1"].append(time.perf_counter() - t)
        t = time.perf_counter(); M_un1.interval(rules["pi_un"][-1], u1, v1); TIM["interval_un1"].append(time.perf_counter() - t)
inv_n = np.array(inv_n)
P = len(pairs)


# ---------------------------------------------------------------------------------------------------------------- aggregate model-based functionals
def agg(Lfun, UVs):
    """mean over pairs of (Q_L, L^T L): R_bar(Gamma, N) = <Qbar, Gamma> + <Wbar, N>."""
    Qb, Wb = 0, 0
    for i, (u, v) in enumerate(UVs):
        L = Lfun(i)
        Qb = Qb + GK.GenKD.Q_of(L, u, v, d)
        Wb = Wb + L.T @ L
    return Qb / len(UVs), Wb / len(UVs)


def frac_range(M, num, den):
    """[min, max] over S_eta of 100 * num/den, num = <A,G> + <B,N>, den = <C,G> + <E,N> + e0*... (Charnes-Cooper); N = Nfix + N'."""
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
        val = GK._solve(prob)
        out.append(100 * sense * val)
    return out


def at_point(num, den, G, N):
    (A, B), (Cg, E, e0) = num, den
    return 100 * (np.sum(A * G) + np.sum(B * N)) / (np.sum(Cg * G) + np.sum(E * N) + e0)


def analyse(M, UVs, rulebook, comparators):
    """Model-based share of each rule and gain over each comparator, over the identified set of M (aggregated over pairs)."""
    Gc, Nc = M.centre()
    Qbl, Wbl = agg(lambda i: np.zeros((d, d)), UVs)
    # denominator: R_blind + mean tr(N - N_rep)/n_a'  (floor uses N_rep)
    den = (Qbl, np.mean(inv_n) * np.eye(d), -np.mean(inv_n) * np.trace(N_rep))
    res = {}
    QW = {name: agg(f, UVs) for name, f in rulebook.items()}
    for name, (Qr, Wr) in QW.items():
        num = (Qbl - Qr, Wbl - Wr)
        rr = frac_range(M, num, den)
        res[f"share[{name}]"] = dict(min=rr[0], max=rr[1], centre=at_point(num, den, Gc, Nc))
    for p_ in rulebook:
        for c_ in comparators:
            if p_ == c_:
                continue
            Qp, Wp = QW[p_]; Qc, Wc = QW[c_]
            num = (Qc - Qp, Wc - Wp)
            rr = frac_range(M, num, den)
            res[f"gain[{p_} - {c_}]"] = dict(min=rr[0], max=rr[1], centre=at_point(num, den, Gc, Nc))
    return res


def lid_or_minimax(name_lid, name_mm):
    return lambda i: rules[name_lid][i] if rules[name_lid][i] is not None else rules[name_mm][i]


book1 = {"pi_un": lambda i: rules["pi_un"][i], "kn_lid": lambda i: rules["kn_lid"][i], "kn_mm": lambda i: rules["kn_mm"][i],
         "lid_un(else pi_un)": lid_or_minimax("lid_un", "pi_un"), "pi_un_q1": lambda i: L_un0, "shrunk_reuse": lambda i: L_sr,
         "reuse": lambda i: np.eye(d), "blind": lambda i: np.zeros((d, d))}
comp = ["blind", "reuse", "shrunk_reuse"]
t0 = time.time()
res1 = analyse(M_un1, UV1, book1, comp)
book2 = {"sec_pi_un": lambda i: rules["sec_pi_un"][i], "sec_kn_lid": lambda i: rules["sec_kn_lid"][i],
         "shrunk_reuse": lambda i: L_sr, "reuse": lambda i: np.eye(d), "blind": lambda i: np.zeros((d, d))}
res2 = analyse(M_un2, UV2, book2, comp)
# the same rules over the KNOWN-noise (A2: N = N_rep) identified set of (1, m): what the criteria look like if A2 holds
res1_kn = analyse(M_kn1, UV1, book1, comp)
t_analysis = time.time() - t0

# ---------------------------------------------------------------------------------------------------------------- timing summary
tim = {k: dict(n=len(v), mean_ms=1e3 * float(np.mean(v)), p90_ms=1e3 * float(np.quantile(v, 0.9)), max_ms=1e3 * float(np.max(v)))
       for k, v in TIM.items() if v}
info = dict(n_train_env=len(tr_env), n_plots_train=int(len(df)), n_hybrids=int(len(hy)), n_pairs=P, envs_pc=[str(e) for e in envs_pc],
            N_rep=N_rep.round(4).tolist(), lid_un_empty=lid_un_empty,
            shrunk_reuse_L=L_sr.round(4).tolist(), pi_un_q1_L=L_un0.round(4).tolist(),
            models=dict(un1=i_un1, kn1=i_kn1, un2=i_un2, kn2=i_kn2, un0=i_un0, kn0=i_kn0),
            frac_tester_LH195=float((hy.s > 0).mean()), solver_stats=dict(GK.STATS),
            seconds=dict(data=t_data, models=t_models, analysis=t_analysis, total=time.time() - t_start))
out = dict(info=info, timing=tim, primary_un=res1, primary_kn_set=res1_kn, secondary_un=res2)
json.dump(out, open(f"{OUT}/g2f_prefreeze.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=lambda x: round(float(x), 3)))
