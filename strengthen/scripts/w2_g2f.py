"""W2 go/no-go on G2F (strengthen/prereg_w2.txt). usage: python3 -I w2_g2f.py SEED  -> strengthen/out/w2/g2f_s<SEED>.json
The csv is untrusted input; this script (trusted) reads it as data only."""
import sys, json, os, time
sys.path.insert(0, "/home/user/world_models")
import numpy as np, pandas as pd
import torch
from cwk import pid, kernels as KR

torch.set_num_threads(1)
SEED = int(sys.argv[1])
OUT = "/home/user/world_models/strengthen/out/w2"; os.makedirs(OUT, exist_ok=True)
CSV = "/home/user/world_models/strengthen/ext/g2f/trait.csv"
TR = ["Yield_Mg_ha", "Grain_Moisture"]
q, d = 3, 2
t0 = time.time()
df = pd.read_csv(CSV, low_memory=False, usecols=["Env", "Hybrid", "Hybrid_Parent2", "Silk_DAP_days"] + TR)
df = df.dropna(subset=TR).reset_index(drop=True)
rng = np.random.default_rng(SEED)
envs = np.array(sorted(df.Env.unique()))
perm = rng.permutation(len(envs)); ntr = int(0.7 * len(envs))
tr_env, te_env = set(envs[perm[:ntr]]), set(envs[perm[ntr:]])
df["train"] = df.Env.isin(tr_env)
tr = df[df.train]
sd = tr[TR].std().values
df[TR] = df[TR].values / sd
tr = df[df.train]
# hybrid features from training environments only
hy = tr.groupby("Hybrid").agg(n_env=("Env", "nunique"), silk=("Silk_DAP_days", "mean"))
hy = hy[(hy.n_env >= 3) & hy.silk.notna()]
hy["m"] = (hy.silk - hy.silk.mean()) / hy.silk.std()
tester = df.groupby("Hybrid").Hybrid_Parent2.first()
hy["s"] = np.where(tester.reindex(hy.index).values == "LH195", 1.0, -1.0)
df = df[df.Hybrid.isin(hy.index)].reset_index(drop=True)
df["m"] = hy.m.reindex(df.Hybrid).values; df["s"] = hy.s.reindex(df.Hybrid).values
Y = df[TR].values
# hybrid mean: leave-one-environment-out on training plots, full training mean for test plots
eh = df.groupby(["Hybrid", "Env"])[TR].agg(["sum", "count"])
eh.columns = ["y0s", "y0n", "y1s", "y1n"]
tre = eh.reset_index(); tre = tre[tre.Env.isin(tr_env)]
hs = tre.groupby("Hybrid")[["y0s", "y0n", "y1s", "y1n"]].sum()
key = list(zip(df.Hybrid, df.Env))
own = eh.reindex(key)[["y0s", "y0n", "y1s", "y1n"]].values
tot = hs.reindex(df.Hybrid).values
istr = df.train.values
mu = np.zeros_like(Y)
for c, (si, ni) in enumerate([(0, 1), (2, 3)]):
    num = tot[:, si] - np.where(istr, own[:, si], 0); den = tot[:, ni] - np.where(istr, own[:, ni], 0)
    mu[:, c] = num / np.maximum(den, 1)
ok = np.isfinite(mu).all(1) & (np.where(istr, tot[:, 1] - own[:, 1], tot[:, 1]) >= 2)
df, Y, mu = df[ok].reset_index(drop=True), Y[ok], mu[ok]
rho = Y - mu
psi = np.c_[np.ones(len(df)), df.m.values, df.s.values]
istr = df.train.values
# noise covariance from replicate plots (same env, same hybrid), pooled, training envs
g = df[istr].groupby(["Env", "Hybrid"])
dev, dof = [], 0
for _, idx in g.indices.items():
    if len(idx) >= 2:
        r_ = rho[np.flatnonzero(istr)[idx]]; dev.append(r_ - r_.mean(0)); dof += len(idx) - 1
Dv = np.vstack(dev); Nn = Dv.T @ Dv / dof
# factual moments: per-plot rho rho^T only (no cross-hybrid products), clustered by environment
env_code = pd.factorize(df.Env)[0]
psiT, rhoT, epT = psi[istr], rho[istr], env_code[istr]
mr = pid.moment_regression(psiT, rhoT, delta=0.05, episodes=epT, N=Nn)
T = mr["Tn"]
solver = pid.PISolver(q, d, Nn)
solver.set(T, 0.0)
tau, Gc = solver.completability()
Tc = (Gc + pid.ptrans(Gc, q, d)) / 2
eta = max(1.05 * tau, mr["eta"])
solver.set(T, eta)
# oracle (privileged): full Gamma from cross-hybrid products within training environments
rng2 = np.random.default_rng(100 + SEED)
Xs, Ps = [], []
dtr = df[istr]
for e, idx in dtr.groupby("Env").indices.items():
    ii = np.flatnonzero(istr)[idx]
    hyb = df.Hybrid.values[ii]
    if len(ii) < 4:
        continue
    for _ in range(300):
        i, j = rng2.choice(ii, 2, replace=False)
        if hyb[np.searchsorted(ii, i)] == hyb[np.searchsorted(ii, j)]:
            continue
        Xs.append(np.kron(psi[j], psi[i]))                 # E[rho_j rho_i^T] = sum_{s,t} psi_j,s psi_i,t Gamma_st
        Ps.append(np.outer(rho[j], rho[i]).ravel())
Xs, Ps = np.array(Xs), np.array(Ps)
coef = np.linalg.lstsq(Xs, Ps, rcond=None)[0]           # (q*q, d*d)
Gor = np.zeros((q * d, q * d))
for s_ in range(q):
    for t_ in range(q):
        Gor[s_ * d:(s_ + 1) * d, t_ * d:(t_ + 1) * d] = coef[s_ * q + t_].reshape(d, d)
Gor = (Gor + Gor.T) / 2 if False else Gor
# Burer-Monteiro lifts (HH), N subtracted
S_ = KR.hh_moments(psiT, rhoT)
S_[(0, 0)] = S_[(0, 0)] - Nn
lifts = []
for k in range(20):
    G, lossk = KR.bm_lift(S_, q, d, 4, restarts=1, seed=1000 * SEED + k)
    lifts.append((G, lossk))
best4 = [min(lifts[4 * j:4 * j + 4], key=lambda z: z[1])[0] for j in range(5)]
# test pairs
te = np.flatnonzero(~istr)
rows = []
for e, idx in df[~istr].groupby("Env").indices.items():
    ii = te[idx]
    hyb = df.Hybrid.values[ii]
    uh = np.unique(hyb)
    if len(uh) < 3:
        continue
    for _ in range(200):
        ha, hb = rng.choice(uh, 2, replace=False)
        ia = rng.choice(ii[hyb == ha]); ib = ii[hyb == hb]
        rows.append((e, ia, ib))
arms = ["blind", "reuse", "pi_lsym", "pi_centre", "zc", "oracle", "hh_best4"] + [f"hh_single_{k}" for k in range(20)]
loss = {a: [] for a in arms}; floor = []; widths = []; inside = []
for e, ia, ib in rows:
    u, v = psi[ia], psi[ib[0]]
    U, V = pid.UV(u, d), pid.UV(v, d)
    Ks, M = V @ Tc @ U.T, U @ Tc @ U.T + Nn
    pw = pid.pointwise_d2(T, eta, u, v, Nn, solver=solver, Tc=Tc)
    Ko, Mo = V @ Gor @ U.T, U @ Gor @ U.T + Nn
    L = dict(blind=np.zeros((d, d)), reuse=np.eye(d), pi_lsym=pid.lsym(Ks, M), pi_centre=pw["L_c"], zc=Ks @ np.linalg.inv(M),
             oracle=Ko @ np.linalg.inv(Mo))
    for k, (G, _) in enumerate(lifts + [(b, 0) for b in best4]):
        Ga, Gb = np.einsum("q,qdr->dr", u, G), np.einsum("q,qdr->dr", v, G)
        Lk = Gb @ Ga.T @ np.linalg.inv(Ga @ Ga.T + Nn + 1e-6 * np.eye(d))
        if k < 20:
            L[f"hh_single_{k}"] = Lk
        else:
            L.setdefault("_b4", []).append(Lk)
    truth = rho[ib].mean(0)
    for a in arms:
        if a == "hh_best4":
            loss[a].append(np.mean([np.sum((truth - Lk @ rho[ia]) ** 2) for Lk in L["_b4"]]))
        else:
            loss[a].append(np.sum((truth - L[a] @ rho[ia]) ** 2))
    floor.append(np.trace(Nn) / len(ib))
    widths.append((pw["delta_plus"] - pw["delta_minus"]) / np.trace(M))
    Dor = 0.5 * np.sum(pid.J2 * (Ko - Ko.T)) / 2           # skew coordinate: K_skew = delta J
    inside.append(pw["delta_minus"] - 1e-9 <= Dor <= pw["delta_plus"] + 1e-9)
R = {a: float(np.mean(v)) for a, v in loss.items()}
Rf = float(np.mean(floor))
share = {a: 100 * (R["blind"] - R[a]) / (R["blind"] - Rf) for a in arms}
hs_ = [share[f"hh_single_{k}"] for k in range(20)]
out = dict(seed=SEED, n_train_env=len(tr_env), n_test_env=len(te_env), n_plots_train=int(istr.sum()), n_pairs=len(rows), N=Nn.tolist(),
           tau=float(tau), eta=float(eta), lam_min_T=float(np.linalg.eigvalsh(T).min()), risk=R, floor=Rf, share=share,
           hh_single_mean=float(np.mean(hs_)), hh_single_min=float(np.min(hs_)), hh_single_max=float(np.max(hs_)),
           width_median=float(np.median(widths)), oracle_inside=float(np.mean(inside)),
           oracle_minus_T_sym=float(np.linalg.norm((Gor + pid.ptrans(Gor, q, d)) / 2 - Tc) / np.linalg.norm(Tc)),
           seconds=time.time() - t0)
json.dump(out, open(f"{OUT}/g2f_s{SEED}.json", "w"), indent=1)
print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in out.items() if k not in ("risk", "share", "N")}))
print({k: round(v, 1) for k, v in share.items() if not k.startswith("hh_single_")})
