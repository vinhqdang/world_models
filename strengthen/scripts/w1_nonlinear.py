"""W1 go/no-go (strengthen/prereg_w1.txt). usage: python3 w1_nonlinear.py WORLD SEED -> strengthen/out/w1/<WORLD>_s<SEED>.json"""
import sys, os, json, time
sys.path.insert(0, "/home/user/world_models")
import numpy as np, torch
from cwk import pid, kernels as KR

torch.set_num_threads(1)
WORLD, SEED = sys.argv[1], int(sys.argv[2])
EXPLORE = os.environ.get("EXPLORE") == "1"
OUT = "/home/user/world_models/strengthen/out/w1" + ("x" if EXPLORE else ""); os.makedirs(OUT, exist_ok=True)
d = 2; Nn = 0.02 * np.eye(d); NFACT = 20000; NPAIR = 300; NMC = 200000
wr = np.random.default_rng(777)                                   # world constants (fixed across seeds)
W2 = dict(w=wr.normal(0, 2, 6), c=wr.uniform(0, 2 * np.pi, 6), B=wr.standard_normal((6, 2, 3)) / np.sqrt(6))
B3 = wr.standard_normal((3, 2, 3)) / np.sqrt(3) * np.array([1.0, 0.8, 0.6])[:, None, None]
TSD = np.sqrt(np.mean(np.tanh(np.random.default_rng(5).standard_normal(10 ** 6)) ** 2))


def rot(t):
    c, s = np.cos(t), np.sin(t)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def g_fn(a, xi):
    """a (n,), xi (n, r) -> (n, 2)"""
    if WORLD == "NL1":
        D = np.stack([1 + 0.5 * np.sin(np.pi * a), 1 - 0.3 * a], -1)
        out = np.einsum("nij,nj->ni", rot(1.2 * np.tanh(2 * a)), D * xi[:, :2])
        out[:, 0] += 0.5 * a ** 2 * xi[:, 2]
        return out
    if WORLD == "NL2":
        F = np.cos(a[:, None] * W2["w"][None] + W2["c"][None])          # (n, 6)
        return np.einsum("nm,mdr,nr->nd", F, W2["B"], xi)
    if WORLD == "NL3":
        t = np.tanh(xi) / TSD
        P = np.stack([np.ones_like(a), a, a ** 2], -1)
        out = np.einsum("ns,sdr,nr->nd", P, B3, t)
        out[:, 0] += a * xi[:, 0] * xi[:, 1]
        return out
    if WORLD == "NL3b":
        t = np.tanh(xi) / TSD
        P = np.c_[np.ones(len(a)), a]                                     # a is (n, 2) here
        out = np.einsum("ns,sdr,nr->nd", P, B3, t)
        out[:, 0] += a[:, 0] * xi[:, 0] * xi[:, 1]
        return out
    raise KeyError(WORLD)


R_DIM = 3
rffw = np.random.default_rng(99).normal(0, 1.0, 6); rffc = np.random.default_rng(98).uniform(0, 2 * np.pi, 6)
TWO_D = WORLD == "NL3b"
BASES = {"lin": lambda a: np.stack([np.ones_like(a), a], -1),
         "poly2": lambda a: np.stack([a ** k for k in range(3)], -1),
         "poly3": lambda a: np.stack([a ** k for k in range(4)], -1),
         "poly4": lambda a: np.stack([a ** k for k in range(5)], -1),
         "rff6": lambda a: np.c_[np.ones(len(np.atleast_1d(a))), np.sqrt(2) * np.cos(np.atleast_1d(a)[:, None] * rffw + rffc)]}

if TWO_D:
    BASES = {"lin2": lambda a: np.c_[np.ones(len(a)), a]}
t0 = time.time()
rng = np.random.default_rng(SEED)
a_f = rng.uniform(-1, 1, (NFACT, 2)) if TWO_D else rng.uniform(-1, 1, NFACT)
rho = g_fn(a_f, rng.standard_normal((NFACT, R_DIM))) + rng.multivariate_normal(np.zeros(d), Nn, NFACT)
ep = np.arange(NFACT)
# CV of the moment fit
cv = {}
half = rng.permutation(NFACT) < NFACT // 2
iu = np.triu_indices(d)
Yt = (rho[:, :, None] * rho[:, None, :])[:, iu[0], iu[1]]
for bn, bf in BASES.items():
    err = 0.0
    for m in (half, ~half):
        _, Ph = pid._products(bf(a_f[m])); _, Po = pid._products(bf(a_f[~m]))
        beta = np.linalg.lstsq(Ph, Yt[m], rcond=None)[0]
        err += np.mean((Yt[~m] - Po @ beta) ** 2)
    cv[bn] = float(err / 2)
best = min(cv, key=cv.get)
# query pairs and exact-ish truth
pairs = rng.uniform(-1, 1, (NPAIR, 2, 2)) if TWO_D else rng.uniform(-1, 1, (NPAIR, 2))
xs = np.random.default_rng(10_000 + SEED).standard_normal((NMC, R_DIM))
truth = []
for a0, a1 in pairs:
    g0 = g_fn(np.broadcast_to(a0, (NMC,) + np.shape(a0)).copy(), xs); g1 = g_fn(np.broadcast_to(a1, (NMC,) + np.shape(a1)).copy(), xs)
    truth.append((g1.T @ g0 / NMC, g1.T @ g1 / NMC, g0.T @ g0 / NMC + Nn))


def risk(L, K, C, M):
    return float(np.trace(C) - 2 * np.trace(L @ K.T) + np.trace(L @ M @ L.T))


res = dict(world=WORLD, seed=SEED, cv=cv, best=best, bases={})
Rbl = np.array([np.trace(C) for K, C, M in truth])
Ror = np.array([risk(K @ np.linalg.inv(M), K, C, M) for K, C, M in truth])
Rre = np.array([risk(np.eye(d), K, C, M) for K, C, M in truth])
for bn, bf in BASES.items():
    psi = bf(a_f); q = psi.shape[1]
    mr = pid.moment_regression(psi, rho, delta=0.05, episodes=ep, N=Nn)
    T = mr["Tn"]
    solver = pid.PISolver(q, d, Nn)
    solver.set(T, 0.0); tau, Gc = solver.completability()
    Tc = (Gc + pid.ptrans(Gc, q, d)) / 2
    eta = max(1.05 * tau, mr["eta"]); solver.set(T, eta)
    S_ = KR.hh_moments(psi, rho); S_[(0, 0)] = S_[(0, 0)] - Nn
    lifts = [KR.bm_lift(S_, q, d, 4, restarts=1, seed=1000 * SEED + k)[0] for k in range(20)]
    R = {k: [] for k in ["pi_lsym", "pi_centre", "zc", "hh_single"] + (["mintrace"] if EXPLORE else [])}
    if EXPLORE:                                     # EXPLORATORY (not pre-registered): minimum-trace PSD completion of Tc, deterministic rank surrogate
        import cvxpy as cp
        Gv = cp.Variable((q * d, q * d), PSD=True)
        cp.Problem(cp.Minimize(cp.trace(Gv)), [cp.norm((Gv + pid.ptrans_expr(Gv, q, d)) / 2 - Tc, "fro") <= 1.05 * tau + 1e-6 * np.trace(Tc)]).solve(solver=cp.CLARABEL)
        Gmt = (Gv.value + Gv.value.T) / 2
    idr, wid = [], []
    for (a0, a1), (K, C, M) in zip(pairs, truth):
        u, v = bf(np.array([a0]))[0], bf(np.array([a1]))[0]
        U, V = pid.UV(u, d), pid.UV(v, d)
        Ks, Mh = V @ Tc @ U.T, U @ Tc @ U.T + Nn
        Ls = pid.lsym(Ks, Mh)
        try:
            pw = pid.pointwise_d2(T, eta, u, v, Nn, solver=solver, Tc=Tc); Lc = pw["L_c"]; wid.append((pw["delta_plus"] - pw["delta_minus"]) / np.trace(Mh))
        except RuntimeError:
            Lc = Ls; wid.append(np.nan)
        R["pi_lsym"].append(risk(Ls, K, C, M)); R["pi_centre"].append(risk(Lc, K, C, M))
        R["zc"].append(risk(Ks @ np.linalg.inv(Mh), K, C, M))
        if EXPLORE:
            Kt, Mt = V @ Gmt @ U.T, U @ Gmt @ U.T + Nn
            R["mintrace"].append(risk(Kt @ np.linalg.inv(Mt), K, C, M))
        hh = []
        for G in lifts:
            Ga, Gb = np.einsum("q,qdr->dr", u, G), np.einsum("q,qdr->dr", v, G)
            hh.append(risk(Gb @ Ga.T @ np.linalg.inv(Ga @ Ga.T + Nn + 1e-6 * np.eye(d)), K, C, M))
        R["hh_single"].append(float(np.mean(hh)))
        Ch = V @ Tc @ V.T
        idr.append(float(np.trace(Ch) - np.sum(Ls * Ks)))           # identified risk of L_sym (N part: tr C excludes noise; risk includes L N L^T via M)
    share = {k: float(100 * np.mean(Rbl - np.array(v)) / np.mean(Rbl - Ror)) for k, v in R.items()}
    idr = np.array(idr)
    res["bases"][bn] = dict(q=q, tau=float(tau), eta=float(eta), share=share, width_median=float(np.nanmedian(wid)),
                            lsym_risk_true=float(np.mean(R["pi_lsym"])), lsym_risk_identified=float(np.mean(idr)))
res["share_reuse"] = float(100 * np.mean(Rbl - Rre) / np.mean(Rbl - Ror))
res["seconds"] = time.time() - t0
json.dump(res, open(f"{OUT}/{WORLD}_s{SEED}.json", "w"), indent=1)
print(WORLD, SEED, best, {b: {k: round(v, 1) for k, v in e["share"].items()} for b, e in res["bases"].items()}, round(res["share_reuse"], 1), round(res["seconds"]))
