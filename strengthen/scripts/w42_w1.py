"""W1 finite-n unit (PREREG_v4_2.md section 3). usage: python3 -I w42_w1.py WORLD SEED [--smoke]
-> strengthen/out_v42/w1/<WORLD>_s<SEED>.json. Prints status and timing only.

Factual n = 20 000 (NL3b: nested prefixes 20k / 80k / 320k of one stream), 300 query pairs, truth by 2e5 MC draws per pair
(stream 10 000 + seed), known N. 2-fold CV over the world's bases (loss: held-out MSE of the vech(rho rho^T) entries,
unweighted, off-diagonal once; ties -> smaller q). Arms per basis: blind, reuse, L_id (tau-centre), minimax, zc, oracle;
hh_single (rank 4, 20 restarts: mean) for the lin basis and the CV-selected basis only.
--smoke: n 2 000, 10 pairs, 2e4 MC draws, 2 HH restarts, seed offset 900 (never the confirmatory seeds 10-14).
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/user/world_models")
import numpy as np  # noqa: E402
import genkd as GK  # noqa: E402
import w42_worlds as W  # noqa: E402

WORLD, SEED = sys.argv[1], int(sys.argv[2])
SMOKE = "--smoke" in sys.argv
TIMING = "--timing" in sys.argv          # S-11 timing: full n, 10 pairs, seed offset 950 (never a confirmatory seed)
if SMOKE:
    SEED += 900
if TIMING:
    SEED += 950
OUT = "/home/user/world_models/strengthen/out_v42" + ("_smoke" if SMOKE else "_timing" if TIMING else "") + "/w1"
os.makedirs(OUT, exist_ok=True)
NFACT = 2000 if SMOKE else 20000
NSWEEP = [2000, 4000] if SMOKE else [20000, 80000, 320000]
NPAIR = 10 if (SMOKE or TIMING) else int(os.environ.get("W1_NPAIR", "300"))          # cost rule: 150
NMC = 20000 if (SMOKE or TIMING) else 200000
HH_RESTARTS = 2 if (SMOKE or TIMING) else 20
NWIDTH = 3 if SMOKE else 30
d = W.d
path = f"{OUT}/{WORLD}_s{SEED}.json"
if os.path.exists(path):
    if SMOKE or TIMING:
        os.remove(path)
    else:
        print("REFUSED: output exists (v4.4: confirmatory outputs are never reused or skipped):", path, flush=True); sys.exit(2)
t_start = time.time()
rng = np.random.default_rng(SEED)
ntot = max(NSWEEP) if WORLD == "NL3b" else NFACT
a_all, rho_all = W.sample(WORLD, ntot, rng)
a_f, rho = a_all[:NFACT], rho_all[:NFACT]
bases = W.WORLD_BASES[WORLD]
sup_a = W.draw_actions(WORLD, 2000, np.random.default_rng(55))
iu = np.triu_indices(d)


def vech(r):
    return (r[:, :, None] * r[:, None, :])[:, iu[0], iu[1]]


# ---------------------------------------------------------------------------------------------------------------- CV (A-5)
half = rng.permutation(NFACT) < NFACT // 2
cv = {}
for bn, bf in bases.items():
    m = GK.GenKD(bf(sup_a), d, "known", N0=W.NOISE)
    err = 0.0
    for tr in (half, ~half):
        t, _, _ = m.fit_moments(bf(a_f[tr]), rho[tr])
        H = m.h_of(bf(a_f[~tr]))
        pred = np.einsum("nl,lij->nij", H, t)[:, iu[0], iu[1]]
        err += np.mean((vech(rho[~tr]) - pred) ** 2)
    cv[bn] = float(err / 2)
order = sorted(bases, key=lambda b: (cv[b], bases[b](sup_a[:1]).shape[1]))
best = order[0]

# ---------------------------------------------------------------------------------------------------------------- pairs and truth
pairs = np.stack([W.draw_actions(WORLD, 2, rng) for _ in range(NPAIR)])
xs = np.random.default_rng(10_000 + SEED).standard_normal((NMC, W.R_DIM))
truth = [W.truth_pair(WORLD, a0, a1, xs) for a0, a1 in pairs]
Rbl = np.array([np.trace(C) for K, C, M in truth])
Ror = np.array([W.risk(K @ np.linalg.inv(M), K, C, M) for K, C, M in truth])
Rre = np.array([W.risk(np.eye(d), K, C, M) for K, C, M in truth])


def share(R):
    return float(100 * np.mean(Rbl - np.asarray(R)) / np.mean(Rbl - Ror))


def run_basis(bn, a_fit, rho_fit, want_hh, want_mm=True):
    bf = bases[bn]
    t0 = time.time()
    m = GK.GenKD(bf(sup_a), d, "known", N0=W.NOISE)
    t, eta_n, _ = m.fit_moments(bf(a_fit), rho_fit)
    m.set(t, eta_n)
    ker = m.kerD_basis()
    Gc, Nc = m.centre()
    R = {k: [] for k in ("L_id", "minimax", "zc")}
    rid, rtrue, wid, tmm, nfail = [], [], [], [], [0]
    hh = []
    if want_hh:
        import torch
        from cwk import kernels as KR
        torch.set_num_threads(1)
        psi = bf(a_fit)
        S_ = KR.hh_moments(psi, rho_fit)
        S_[(0, 0)] = S_[(0, 0)] - W.NOISE
        hh = [KR.bm_lift(S_, psi.shape[1], d, 4, restarts=1, seed=1000 * SEED + k)[0] for k in range(HH_RESTARTS)]
        R["hh_single"] = []
    for i, ((a0, a1), (K, C, M)) in enumerate(zip(pairs, truth)):
        u, v = bf(np.array([a0]))[0], bf(np.array([a1]))[0]
        L, ok = m.L_id(u, v, ker=ker)
        R["L_id"].append(W.risk(L, K, C, M))
        rtrue.append(R["L_id"][-1]); rid.append(m.risk(L, Gc, Nc, u, v) + 0.0)
        if want_mm:
            t1 = time.perf_counter()
            try:
                Lm, _ = m.minimax(u, v)
            except RuntimeError:                   # both solvers failed: blind rule, counted (section 2.1 item 6)
                Lm = np.zeros((d, d)); nfail[0] += 1
            tmm.append(time.perf_counter() - t1)
            R["minimax"].append(W.risk(Lm, K, C, M))
            if i < NWIDTH:
                try:
                    lo, hi, _, _ = m.interval(Lm, u, v)
                    wid.append((hi - lo) / np.trace(m.m_of(u, Gc, Nc)))
                except RuntimeError:
                    wid.append(np.inf)
        R["zc"].append(W.risk(m.zc(u, v, ker=ker), K, C, M))
        if hh:
            vals = []
            for G in hh:
                Ga, Gb = np.einsum("q,qdr->dr", u, G), np.einsum("q,qdr->dr", v, G)
                vals.append(W.risk(Gb @ Ga.T @ np.linalg.inv(Ga @ Ga.T + W.NOISE + 1e-6 * np.eye(d)), K, C, M))
            R["hh_single"].append(float(np.mean(vals)))
    # identified risk of L_id at the tau-centre: E||y(a') - L rho(a)||^2 excluding nothing (tr C includes no noise; M does)
    rid = np.array(rid); rtrue = np.array(rtrue)
    rel = (rtrue - rid) / rtrue
    return dict(q=bf(sup_a[:1]).shape[1], r=m.r, ker_dim=len(ker), tau=float(m.tau), eta=float(m.eta_val), eta_n=float(eta_n),
                eta_c=float(m.eta_c_val), minimax_failures=nfail[0], share={k: share(v) for k, v in R.items() if v},
                relerr_abs=float(np.mean(np.abs(rel))), relerr_signed=float(np.mean(rel)), relerr_pairs=rel.tolist(),
                width_median=float(np.median(wid)) if wid else None,
                minimax_ms=dict(mean=1e3 * float(np.mean(tmm)), p90=1e3 * float(np.quantile(tmm, 0.9))) if tmm else None,
                seconds=time.time() - t0)


res = dict(world=WORLD, seed=SEED, smoke=SMOKE, cv=cv, best=best, share_reuse=share(Rre), bases={})
for bn in bases:
    try:
        res["bases"][bn] = run_basis(bn, a_f, rho, want_hh=(bn in (best, W.LIN[WORLD])))
    except RuntimeError as e:          # model-level SDP failure: every arm of the basis is scored as blind (share 0), counted
        res["bases"][bn] = dict(failed=str(e)[:200], q=bases[bn](sup_a[:1]).shape[1], share={k: 0.0 for k in
                                ("L_id", "minimax", "zc", "hh_single")}, relerr_abs=float("nan"), relerr_signed=float("nan"),
                                relerr_pairs=[], width_median=None, minimax_failures=NPAIR, seconds=0.0)
if WORLD == "NL3b":                    # nested n-sweep (A-8): identified-risk error of L_id at each n, same pairs and truth
    res["sweep"] = {}
    for n in NSWEEP:
        b = run_basis("lin2", a_all[:n], rho_all[:n], want_hh=False, want_mm=False)
        res["sweep"][str(n)] = dict(relerr_abs=b["relerr_abs"], relerr_signed=b["relerr_signed"], eta_n=b["eta_n"])
res["solver"] = dict(GK.STATS)
res["seconds"] = time.time() - t_start
json.dump(res, open(path + ".tmp", "w"))
os.replace(path + ".tmp", path)
print(WORLD, SEED, "done", f"{res['seconds']:.0f}s", {b: round(v["seconds"]) for b, v in res["bases"].items()}, flush=True)
