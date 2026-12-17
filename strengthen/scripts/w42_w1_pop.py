"""W1 population (identification) check, the HOLD gate (PREREG_v4_2.md section 3, B-2).
usage: python3 -I w42_w1_pop.py {NL3b,NL3} SEED [--smoke] -> strengthen/out_v42/w1pop/<WORLD>_s<SEED>.json

NL3b uses lin2 (A1 holds) -> N1_pop; NL3 uses poly2 (A1 fails) -> N4_pop.
1. Draw 2e6 (a, xi, nu) (stream 20 000 + seed); m_pop = moment-regression coefficients on h(a).
2. genkd on m_pop with eta = max(1.05 tau, 1e-8) (population mode); tau-centre; L_id per pair; R_id = R(L_id; centre).
3. Truth with common random numbers: the SAME 2e6 xi draws at the pair's actions give K, M, C and R_true(L_id).
4. relerr = mean over pairs of |R_true - R_id| / R_true (also signed).
5. se by batch means: 20 batches of 1e5 draws, the whole chain recomputed per batch; se = sd(batch relerr) / sqrt(20).
The query pairs (300) are drawn from stream 30 000 + seed.
--smoke: 2e4 draws, 4 batches, 10 pairs, seed offset 900.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import genkd as GK  # noqa: E402
import w42_worlds as W  # noqa: E402

WORLD, SEED = sys.argv[1], int(sys.argv[2])
SMOKE = "--smoke" in sys.argv
TIMING = "--timing" in sys.argv          # S-11: full size, seed offset 950 (never a confirmatory seed)
if SMOKE:
    SEED += 900
if TIMING:
    SEED += 950
BASIS = {"NL3b": "lin2", "NL3": "poly2"}[WORLD]
NPOP = 20000 if SMOKE else 2_000_000
NB = 4 if SMOKE else 20
NPAIR = 10 if SMOKE else 300
OUT = "/home/user/world_models/strengthen/out_v42" + ("_smoke" if SMOKE else "_timing" if TIMING else "") + "/w1pop"
os.makedirs(OUT, exist_ok=True)
path = f"{OUT}/{WORLD}_s{SEED}.json"
if os.path.exists(path):
    print(path, "exists"); sys.exit(0)
d = W.d
bf = W.WORLD_BASES[WORLD][BASIS] if WORLD in W.WORLD_BASES and BASIS in W.WORLD_BASES[WORLD] else W.BASES_1D[BASIS]
t_start = time.time()
rng = np.random.default_rng(20_000 + SEED)
a = W.draw_actions(WORLD, NPOP, rng)
xi = rng.standard_normal((NPOP, W.R_DIM))
nu = rng.multivariate_normal(np.zeros(d), W.NOISE, NPOP)
pairs = np.stack([W.draw_actions(WORLD, 2, np.random.default_rng(30_000 + SEED + 7919 * i)) for i in range(NPAIR)])
sup_a = W.draw_actions(WORLD, 2000, np.random.default_rng(55))
model = GK.GenKD(bf(sup_a), d, "known", N0=W.NOISE)
iu = np.triu_indices(d)


def moments(sl):
    """population-mode moment regression (no covariance needed): least squares of vech(rho rho^T) on h(a)."""
    rho = W.g_fn(WORLD, a[sl], xi[sl]) + nu[sl]
    H = model.h_of(bf(a[sl]))
    Y = (rho[:, :, None] * rho[:, None, :])[:, iu[0], iu[1]]
    B = np.linalg.lstsq(H, Y, rcond=None)[0]
    t = np.zeros((model.r, d, d))
    for l in range(model.r):
        M_ = np.zeros((d, d)); M_[iu] = B[l]
        t[l] = M_ + M_.T - np.diag(np.diag(M_))
    return t


def chain(sl):
    t = moments(sl)
    model.set(t, 0.0)                       # population mode: eta = max(1.05 tau, 1e-8)
    ker = model.kerD_basis()
    Gc, Nc = model.centre()
    xs = xi[sl]
    rel = []
    for a0, a1 in pairs:
        u, v = bf(np.array([a0]))[0], bf(np.array([a1]))[0]
        L, ok = model.L_id(u, v, ker=ker)
        K, C, M = W.truth_pair(WORLD, a0, a1, xs)          # common random numbers: the same xi draws
        rt = W.risk(L, K, C, M)
        rid = model.risk(L, Gc, Nc, u, v)
        rel.append((rt - rid) / rt)
    rel = np.array(rel)
    return dict(relerr=float(np.mean(np.abs(rel))), signed=float(np.mean(rel)), tau=float(model.tau), eta=float(model.eta_val))


full = chain(slice(0, NPOP))
bs = NPOP // NB
batches = [chain(slice(b * bs, (b + 1) * bs)) for b in range(NB)]
br = np.array([b["relerr"] for b in batches])
res = dict(world=WORLD, seed=SEED, basis=BASIS, smoke=SMOKE, n=NPOP, relerr=full["relerr"], signed=full["signed"],
           tau=full["tau"], eta=full["eta"], se=float(br.std(ddof=1) / np.sqrt(NB)), batch_relerr=br.tolist(),
           solver=dict(GK.STATS), seconds=time.time() - t_start)
json.dump(res, open(path + ".tmp", "w"))
os.replace(path + ".tmp", path)
print(WORLD, SEED, "done", f"{res['seconds']:.0f}s", flush=True)
