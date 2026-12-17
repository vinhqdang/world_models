"""W1 population (identification) check with an INDEPENDENT Monte Carlo truth (PREREG_v4_4.md section 3; review round 4, N-3).
Replaces w42_w1_pop.py in the v4.4 confirmatory run. The only change of substance: the truth K, M, C of a pair is computed
from xi draws that are independent of the draws used for the moments (stream 40 000 + seed), so the check no longer
compares the code with its own draws (v4.2 used common random numbers).
usage: python3 -I w44_w1_pop.py {NL3b,NL3} SEED [--smoke | --pilot] -> strengthen/out_v42/w1pop/<WORLD>_s<SEED>.json
  --pilot: full size, seed offset 960 (never a confirmatory seed), output strengthen/out_v44_prefreeze/w1pop_pilot/
  In confirmatory mode an existing output is a refusal (exit 2), never a silent skip.

NL3b uses lin2 (A1 holds) -> N1_pop; NL3 uses poly2 (A1 fails) -> N4_pop.
1. Draw 2e6 (a, xi, nu) (stream 20 000 + seed); m_pop = moment-regression coefficients on h(a).
2. genkd on m_pop with eta = max(1.05 tau, 1e-8) (population mode); tau-centre; L_id per pair; R_id = R(L_id; centre).
3. Truth from INDEPENDENT draws: 2e6 fresh xi draws (stream 40 000 + seed) at the pair's actions give K, M, C, R_true(L_id).
4. relerr = mean over pairs of |R_true - R_id| / R_true; signed = mean over pairs of (R_true - R_id) / R_true. The v4.4 gate uses
   the SIGNED error (PREREG_v4_4 section 3): with independent truth, |.| carries the Monte Carlo noise of the moments
   (about 1 % at 2e6 draws), which common random numbers used to cancel.
5. se by batch means: 20 batches of 1e5 draws, the whole chain (moments from batch b of the moment draws, truth from batch b
   of the independent truth draws) recomputed per batch; se = sd(batch relerr) / sqrt(20), se_signed = sd(batch signed) / sqrt(20).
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
PILOT = "--pilot" in sys.argv            # full size, seed offset 960 (never a confirmatory seed)
if SMOKE:
    SEED += 900
if PILOT:
    SEED += 960
BASIS = {"NL3b": "lin2", "NL3": "poly2"}[WORLD]
NPOP = 20000 if SMOKE else 2_000_000
NB = 4 if SMOKE else 20
NPAIR = 10 if SMOKE else 300
OUT = ("/home/user/world_models/strengthen/out_v44_prefreeze/w1pop_pilot" if PILOT else
       "/home/user/world_models/strengthen/out_v44_smoke/w1pop" if SMOKE else "/home/user/world_models/strengthen/out_v42/w1pop")
os.makedirs(OUT, exist_ok=True)
path = f"{OUT}/{WORLD}_s{SEED}.json"
if os.path.exists(path):
    if SMOKE:
        os.remove(path)
    else:
        print("REFUSED:", path, "exists (outputs are never reused)", flush=True)
        sys.exit(2)
d = W.d
bf = W.WORLD_BASES[WORLD][BASIS] if WORLD in W.WORLD_BASES and BASIS in W.WORLD_BASES[WORLD] else W.BASES_1D[BASIS]
t_start = time.time()
rng = np.random.default_rng(20_000 + SEED)
a = W.draw_actions(WORLD, NPOP, rng)
xi = rng.standard_normal((NPOP, W.R_DIM))
nu = rng.multivariate_normal(np.zeros(d), W.NOISE, NPOP)
xt = np.random.default_rng(40_000 + SEED).standard_normal((NPOP, W.R_DIM))     # independent truth draws (N-3)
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
    xs = xt[sl]                                            # independent of the moment draws xi[sl]
    rel = []
    for a0, a1 in pairs:
        u, v = bf(np.array([a0]))[0], bf(np.array([a1]))[0]
        L, ok = model.L_id(u, v, ker=ker)
        K, C, M = W.truth_pair(WORLD, a0, a1, xs)          # independent Monte Carlo truth
        rt = W.risk(L, K, C, M)
        rid = model.risk(L, Gc, Nc, u, v)
        rel.append((rt - rid) / rt)
    rel = np.array(rel)
    return dict(relerr=float(np.mean(np.abs(rel))), signed=float(np.mean(rel)), tau=float(model.tau), eta=float(model.eta_val))


full = chain(slice(0, NPOP))
bs = NPOP // NB
batches = [chain(slice(b * bs, (b + 1) * bs)) for b in range(NB)]
br = np.array([b["relerr"] for b in batches])
bsig = np.array([b["signed"] for b in batches])
res = dict(world=WORLD, seed=SEED, basis=BASIS, smoke=SMOKE, pilot=PILOT, truth="independent draws (stream 40000 + seed)", n=NPOP, relerr=full["relerr"], signed=full["signed"],
           tau=full["tau"], eta=full["eta"], se=float(br.std(ddof=1) / np.sqrt(NB)), batch_relerr=br.tolist(),
           se_signed=float(bsig.std(ddof=1) / np.sqrt(NB)), batch_signed=bsig.tolist(),
           solver=dict(GK.STATS), seconds=time.time() - t_start)
json.dump(res, open(path + ".tmp", "w"))
os.replace(path + ".tmp", path)
print(WORLD, SEED, "done", f"{res['seconds']:.0f}s", flush=True)
