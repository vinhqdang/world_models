"""W3 synthetic exact-truth check (PREREG_v4_2.md section 5). usage: python3 -I w42_w3synth.py WORLD N [REPS] [--smoke]
-> strengthen/out_v42/w3s/<WORLD>_n<N>.json. Prints status only.

As w3_synth.py (go/no-go), with: worlds gauss, uniform, t3clip (in-model) and misspec (B-3: the loading has an a^2 B_2 term
outside the fitted lin basis, ||B_2||_F = ||B_1||_F, Gaussian drivers); n in {200, 1000, 5000, 20000}; rules L_id (= L_sym under
A1/A2) and lift; 1000 replications; new seed namespace (base seed 2000: rng([2000, world, n, rep])); eta = max(1.05 tau, eta_n).
Coverage event: strict, UCB >= exact population risk. --smoke: 3 replications, base seed 2999.
"""
import json
import os
import sys
import time

sys.path.insert(0, "/home/user/world_models")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
from cwk import pid, pi_arms as PA  # noqa: E402
import bounds as BD  # noqa: E402

WORLD, N = sys.argv[1], int(sys.argv[2])
SMOKE = "--smoke" in sys.argv
REPS = 3 if SMOKE else (int(sys.argv[3]) if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else 1000)
BASE = 2999 if SMOKE else 2000
OUT = "/home/user/world_models/strengthen/out_v42" + ("_smoke" if SMOKE else "") + "/w3s"
os.makedirs(OUT, exist_ok=True)
WID = {"gauss": 0, "uniform": 1, "t3clip": 2, "misspec": 3}[WORLD]
q, d, r = 2, 2, 3
Nn = 0.05 * np.eye(2)
rng0 = np.random.default_rng(12345)                       # world constants as w3_synth.py
B0 = rng0.standard_normal((d, r)) / np.sqrt(r)
B1 = rng0.standard_normal((d, r)) / np.sqrt(r) + 0.8 * np.array([[0, -1], [1, 0]]) @ B0
B2r = np.random.default_rng(54321).standard_normal((d, r))
B2 = B2r / np.linalg.norm(B2r) * np.linalg.norm(B1) if WORLD == "misspec" else np.zeros((d, r))
Bext = np.vstack([B0, B1, B2])
Gamma_ext = Bext @ Bext.T                                 # over phi_ext = (1, a, a^2)
PAIRS = [(u, v) for u, v in zip(np.linspace(-0.9, 0.9, 16), np.linspace(0.9, -0.9, 16)[::-1][np.r_[8:16, 0:8]])]
T7 = np.sqrt(np.mean(np.clip(np.random.default_rng(7).standard_t(3, 10 ** 6), -8, 8) ** 2))


def drivers(n, rng):
    if WORLD in ("gauss", "misspec"):
        return rng.standard_normal((n, r))
    if WORLD == "uniform":
        return rng.uniform(-np.sqrt(3), np.sqrt(3), (n, r))
    return np.clip(rng.standard_t(3, (n, r)), -8, 8) / T7


def sample(n, rng):
    x = rng.uniform(-1, 1, n)
    xi = drivers(n, rng)
    nu = rng.uniform(-1, 1, (n, d)) * np.sqrt(3 * 0.05)
    rho = np.einsum("nq,qdr,nr->nd", np.c_[np.ones(n), x, x ** 2], Bext.reshape(3, d, r), xi) + nu
    return np.c_[np.ones(n), x], rho


def truth(L, a0, a1):
    Q = pid.Q_of(L, np.r_[1, a0, a0 ** 2], np.r_[1, a1, a1 ** 2], d)
    return float(np.sum(Q * Gamma_ext) + np.trace(L @ Nn @ L.T))


def main():
    from w3_unit import design_A, g_terms, g_range
    t0 = time.time()
    path = f"{OUT}/{WORLD}_n{N}.json"
    if os.path.exists(path):
        if not SMOKE:
            print("REFUSED: output exists (v4.4: confirmatory outputs are never reused or skipped):", path, flush=True); sys.exit(2)
        os.remove(path)
    Ainv = np.linalg.inv(design_A(q))
    solver = pid.PISolver(q, d, Nn)
    res = {"L_id": [], "lift": []}
    for rep in range(REPS):
        rng = np.random.default_rng([BASE, WID, N, rep])
        psiB, rhoB = sample(N, rng)
        psiC, rhoC = sample(N, rng)
        mr = pid.moment_regression(psiB, rhoB, delta=0.05, N=Nn)
        T = mr["Tn"]
        solver.set(T, 0.0)
        tau, Gc = solver.completability()
        Tc = (Gc + pid.ptrans(Gc, q, d)) / 2
        eta = max(1.05 * tau, mr["eta"])
        solver.set(T, eta)
        Bnorm = 1.2 * float(np.linalg.norm(rhoB, axis=1).max())
        for rule in res:
            Qs, noiseL, tr_ = [], [], []
            for (a0, a1) in PAIRS:
                u, v = np.r_[1, a0], np.r_[1, a1]
                U, V = pid.UV(u, d), pid.UV(v, d)
                Ks, M = V @ Tc @ U.T, U @ Tc @ U.T + Nn
                if rule == "L_id":
                    L = pid.lsym(Ks, M)
                else:
                    pw = pid.pointwise_d2(T, eta, u, v, Nn, solver=solver, Tc=Tc)
                    L = (Ks + pw["delta_plus"] * pid.J2) @ np.linalg.pinv(M)
                Qs.append(pid.Q_of(L, u, v, d)); noiseL.append(np.trace(L @ Nn @ L.T)); tr_.append(truth(L, a0, a1))
            Qbar = sum(Qs) / len(Qs)
            solver.set(T, eta)
            Y, _ = solver.dual_certificate(Qbar)
            Y = PA.feasible_Y(Y, Qbar, q, d)
            sh = -np.trace(Y[:d, :d] @ Nn) + np.mean(noiseL)
            g = g_terms(Y, psiC, rhoC, Ainv, d)
            lo, hi = g_range(Y, Ainv, d, q, Bnorm)
            R = float(np.mean(tr_))
            ub = {k: fn(g, lo, hi, 0.05) + sh for k, fn in BD.ALL.items()}
            res[rule].append(dict(R=R, ub=ub, exceed=float(np.mean(np.linalg.norm(rhoC, axis=1) > Bnorm)),
                                  g_exceed=int(np.sum(g > hi + 1e-12 * (1 + abs(hi)))),          # v4.4 (PROOF_REVIEW 3.12)
                                  slack_var=float(np.sqrt(np.var(g) * np.log(20) / N)), slack_range=float((hi - lo) * np.log(20) / N)))
    out = {}
    for rule, Lr in res.items():
        R = np.array([e["R"] for e in Lr])
        out[rule] = dict(n=N, world=WORLD, reps=len(Lr), R_mean=float(R.mean()), exceed_mean=float(np.mean([e["exceed"] for e in Lr])),
                         coverage={k: float(np.mean([e["ub"][k] >= e["R"] for e in Lr])) for k in BD.ALL},
                         # v4.4: a replication with a g exceedance counts as not covered (C1 convention, PREREG_v4_4 section 5)
                         coverage_exc={k: float(np.mean([e["ub"][k] >= e["R"] and e["g_exceed"] == 0 for e in Lr])) for k in BD.ALL},
                         g_exceed_reps=int(sum(e["g_exceed"] > 0 for e in Lr)),
                         ratio_median={k: float(np.median([e["ub"][k] / e["R"] for e in Lr])) for k in BD.ALL},
                         ratio_p90={k: float(np.quantile([e["ub"][k] / e["R"] for e in Lr], 0.9)) for k in BD.ALL},
                         slack_var_median=float(np.median([e["slack_var"] for e in Lr])),
                         slack_range_median=float(np.median([e["slack_range"] for e in Lr])))
    out["seconds"] = time.time() - t0
    json.dump(out, open(path + ".tmp", "w"), indent=1)
    os.replace(path + ".tmp", path)
    print(WORLD, N, "done", f"{out['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
