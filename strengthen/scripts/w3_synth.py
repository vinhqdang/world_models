"""W3-S (strengthen/prereg_w3.txt): exact-truth synthetic check of the exchangeable finite-sample certificate.
q = d = 2, psi = (1, x), x ~ U[-1, 1]; G(a) = B0 + x B1 (r = 3); drivers gauss / uniform / clipped-t3 (unit variance);
fresh noise uniform with covariance 0.05 I (bounded). Fold B (n points) fixes T^, eta, the rule and Y; fold C (n points) gives the bound.
Truth: R(L; Gamma_0) + tr L N L^T averaged over 16 fixed query pairs (closed form). usage: python3 w3_synth.py WORLD N REPS"""
import sys, json, os, time
sys.path.insert(0, "/home/user/world_models"); sys.path.insert(0, "/home/user/world_models/strengthen/scripts")
import numpy as np
from cwk import pid, pi_arms as PA
import bounds as BD
from w3_unit import design_A, g_terms, g_range

ETA_MODE = os.environ.get("ETA_MODE", "stat")
OUT = "/home/user/world_models/strengthen/out/w3s" + ("" if ETA_MODE == "stat" else "_tight")
os.makedirs(OUT, exist_ok=True)
q, d, r = 2, 2, 3
Nn = 0.05 * np.eye(2)
rng0 = np.random.default_rng(12345)
B0 = rng0.standard_normal((d, r)) / np.sqrt(r)
B1 = rng0.standard_normal((d, r)) / np.sqrt(r) + 0.8 * np.array([[0, -1], [1, 0]]) @ B0
Bst = np.vstack([B0, B1])
Gamma0 = Bst @ Bst.T
PAIRS = [(u, v) for u, v in zip(np.linspace(-0.9, 0.9, 16), np.linspace(0.9, -0.9, 16)[::-1][np.r_[8:16, 0:8]])]


def drivers(world, n, rng):
    if world == "gauss":
        return rng.standard_normal((n, r))
    if world == "uniform":
        return rng.uniform(-np.sqrt(3), np.sqrt(3), (n, r))
    if world == "t3clip":
        z = np.clip(rng.standard_t(3, (n, r)), -8, 8)
        return z / np.sqrt(np.mean(np.clip(np.random.default_rng(7).standard_t(3, 10 ** 6), -8, 8) ** 2))
    raise KeyError(world)


def sample(world, n, rng):
    x = rng.uniform(-1, 1, n)
    psi = np.c_[np.ones(n), x]
    xi = drivers(world, n, rng)
    nu = rng.uniform(-1, 1, (n, d)) * np.sqrt(3 * 0.05)
    rho = np.einsum("nq,qdr,nr->nd", psi, Bst.reshape(q, d, r), xi) + nu
    return psi, rho


def run(world, n, reps):
    Ainv = np.linalg.inv(design_A(q))
    solver = pid.PISolver(q, d, Nn)
    res = {"lsym": [], "lift": []}
    for rep in range(reps):
        rng = np.random.default_rng(10_000 * n + rep + {"gauss": 0, "uniform": 1, "t3clip": 2}[world] * 10 ** 7)
        psiB, rhoB = sample(world, n, rng)
        psiC, rhoC = sample(world, n, rng)
        mr = pid.moment_regression(psiB, rhoB, delta=0.05, N=Nn)
        T = mr["Tn"]
        solver.set(T, 0.0)
        tau, Gc = solver.completability()
        Tc = (Gc + pid.ptrans(Gc, q, d)) / 2
        eta = max(1.05 * tau, mr["eta"]) if ETA_MODE == "stat" else 1.05 * tau + 1e-3 * np.trace(T) / (q * d)
        solver.set(T, eta)
        Bnorm = 1.2 * float(np.linalg.norm(rhoB, axis=1).max())
        for rule in res:
            Qs, noiseL, truth = [], [], []
            for (a0, a1) in PAIRS:
                u, v = np.r_[1, a0], np.r_[1, a1]
                U, V = pid.UV(u, d), pid.UV(v, d)
                Ks, M = V @ Tc @ U.T, U @ Tc @ U.T + Nn
                if rule == "lsym":
                    L = pid.lsym(Ks, M)
                else:
                    pw = pid.pointwise_d2(T, eta, u, v, Nn, solver=solver, Tc=Tc)
                    L = (Ks + pw["delta_plus"] * pid.J2) @ np.linalg.pinv(M)
                Q = pid.Q_of(L, u, v, d)
                Qs.append(Q); noiseL.append(np.trace(L @ Nn @ L.T))
                truth.append(np.sum(Q * Gamma0) + np.trace(L @ Nn @ L.T))
            Qbar = sum(Qs) / len(Qs)
            solver.set(T, eta)
            Y, _ = solver.dual_certificate(Qbar)
            Y = PA.feasible_Y(Y, Qbar, q, d)
            shift = -np.trace(Y[:d, :d] @ Nn) + np.mean(noiseL)
            g = g_terms(Y, psiC, rhoC, Ainv, d)
            lo, hi = g_range(Y, Ainv, d, q, Bnorm)
            R = float(np.mean(truth))
            ub = {k: fn(g, lo, hi, 0.05) + shift for k, fn in BD.ALL.items()}
            res[rule].append(dict(R=R, ub=ub, exceed=float(np.mean(np.linalg.norm(rhoC, axis=1) > Bnorm)), pop=float(np.sum(Y * (Gamma0 + np.kron(np.diag([1, 0]), Nn))) + shift)))
    out = {}
    for rule, L in res.items():
        R = np.array([e["R"] for e in L])
        out[rule] = dict(n=n, world=world, reps=len(L), R_mean=float(R.mean()), exceed_mean=float(np.mean([e["exceed"] for e in L])),
                         pop_bound_over_R=float(np.median([e["pop"] / e["R"] for e in L])),
                         coverage={k: float(np.mean([e["ub"][k] >= e["R"] for e in L])) for k in BD.ALL},
                         ratio_median={k: float(np.median([e["ub"][k] / e["R"] for e in L])) for k in BD.ALL})
    json.dump(out, open(f"{OUT}/{world}_n{n}.json", "w"), indent=1)
    print(world, n, json.dumps({k: v["coverage"] for k, v in out.items()}), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
