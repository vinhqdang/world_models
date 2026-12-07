"""G6 (internal/THEORY_v2.md 9.7): coverage of the split-sample certificate (Prop 6) for rules whose risk is not identified.
usage: python3 experiments/paper_pi_g6.py [--reps 500] [--n 1000,4000,20000] [WORLD ...]       raw: results/paper/raw/pi_g6_<world>_n<n>.json (cached)
Gaussian worlds (q = d = 2: full rank, rank 3 = truth on the boundary, rank 2 with (C2') failing = sqrt growth; and one q = 3, d = 2 full rank), known N
(variance 0.05 I). Rules fixed on the first half: plug-in minimax (7.1), BLUP of an extreme lift of S_eta, BLUP of a random Burer-Monteiro lift, minimax + 0.5 J.
Reported per (world, rule, n): coverage of the one-sided 95% bound, identification slack (<Y, Gamma_S> + tr L N L^T - R)/R, sampling slack
(UCB - <Y, Gamma_S> - tr L N L^T)/R, in known-N mode and in unknown-N mode (rule of (7.1) with the (3.3) certificate)."""
import sys, os, json, time
sys.path.insert(0, "/home/user/world_models")
import numpy as np
import torch
from scipy.linalg import null_space
torch.set_num_threads(1)
from cwk import pid, kernels as KR

RAWP = "/home/user/world_models/results/paper/raw"
NVAR = 0.05
RULES = ["minimax", "extreme_lift", "bm_lift", "minimax_plus_skew"]


def worlds():
    rng = np.random.default_rng(5)
    F = pid.calA({(0, 1): pid.E0}, 2, 2)
    out = {"full_rank": (2, 2, rng.standard_normal((4, 4))), "rank3_boundary": (2, 2, rng.standard_normal((4, 3)))}
    w, Vv = np.linalg.eigh(F)
    R = np.linalg.qr(rng.standard_normal((2, 2)))[0]
    K = (Vv[:, w > 0] + Vv[:, w < 0] @ R) / np.sqrt(2)
    out["rank2_sqrt_C2p_fails"] = (2, 2, null_space(K.T) @ rng.standard_normal((2, 2)))
    out["q3_full_rank"] = (3, 2, rng.standard_normal((6, 6)))
    return out


def simulate(B, n, N, rng, q, d):
    a = rng.uniform(-1, 1, (n, q - 1)); psi = np.c_[np.ones(n), a]
    xi = rng.standard_normal((n, B.shape[1]))
    Gs = np.einsum("nq,qdr->ndr", psi, B.reshape(q, d, -1))
    return psi, np.einsum("ndr,nr->nd", Gs, xi) + rng.standard_normal((n, d)) @ np.linalg.cholesky(N).T


def blup(Gam, u, v, N, d):
    U, V = pid.UV(u, d), pid.UV(v, d)
    return (V @ Gam @ U.T) @ np.linalg.pinv(U @ Gam @ U.T + N)


def run(name, n, reps, seed0=0):
    q, d, B = worlds()[name]
    N = NVAR * np.eye(d)
    G0 = B @ B.T
    GS0, _ = pid.split(G0, q, d)
    u = np.r_[1.0, 0.6, -0.2][:q]; v = np.r_[1.0, -0.5, 0.3][:q]
    Fs, _ = pid.gen_basis(q, d)
    rng = np.random.default_rng(1000 * seed0 + 17)
    sol_k, sol_u = pid.PISolver(q, d, N), pid.PISolver(q, d, N)
    st = {m: {r: dict(c=0, n=0, ids=[], ss=[]) for r in RULES} for m in ("known", "unknownN")}
    h = n // 2
    for rep in range(reps):
        psi, res = simulate(B, n, N, rng, q, d)
        ep = np.arange(n)
        m1 = pid.moment_regression(psi[:h], res[:h], delta=0.05, N=N)
        Tk, Tu = m1["Tn"], m1["T"]                               # known-N estimate (N subtracted) / unknown-N (raw T_T)
        try:
            sol_k.set(Tk, 0.0); tau_k, _ = sol_k.completability(); eta_k = max(1.05 * tau_k, m1["eta"]); sol_k.set(Tk, eta_k)
            sol_u.set(Tu, 0.0); tau_u, _ = sol_u.completability(); eta_u = max(1.05 * tau_u, m1["eta"]); sol_u.set(Tu, eta_u)
            F = Fs[rng.integers(len(Fs))] * rng.choice([-1, 1])
            Gx = sol_k.support(F, 1)[1]; Gxu = sol_u.support(F, 1, unknown_N=True)[1]
            Lmm = sol_k.minimax_rule(u, v)[0]; Lmm_u = sol_u.minimax_rule(u, v, unknown_N=True)[0]
        except RuntimeError:
            continue
        S1 = m1["S"]
        Gl, _ = KR.bm_lift(S1, q, d, 4, restarts=1, seed=int(rng.integers(1 << 30)))
        Bl = Gl.reshape(q * d, -1); Gbm = Bl @ Bl.T
        sets = {"known": (sol_k, Tk, dict(minimax=Lmm, extreme_lift=blup(Gx, u, v, N, d), bm_lift=blup(Gbm, u, v, N, d), minimax_plus_skew=Lmm + 0.5 * pid.J2), False),
                "unknownN": (sol_u, Tu, dict(minimax=Lmm_u, extreme_lift=blup(Gxu, u, v, 0 * N, d), bm_lift=blup(Gbm, u, v, 0 * N, d), minimax_plus_skew=Lmm_u + 0.5 * pid.J2), True)}
        for mode, (sol, T1, rules, unk) in sets.items():
            for rn, L in rules.items():
                try:
                    Q = pid.Q_of(L, u, v, d)
                    Y, _ = sol.dual_certificate(Q, unknown_N=unk, L=L)
                except RuntimeError:
                    continue
                th, se, ucb = pid.certificate_ucb(Y, L, psi[h:], res[h:], ep[h:], None if unk else N)
                true = pid.risk(L, G0, N, u, v)
                # population value of the functional: known N: <Y, Gamma_S> + tr L N L^T ; unknown N: <Y, Gamma_S + E00 (x) N>
                if unk:
                    popv = float(np.sum(Y * (GS0 + np.kron(np.diag([1.0] + [0.0] * (q - 1)), N))))
                else:
                    popv = float(np.sum(Y * GS0) + np.trace(L @ N @ L.T))
                s = st[mode][rn]
                s["n"] += 1; s["c"] += int(ucb >= true)
                s["ids"].append((popv - true) / true); s["ss"].append((ucb - popv) / true)
    out = dict(world=name, n=n, reps=reps, q=q, d=d, rank=int(np.linalg.matrix_rank(G0)), results={})
    for mode in st:
        out["results"][mode] = {r: dict(n=s["n"], covered=s["c"], coverage=s["c"] / max(s["n"], 1), id_slack_median=float(np.median(s["ids"])) if s["ids"] else None,
                                       id_slack_q05=float(np.quantile(s["ids"], .05)) if s["ids"] else None, sampling_slack_median=float(np.median(s["ss"])) if s["ss"] else None,
                                       sampling_slack_q05=float(np.quantile(s["ss"], .05)) if s["ss"] else None) for r, s in st[mode].items()}
    return out


if __name__ == "__main__":
    argv = sys.argv[1:]
    reps = int(argv[argv.index("--reps") + 1]) if "--reps" in argv else 500
    ns = [int(x) for x in argv[argv.index("--n") + 1].split(",")] if "--n" in argv else [1000, 4000, 20000]
    names = [a for a in argv if a in worlds()] or list(worlds())
    for name in names:
        for n in ns:
            path = f"{RAWP}/pi_g6_{name}_n{n}.json"
            if os.path.exists(path):
                continue
            t0 = time.time()
            r = run(name, n, reps)
            json.dump(r, open(path, "w"))
            print(f"[g6] {name} n={n} {time.time() - t0:.0f}s " + " ".join(f"{m}/{k}:{v['covered']}/{v['n']}" for m, d_ in r["results"].items() for k, v in d_.items()), flush=True)
