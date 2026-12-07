"""H4 of internal/PREREG_v3.md: synthetic context shift, G6 extension.
usage: python3 experiments/paper_pi3_g6.py [--reps 500] [WORLD n ...]      raw: results/paper/raw/pi3_g6_<world>_n<n>.json (cached)
G6 worlds full_rank and rank3_boundary (q = d = 2, known N = 0.05 I), n in {4000, 20000}, 500 replications; rules fixed on the first half: plug-in minimax,
centre (d = 2 closed form, Algorithm 1 line 7), BLUP of an extreme lift of S_eta. A scalar context h ~ N(0,1) scales the loading, G(h) = (1 + 0.5 h) G_0
(noise unscaled). Factual law N(0,1); query law N(0.75, 1) (512 query contexts per replication). Target: the risk under the query law,
R_Q(L) = E_Q[(1 + 0.5 h)^2] <Q_L, Gamma_0> + tr L N L^T with E_Q[(1 + 0.5 h)^2] = 2.140625 (factual: 1.25). Fold B (first half): unweighted set, rule and Y.
Fold C (second half): unweighted Prop 6 bound and the F1 bound (logistic context weights fold-C h vs query h, clip 20, weighted sandwich).
Coverage = P(UCB >= R_Q) at 95 % one-sided (z = 1.645)."""
import sys, os, json, time
sys.path.insert(0, "/home/user/world_models")
import numpy as np
import torch
from scipy.linalg import null_space
torch.set_num_threads(1)
from cwk import pid, kernels as KR, pi_shift as PS
sys.path.insert(0, "/home/user/world_models/experiments")
from paper_pi_g6 import worlds as g6_worlds, blup, NVAR

RAWP = "/home/user/world_models/results/paper/raw"
RULES = ["minimax", "centre", "extreme_lift"]
WORLDS = ["full_rank", "rank3_boundary"]
NS = [4000, 20000]
SLOPE, MQ, NQ = 0.5, 0.75, 512
C_Q = 1 + SLOPE * 2 * MQ + SLOPE ** 2 * (1 + MQ ** 2)          # E_Q (1 + 0.5 h)^2
C_F = 1 + SLOPE ** 2                                             # factual law
Z = 1.645


def simulate(B, n, N, rng, q, d):
    a = rng.uniform(-1, 1, (n, q - 1)); psi = np.c_[np.ones(n), a]
    hh = rng.standard_normal(n)
    xi = rng.standard_normal((n, B.shape[1]))
    Gs = np.einsum("nq,qdr->ndr", psi, B.reshape(q, d, -1)) * (1 + SLOPE * hh)[:, None, None]
    return psi, hh, np.einsum("ndr,nr->nd", Gs, xi) + rng.standard_normal((n, d)) @ np.linalg.cholesky(N).T


def run(name, n, reps, seed0=0):
    q, d, B = g6_worlds()[name]
    N = NVAR * np.eye(d)
    G0 = B @ B.T
    u = np.r_[1.0, 0.6, -0.2][:q]; v = np.r_[1.0, -0.5, 0.3][:q]
    Fs, _ = pid.gen_basis(q, d)
    rng = np.random.default_rng(1000 * seed0 + 17)
    sol = pid.PISolver(q, d, N)
    st = {r: dict(n=0, unw=0, f1=0, unw_strict_factual=0, f1_strict=0, slack_unw=[], slack_f1=[], neff=[], ucb_f1=[], true=[]) for r in RULES}
    h = n // 2
    for rep in range(reps):
        psi, hh, res = simulate(B, n, N, rng, q, d)
        ep = np.arange(n)
        hq = rng.standard_normal(NQ) + MQ
        m1 = pid.moment_regression(psi[:h], res[:h], delta=0.05, N=N)
        Tk = m1["Tn"]
        try:
            sol.set(Tk, 0.0); tau, Gc = sol.completability(); Tc = (Gc + pid.ptrans(Gc, q, d)) / 2
            eta = max(1.05 * tau, m1["eta"]); sol.set(Tk, eta)
            F = Fs[rng.integers(len(Fs))] * rng.choice([-1, 1])
            Gx = sol.support(F, 1)[1]
            Lmm = sol.minimax_rule(u, v)[0]
            Lc = pid.pointwise_d2(Tk, eta, u, v, N, solver=sol, Tc=Tc)["L_c"]
        except RuntimeError:
            continue
        rules = dict(minimax=Lmm, centre=Lc, extreme_lift=blup(Gx, u, v, N, d))
        w, info = PS.context_weights(hh[h:, None], hq[:, None])
        for rn, L in rules.items():
            try:
                Q = pid.Q_of(L, u, v, d)
                Y, _ = sol.dual_certificate(Q)
            except RuntimeError:
                continue
            true_Q = C_Q * float(np.trace((pid.UV(v, d) - L @ pid.UV(u, d)) @ G0 @ (pid.UV(v, d) - L @ pid.UV(u, d)).T)) + float(np.trace(L @ N @ L.T))
            th0, se0, ucb0 = pid.certificate_ucb(Y, L, psi[h:], res[h:], ep[h:], N)
            th1, se1, ucb1 = PS.certificate_ucb_w(Y, L, psi[h:], res[h:], ep[h:], w, N, Z)
            s = st[rn]
            s["n"] += 1; s["unw"] += int(ucb0 >= true_Q); s["f1"] += int(ucb1 >= true_Q)
            s["slack_unw"].append((ucb0 - true_Q) / true_Q); s["slack_f1"].append((ucb1 - true_Q) / true_Q)
            s["neff"].append(info["n_eff"]); s["ucb_f1"].append(ucb1); s["true"].append(true_Q)
            # diagnostic: the unweighted bound against the FACTUAL-law risk (what it estimates)
            true_F = C_F / C_Q * (true_Q - float(np.trace(L @ N @ L.T))) + float(np.trace(L @ N @ L.T))
            s["unw_strict_factual"] += int(ucb0 >= true_F)
    out = dict(world=name, n=n, reps=reps, q=q, d=d, rank=int(np.linalg.matrix_rank(G0)), C_Q=C_Q, C_F=C_F, results={})
    for rn, s in st.items():
        k = max(s["n"], 1)
        out["results"][rn] = dict(n=s["n"], covered_unw=s["unw"], covered_f1=s["f1"], coverage_unw=s["unw"] / k, coverage_f1=s["f1"] / k,
                                  coverage_unw_vs_factual_target=s["unw_strict_factual"] / k, slack_unw_median=float(np.median(s["slack_unw"])), slack_f1_median=float(np.median(s["slack_f1"])),
                                  n_eff_median=float(np.median(s["neff"])), true_risk_query_median=float(np.median(s["true"])))
    return out


if __name__ == "__main__":
    argv = sys.argv[1:]
    reps = int(argv[argv.index("--reps") + 1]) if "--reps" in argv else 500
    names = [a for a in argv if a in WORLDS] or WORLDS
    ns = [int(a) for a in argv if a.isdigit() and int(a) in NS] or NS
    for name in names:
        for n in ns:
            path = f"{RAWP}/pi3_g6_{name}_n{n}.json"
            if os.path.exists(path):
                continue
            t0 = time.time()
            r = run(name, n, reps)
            json.dump(r, open(path, "w"))
            print(f"[pi3 g6] {name} n={n} {time.time() - t0:.0f}s " + " ".join(f"{k}: unw {v['covered_unw']}/{v['n']} f1 {v['covered_f1']}/{v['n']}" for k, v in r["results"].items()), flush=True)
