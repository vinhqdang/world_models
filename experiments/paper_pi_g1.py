"""G1 (internal/THEORY_v2.md 9.2): synthetic worlds of paper_r5.py. Population formulas vs measured risks; PI rules; 20 single restarts.
usage: python3 experiments/paper_pi_g1.py [--seeds 3] [--queries 3000]     raw: results/paper/raw/pi_g1_<world>_s<seed>.json (cached)
Data generation is identical to paper_r5.run_world (n 200000, test 40000, noise 0.05, uniform drivers, psi = (1, x1, x2)); test pairs are
subsampled (``--queries``) because the PI rules need two small SDPs per query."""
import sys, os, json, time
sys.path.insert(0, "/home/user/world_models"); sys.path.insert(0, "/home/user/world_models/experiments")
import numpy as np
import torch
torch.set_num_threads(1)
from paper_common import RAWP, PAPER
from paper_r5 import WORLDS, psi as PSI, NOISE
from cwk import kernels as KR, pid

q, d = 3, 2
N = NOISE ** 2 * np.eye(2)
NREST = 20


def blup_L(Gamma, U, V, N):
    """BLUP matrix K M^{-1} of a lift Gamma (n x n) for batched (U, V): returns (B, d, d)."""
    M = np.einsum("bin,nm,bjm->bij", U, Gamma, U) + N
    K = np.einsum("bin,nm,bjm->bij", V, Gamma, U)
    return K @ np.linalg.inv(M)


def uv_batch(P):
    Pq = P.shape[1]
    return np.einsum("bq,de->bdqe", P, np.eye(d)).reshape(len(P), d, Pq * d)


def run(name, seed, nq, log=print):
    Gf, r_true = WORLDS[name]
    rng = np.random.default_rng(100 + seed)
    n, nt = 200000, 40000
    x = rng.uniform(-1, 1, (n, 2)); xi = rng.uniform(-np.sqrt(3), np.sqrt(3), (n, r_true))
    r = np.einsum("bdr,br->bd", Gf(x), xi) + NOISE * rng.standard_normal((n, d))
    xt, xt2 = rng.uniform(-1, 1, (nt, 2)), rng.uniform(-1, 1, (nt, 2)); xit = rng.uniform(-np.sqrt(3), np.sqrt(3), (nt, r_true))
    rt = np.einsum("bdr,br->bd", Gf(xt), xit) + NOISE * rng.standard_normal((nt, d)); tgt = np.einsum("bdr,br->bd", Gf(xt2), xit)
    sel = np.random.default_rng(7).choice(nt, nq, replace=False)
    xt, xt2, rt, tgt = xt[sel], xt2[sel], rt[sel], tgt[sel]
    Pu, Pv = PSI(xt), PSI(xt2)
    U, V = uv_batch(Pu), uv_batch(Pv)
    den = ((tgt - tgt.mean(0)) ** 2).sum()
    meas = lambda Lb: float(((tgt - np.einsum("bij,bj->bi", Lb, rt)) ** 2).sum())
    R2 = lambda tot: round(100 * (1 - tot / den), 3)
    # truth
    Bf = np.zeros((q * d, 0))
    Gt = Gf(np.array([[0.0, 0.0]]))                        # shape probe only
    # exact Gamma0 from the generating loadings (coefficient covariance of xi: unit variance drivers)
    def true_Gamma():
        Bq = np.zeros((q, d, r_true))
        # loadings are G(x) = sum_j psi_j(x) B_j: recover B_j by evaluating G at psi basis points
        G0 = Gf(np.zeros((1, 2)))[0]
        Bq[0] = G0
        for j in (1, 2):
            e = np.zeros((1, 2)); e[0, j - 1] = 1.0
            Bq[j] = Gf(e)[0] - G0
        Bq2 = Bq.reshape(q * d, r_true)
        return Bq2 @ Bq2.T
    G0 = true_Gamma()
    GS0, A0 = pid.split(G0, q, d)
    out = dict(world=name, seed=seed, r_true=r_true, nq=nq)
    L_or = blup_L(G0, U, V, N)
    out["oracle"] = R2(meas(L_or))
    out["rr"] = R2(meas(np.broadcast_to(np.eye(d), (nq, d, d))))
    out["blind"] = R2(meas(np.zeros((nq, d, d))))
    # estimated T
    mr = pid.moment_regression(PSI(x), r, delta=0.05, N=N)
    T = mr["Tn"]
    solver = pid.PISolver(q, d, N)
    solver.set(T, 0.0); tau, _ = solver.completability()
    _, Tc = pid.completability(T, q, d)
    eta = max(1.05 * tau, mr["eta"])
    eta_s = 1.05 * tau + 1e-3 * float(np.trace(T) / (q * d))          # exploratory small-eta variant (the development pilot's choice)
    out["eta_small"] = float(eta_s)
    out.update(tau=float(tau), eta=float(eta), eta_n=mr["eta"], lam_min_T=float(np.linalg.eigvalsh(T).min()),
               scale=float(np.trace(T) / (q * d)), lam_min_T_scaled=float(np.linalg.eigvalsh(T).min() / (np.trace(T) / (q * d))),
               lam_min_T_true=float(np.linalg.eigvalsh(GS0).min()))
    solver.set(T, eta)
    # box of S_eta in scaled alpha coordinates + true alpha
    Fs, idx = pid.gen_basis(q, d)
    box, a_true = [], []
    for F in Fs:
        nr = np.sum(F * F)
        box.append([solver.support(F, -1)[0] / nr, solver.support(F, 1)[0] / nr]); a_true.append(float(np.sum(A0 * F) / nr))
    solver_s = pid.PISolver(q, d, N); solver_s.set(T, eta_s)
    out["box_alpha_small"] = [[solver_s.support(F, -1)[0] / np.sum(F * F), solver_s.support(F, 1)[0] / np.sum(F * F)] for F in Fs]
    out["box_alpha"], out["alpha_true"], out["box_pairs"] = box, a_true, [list(i) for i in idx]
    # population box (exact Gamma_S, eta = 0)
    ps = pid.PISolver(q, d, N); ps.set(GS0, 0.0)
    out["box_alpha_pop"] = [[ps.support(F, -1)[0] / np.sum(F * F), ps.support(F, 1)[0] / np.sum(F * F)] for F in Fs]
    # PI rules per query (estimated set) and population PI rules (exact set)
    t0 = time.time()
    rules = {k: np.zeros((nq, d, d)) for k in ("pi_minimax", "pi_minimax_cf", "pi_centre", "pi_lsym", "pi_minimax_s", "pi_centre_s")}
    solver_s = pid.PISolver(q, d, N); solver_s.set(T, eta_s)
    prules = {k: np.zeros((nq, d, d)) for k in ("pop_minimax", "pop_centre", "pop_lsym", "pop_worst_lift", "pop_A0")}
    wid = np.zeros(nq)
    for i in range(nq):
        u, v = Pu[i], Pv[i]
        pw = pid.pointwise_d2(T, eta, u, v, N, solver=solver, Tc=Tc)
        rules["pi_minimax_cf"][i], rules["pi_centre"][i], rules["pi_lsym"][i] = pw["L_mm"], pw["L_c"], pw["L_sym"]
        rules["pi_minimax"][i] = solver.minimax_rule(u, v)[0]
        rules["pi_minimax_s"][i] = solver_s.minimax_rule(u, v)[0]
        rules["pi_centre_s"][i] = pid.pointwise_d2(T, eta_s, u, v, N, solver=solver_s, Tc=Tc)["L_c"]
        wid[i] = (pw["delta_plus"] - pw["delta_minus"]) * np.sqrt(np.trace(np.linalg.pinv(pw["M"])))
        pp = pid.pointwise_d2(GS0, 0.0, u, v, N, solver=ps)
        Ks, M = pp["Ks"], pp["M"]; Mi = np.linalg.pinv(M)
        K0 = pid.UV(v, d) @ G0 @ pid.UV(u, d).T; d0 = np.sum((K0 - Ks) * pid.J2) / 2
        far = pp["delta_minus"] if abs(pp["delta_minus"] - d0) > abs(pp["delta_plus"] - d0) else pp["delta_plus"]
        prules["pop_minimax"][i], prules["pop_centre"][i], prules["pop_lsym"][i] = pp["L_mm"], pp["L_c"], pp["L_sym"]
        prules["pop_worst_lift"][i] = (Ks + far * pid.J2) @ Mi; prules["pop_A0"][i] = Ks @ Mi
    out["seconds_rules"] = time.time() - t0
    out["median_diam_M"] = float(np.median(wid))
    arms = {**rules, "reuse": np.broadcast_to(np.eye(d), (nq, d, d)), "blind": np.zeros((nq, d, d)), "oracle": L_or}
    dv = np.abs(rules["pi_minimax"] - rules["pi_minimax_cf"]).reshape(nq, -1).max(1)
    out["mm_sdp_vs_closed_maxdev"], out["mm_sdp_vs_closed_median"] = float(dv.max()), float(np.median(dv))
    # single restarts (rank 4 = HH default, and rank r_true when different)
    S = KR.hh_moments(PSI(x), r)
    restarts = {}
    for R in sorted({4, r_true}):
        for s in range(NREST):
            Gl, _ = KR.bm_lift(S, q, d, R, restarts=1, seed=s)
            Bl = Gl.reshape(q * d, -1); restarts[f"R{R}_s{s}"] = blup_L(Bl @ Bl.T, U, V, N)
    out["measured_r2"] = {k: R2(meas(L)) for k, L in arms.items()}
    out["restarts_r2"] = {k: R2(meas(L)) for k, L in restarts.items()}
    out["population_pred_r2"] = {k: R2(meas(L)) for k, L in prules.items()}
    # intervals (aggregated over the queries) of every linear arm vs measured risk (noise-inclusive) , relaxed set S_eta
    def agg_interval(Lb, solver=solver):
        Qb = sum(pid.Q_of(Lb[i], Pu[i], Pv[i], d) for i in range(nq)) / nq
        noise = float(np.mean([np.trace(Lb[i] @ N @ Lb[i].T) for i in range(nq)]))
        lo = solver.support(Qb, -1)[0] + noise; hi = solver.support(Qb, 1)[0] + noise
        return lo, hi
    ints = {}
    for k, L in {**arms, **{k: v for k, v in restarts.items() if k.endswith(("_s0", "_s1", "_s2", "_s3"))}, **prules}.items():
        if k == "oracle":
            continue
        lo, hi = agg_interval(L)
        los, his = agg_interval(L, solver_s)
        lq = ((tgt - np.einsum("bij,bj->bi", L, rt)) ** 2).sum(1)
        m = float(lq.mean()); se = float(lq.std(ddof=1) / np.sqrt(nq))
        ints[k] = dict(lo=lo, hi=hi, lo_s=los, hi_s=his, measured=m, se=se, inside=bool(lo - 2 * se <= m <= hi + 2 * se), inside_s=bool(los - 2 * se <= m <= his + 2 * se),
                       lo_r2=round(100 * (1 - hi * nq / den), 3), hi_r2=round(100 * (1 - lo * nq / den), 3))
    out["intervals"] = ints
    out["den_per_query"] = float(den / nq)
    return out


if __name__ == "__main__":
    argv = sys.argv[1:]
    seeds = int(argv[argv.index("--seeds") + 1]) if "--seeds" in argv else 3
    nq = int(argv[argv.index("--queries") + 1]) if "--queries" in argv else 3000
    only = [a for a in argv if a in WORLDS]
    for name in (only or list(WORLDS)):
        for s in range(seeds):
            path = f"{RAWP}/pi_g1_{name}_s{s}.json"
            if os.path.exists(path):
                continue
            t0 = time.time()
            res = run(name, s, nq)
            json.dump(res, open(path, "w"))
            print(f"[g1] {name} s{s} {time.time() - t0:.0f}s oracle {res['oracle']} minimax {res['measured_r2']['pi_minimax']} "
                  f"centre {res['measured_r2']['pi_centre']} lsym {res['measured_r2']['pi_lsym']} reuse {res['measured_r2']['reuse']}", flush=True)
