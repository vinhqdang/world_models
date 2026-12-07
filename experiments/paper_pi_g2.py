"""G2 (internal/THEORY_v2.md 9.3): existing real cells with exact (per-parent Monte Carlo) means, d = 2 cells, one and eight context bins.
usage: python3 experiments/paper_pi_g2.py [CELL ...] [--bins 1,8]       raw: results/paper/raw/pi_g2_<cell>_b<bins>.json (cached)
Procedure as scratch v7.py: residuals about the per-parent mean over the draws (privileged), standardised; all four actions pooled as factual
marginals (psi = (1, x_axes)); identified set from the pooled moments; rules evaluated against the simulated counterfactuals (executed action 0
-> alternatives 1..3, all draws). Score 100 (1 - loss / blind loss). Eight bins: k-means on the first 8 principal components of the parent
contexts (the binning of cwk.pipeline.HHModel)."""
import sys, os, json, time
sys.path.insert(0, "/home/user/world_models"); sys.path.insert(0, "/home/user/world_models/experiments")
import glob
import numpy as np
import torch
torch.set_num_threads(1)
from cwk import kernels as KR, pid

RAWP = "/home/user/world_models/results/paper/raw"
DATA = "/home/user/world_models/results/cwk/data"
CELLS = ["E1o_P", "E1o_rd2", "E2o_P", "E2o_rd", "E2o_rd2", "MIS_E2o", "MIS_E2o_nooff"]
NREST = 20
d = 2


def load_exact(name, coords=(0, 1)):
    D = np.load(glob.glob(f"{DATA}/{name}_pop_*.npz")[0], allow_pickle=True)
    truth, A, alim = D["truth"][..., list(coords)], D["actions"], float(D["action_limit"])
    Np, E, K, dd = truth.shape
    axes = [0, 1] if name.startswith(("E1", "hand", "GROT_E1")) else [j for j in range(A.shape[-1]) if A[..., j].std() > 1e-9]
    res = truth - truth.mean(1, keepdims=True)
    sig = res.reshape(-1, dd).std(0)
    res = res / sig
    x = A[..., axes] / alim
    psi = np.concatenate([np.ones((Np, K, 1)), x], -1)                       # (N, K, q)
    src = D["sources"]
    H = np.concatenate([src[:, 0], src[:, 1], src[:, 2]], -1)
    return dict(res=res, psi=psi, H=H, N=Np, E=E, K=K, d=dd, q=psi.shape[-1])


def kmeans_labels(H, nbins, seed=0):
    if nbins == 1:
        return np.zeros(len(H), int)
    mean = H.mean(0)
    _, _, Vt = np.linalg.svd(H - mean, full_matrices=False)
    z = (H - mean) @ Vt[:8].T
    rng = np.random.default_rng(seed)
    centers = z[rng.choice(len(z), nbins, replace=False)]
    for _ in range(25):
        lab = ((z[:, None] - centers[None]) ** 2).sum(-1).argmin(1)
        for b in range(nbins):
            if (lab == b).sum() > 3:
                centers[b] = z[lab == b].mean(0)
    return ((z[:, None] - centers[None]) ** 2).sum(-1).argmin(1)


def pooled_true_gamma(X, q):
    """Privileged pooled Gamma from the cross-world products r(a_k) r(a_0)^T regressed on psi_j(a_k) psi_l(a_0) (v7.py)."""
    res, psi, E, K = X["res"], X["psi"], X["E"], X["K"]
    Xs, Ys = [], []
    for k in range(1, K):
        Xs.append(np.einsum("nj,nl->njl", psi[:, k], psi[:, 0]).reshape(len(psi), -1))
        Ys.append(np.einsum("nei,nej->nij", res[:, :, k], res[:, :, 0]).reshape(len(psi), -1) / E)
    coef = np.linalg.lstsq(np.concatenate(Xs), np.concatenate(Ys), rcond=None)[0].reshape(q, q, d, d)
    return coef.transpose(0, 2, 1, 3).reshape(q * d, q * d)


def run_cell(name, nbins, log=print):
    X = load_exact(name)
    res, psi, N, E, K, q = X["res"], X["psi"], X["N"], X["E"], X["K"], X["q"]
    lab = kmeans_labels(X["H"], nbins)
    n_ = q * d
    out = dict(cell=name, bins=nbins, q=q, d=d)
    Gtrue = pooled_true_gamma(X, q)
    Fs, idx = pid.gen_basis(q, d)
    t0 = time.time()
    # per-bin sets and rules
    blind_loss = 0.0
    tot = {k: 0.0 for k in ("reuse", "blind", "pi_lsym", "pi_minimax", "pi_centre", "pi_minimax_p", "pi_centre_p", "true_pooled_blup")}
    lifts_tot = np.zeros(NREST)
    bin_info, intervals = [], []
    scale_all = None
    arm_ids = ["reuse", "blind", "pi_lsym", "pi_minimax", "pi_centre", "pi_minimax_p", "pi_centre_p"] + [f"lift{s}" for s in range(NREST)]
    sum_Q = {}                                  # per-bin per-arm sums for the intervals
    meas_bin = {}
    solver = pid.PISolver(q, d)
    solver_p = pid.PISolver(q, d)               # "pilot" eta = 1.05 tau + 1e-3 scale (exploratory; the development pilot's choice)
    for b in range(nbins):
        P = np.where(lab == b)[0]
        if len(P) < 4:
            continue
        # factual pooled moments: all K actions of the bin's parents, all draws, standardised residuals
        Pall = np.concatenate([np.repeat(psi[P][:, k][:, None], E, 1).reshape(-1, q) for k in range(K)])
        rall = np.concatenate([res[P][:, :, k].reshape(-1, d) for k in range(K)])
        cl = np.concatenate([np.repeat(P, E) for _ in range(K)])
        mr = pid.moment_regression(Pall, rall, delta=0.05, episodes=cl)
        T = mr["T"]
        solver.set(T, 0.0)
        tau, _ = solver.completability()
        _, Tc = pid.completability(T, q, d)
        scale = float(np.trace(T) / n_)
        eta = max(1.05 * tau, mr["eta"])
        solver.set(T, eta)
        eta_p = 1.05 * tau + 1e-3 * scale
        solver_p.set(T, eta_p)
        box_p = [[solver_p.support(F, -1)[0] / np.sum(F * F) / scale, solver_p.support(F, 1)[0] / np.sum(F * F) / scale] for F in Fs]
        box = [[solver.support(F, -1)[0] / np.sum(F * F) / scale, solver.support(F, 1)[0] / np.sum(F * F) / scale] for F in Fs]
        # single-restart lifts of this bin
        lifts = []
        for s in range(NREST):
            Gl, _ = KR.bm_lift(mr["S"], q, d, 4, restarts=1, seed=s)
            Bl = Gl.reshape(n_, -1); lifts.append(Bl @ Bl.T)
        Ls_all = {k: np.zeros((len(P), K - 1, d, d)) for k in arm_ids}
        for ii, n in enumerate(P):
            u = psi[n, 0]; U = pid.UV(u, d)
            for k in range(1, K):
                v = psi[n, k]; V = pid.UV(v, d)
                Ks, M = V @ Tc @ U.T, U @ Tc @ U.T
                pw = pid.pointwise_d2(T, eta, u, v, None, solver=solver, Tc=Tc)
                Ls_all["reuse"][ii, k - 1] = np.eye(d); Ls_all["pi_lsym"][ii, k - 1] = pw["L_sym"]; Ls_all["pi_centre"][ii, k - 1] = pw["L_c"]
                Ls_all["pi_minimax"][ii, k - 1] = solver.minimax_rule(u, v)[0]
                Ls_all["pi_minimax_p"][ii, k - 1] = solver_p.minimax_rule(u, v)[0]
                Ls_all["pi_centre_p"][ii, k - 1] = pid.pointwise_d2(T, eta_p, u, v, None, solver=solver_p, Tc=Tc)["L_c"]
                for s, Gm in enumerate(lifts):
                    Ml = U @ Gm @ U.T; Ml = Ml + 1e-3 * np.trace(Ml) / d * np.eye(d) + 1e-9 * np.eye(d)
                    Ls_all[f"lift{s}"][ii, k - 1] = (V @ Gm @ U.T) @ np.linalg.inv(Ml)
        # measured losses (sum over parents, draws, alternatives) and intervals per arm
        r0 = res[P][:, :, 0]                                              # (|P|, E, d)
        tgt = np.stack([res[P][:, :, k] for k in range(1, K)], 2)         # (|P|, E, K-1, d)
        nobs = len(P) * E * (K - 1)
        bl = (tgt ** 2).sum()
        meas, mse = {}, {}
        for a in arm_ids:
            if a == "blind":
                pred = np.zeros_like(tgt)
            else:
                pred = np.einsum("nkij,nej->neki", Ls_all[a], r0)
            lp = ((tgt - pred) ** 2).sum((1, 2, 3))                       # per parent (sum over draws, alternatives, coordinates)
            meas[a] = float(lp.sum()); mse[a] = float(lp.std(ddof=1) / np.sqrt(len(P)) / (E * (K - 1)))
        # true pooled BLUP (privileged)
        pl = np.zeros((len(P), K - 1, d, d))
        for ii, n in enumerate(P):
            U = pid.UV(psi[n, 0], d)
            for k in range(1, K):
                V = pid.UV(psi[n, k], d)
                Ml = U @ Gtrue @ U.T + 1e-8 * np.eye(d)
                pl[ii, k - 1] = (V @ Gtrue @ U.T) @ np.linalg.inv(Ml)
        meas["true_pooled_blup"] = float(((tgt - np.einsum("nkij,nej->neki", pl, r0)) ** 2).sum())
        for k in meas:
            if k in tot:
                tot[k] += meas[k]
        blind_loss += float(bl)
        for s in range(NREST):
            lifts_tot[s] += meas[f"lift{s}"]
        ints = {}
        for a in arm_ids:
            Qb = np.zeros((n_, n_))
            for ii, n in enumerate(P):
                for k in range(1, K):
                    Qb += pid.Q_of(Ls_all[a][ii, k - 1], psi[n, 0], psi[n, k], d)
            Qb /= (len(P) * (K - 1))
            lo = solver.support(Qb, -1)[0]; hi = solver.support(Qb, 1)[0]
            m = meas[a] / nobs; se = mse[a]
            lop = solver_p.support(Qb, -1)[0]; hip = solver_p.support(Qb, 1)[0]
            ints[a] = dict(lo=lo, hi=hi, lo_p=lop, hi_p=hip, measured=m, se=se, inside=bool(lo - 2 * se <= m <= hi + 2 * se),
                           inside_p=bool(lop - 2 * se <= m <= hip + 2 * se))
        intervals.append(dict(bin=b, n_parents=len(P), blind_risk=bl / nobs, arms=ints))
        bin_info.append(dict(bin=b, n_parents=int(len(P)), lam_min_over_scale=float(np.linalg.eigvalsh(T).min() / scale), tau_over_scale=float(tau / scale),
                             eta_over_scale=float(eta / scale), eta_p_over_scale=float(eta_p / scale), box_scaled_p=box_p, eta_n_over_scale=float(mr["eta"] / scale), box_scaled=box, alpha_pairs=[list(i) for i in idx]))
        log(f"[g2 {name} b{nbins}] bin {b} {len(P)} parents {time.time() - t0:.0f}s", flush=True)
    sk = lambda x: round(100 * (1 - x / blind_loss), 2)
    out["score"] = {k: sk(v) for k, v in tot.items() if k != "blind"}
    out["score"]["lifts"] = [sk(x) for x in lifts_tot]
    out["bins_info"] = bin_info
    out["intervals"] = intervals
    Pall = np.concatenate([np.repeat(psi[:, k], E, 0) for k in range(K)]); rall = np.concatenate([res[:, :, k].reshape(-1, d) for k in range(K)])
    scale1 = float(np.trace(pid.moment_regression(Pall, rall)["T"]) / n_)
    out["alpha_true_scaled"] = [float(np.sum(Gtrue * F) / np.sum(F * F) / scale1) for F in Fs]
    out["alpha_pairs"] = [list(i) for i in idx]
    out["seconds"] = time.time() - t0
    return out


if __name__ == "__main__":
    argv = sys.argv[1:]
    bins = [int(x) for x in argv[argv.index("--bins") + 1].split(",")] if "--bins" in argv else [1, 8]
    names = [a for a in argv if a in CELLS] or CELLS
    for nm in names:
        for nb in bins:
            path = f"{RAWP}/pi_g2_{nm}_b{nb}.json"
            if os.path.exists(path):
                continue
            r = run_cell(nm, nb)
            json.dump(r, open(path, "w"))
            print(f"[g2] {nm} b{nb} {r['seconds']:.0f}s score {r['score']['reuse']} lsym {r['score']['pi_lsym']} mm {r['score']['pi_minimax']} "
                  f"centre {r['score']['pi_centre']} mm_p {r['score']['pi_minimax_p']} lifts {min(r['score']['lifts'])}..{max(r['score']['lifts'])}", flush=True)
