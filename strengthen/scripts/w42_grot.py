"""W3 GROT unit for PREREG_v4_2.md section 5: one (cell, fit seed 5-9). Writes strengthen/out_v42/grot/<cell>_s<seed>.json and
prints status and timing only. Derived from w3_unit.py (go/no-go) with: shrunk reuse (= reuse, since N = 0 is known in these
cells), coverage at 25 / 50 / 100 % of the exchangeable fold-C points (nested prefixes of one fixed random order), and the I3
range-penalised certificate (constraints on a 21 x 21 grid, range check on 41 x 41; measured cost, PREREG_v4_2 0.2(c)). The basis is linear in the action coordinates, so
A1 holds and the pid code equals genkd (T0(a)).
usage: python3 -I w42_grot.py CELL SEED [--smoke]   (--smoke: seed 99, never a confirmatory seed; outcomes not printed)"""
import sys, os, json, time
sys.path.insert(0, "/home/user/world_models"); sys.path.insert(0, "/home/user/world_models/experiments")
sys.path.insert(0, "/home/user/world_models/strengthen/scripts")
import numpy as np
import torch
from paper_common import load_cell, CFG
from cwk import pid, pi_arms as PA, pi_shift as PS, kernels as KR, evalpop as EP, predictor as P
import bounds as BD

SMOKE = "--smoke" in sys.argv
OUT = "/home/user/world_models/strengthen/out_v42" + ("_smoke" if SMOKE else "") + "/grot"
I3_GRID = int(os.environ.get("I3_GRID", "21"))       # constraints on 21 x 21; the range check uses 41 x 41 (g_range)
FRACS = (0.25, 0.5, 1.0)
os.makedirs(OUT, exist_ok=True)
DELTA = 0.05
RULES_SDP = ["pi_minimax", "pi_centre", "pi_lsym"]


def design_A(q):
    """E[phi phi^T] for psi = (1, x_1, ..., x_{q-1}), x uniform on [-1,1]^{q-1}: exact Gauss-Legendre (10 nodes per axis)."""
    nodes, w = np.polynomial.legendre.leggauss(10)
    grids = np.meshgrid(*[nodes] * (q - 1), indexing="ij")
    W = np.ones_like(grids[0])
    for i in range(q - 1):
        W = W * np.meshgrid(*[w] * (q - 1), indexing="ij")[i]
    X = np.stack([g.ravel() for g in grids], 1)
    psi = np.c_[np.ones(len(X)), X]
    cols, Phi = pid._products(psi)
    Wt = W.ravel() / W.sum()
    return (Phi * Wt[:, None]).T @ Phi


def g_terms(Y, psi, rho, Ainv, d):
    cols, Phi = pid._products(psi)
    t = np.stack([np.einsum("ni,ij,nj->n", rho, Y[j * d:(j + 1) * d, k * d:(k + 1) * d], rho) for (j, k) in cols], 1)
    return ((Phi @ Ainv) * t).sum(1)


def g_range(Y, Ainv, d, q, Bnorm, ngrid=41):
    """min / max over the action square of the eigenvalues of M(a) = sum_c (A^-1 phi(a))_c sym(Y_c), times Bnorm^2."""
    xs = np.linspace(-1, 1, ngrid)
    X = np.stack(np.meshgrid(*[xs] * (q - 1), indexing="ij"), -1).reshape(-1, q - 1)
    psi = np.c_[np.ones(len(X)), X]
    cols, Phi = pid._products(psi)
    C = Phi @ Ainv
    Ys = np.stack([(Y[j * d:(j + 1) * d, k * d:(k + 1) * d] + Y[j * d:(j + 1) * d, k * d:(k + 1) * d].T) / 2 for (j, k) in cols])
    M = np.einsum("nc,cij->nij", C, Ys)
    ev = np.linalg.eigvalsh(M)
    return float(Bnorm ** 2 * min(ev.min(), 0.0)), float(Bnorm ** 2 * max(ev.max(), 0.0))


def i3_dual(Qbar, T, q, d, Ainv, Bnorm, n_C, ngrid, eta, delta=DELTA, kappa=1.0):
    """I3: argmin <Y, T> + eta ||Y||_F + kappa log(1/delta)/n_C B^2 max_grid lambda_max(M_Y(a)) over tau-even Y >= Qbar
    (one SDP; the standard pid dual objective plus the range penalty)."""
    import cvxpy as cp
    n = q * d
    Y = cp.Variable((n, n), symmetric=True)
    s = cp.Variable()
    cons = [Y == pid.ptrans_expr(Y, q, d), Y - (Qbar + Qbar.T) / 2 >> 0]
    xs = np.linspace(-1, 1, ngrid)
    X = np.stack(np.meshgrid(*[xs] * (q - 1), indexing="ij"), -1).reshape(-1, q - 1)
    cols, Phi = pid._products(np.c_[np.ones(len(X)), X])
    Cg = Phi @ Ainv
    Ys = [(Y[j * d:(j + 1) * d, k * d:(k + 1) * d] + Y[j * d:(j + 1) * d, k * d:(k + 1) * d].T) / 2 for (j, k) in cols]
    for gi in range(len(X)):
        cons.append(sum(Cg[gi, c] * Ys[c] for c in range(len(cols)) if abs(Cg[gi, c]) > 1e-14) << s * np.eye(d))
    obj = cp.trace(Y @ T) + eta * cp.norm(Y, "fro") + kappa * np.log(1 / delta) / n_C * Bnorm ** 2 * cp.pos(s)
    cp.Problem(cp.Minimize(obj), cons).solve(solver=cp.CLARABEL)
    Yv = (Y.value + pid.ptrans(Y.value, q, d)) / 2
    Yv = (Yv + Yv.T) / 2
    lam = np.linalg.eigvalsh(Yv - Qbar).min()
    return Yv + max(0.0, -lam) * np.eye(n)


def main(name, seed):
    path = f"{OUT}/{name}_s{seed}.json"
    if os.path.exists(path):
        if not SMOKE:
            print("REFUSED: output exists (v4.4: confirmatory outputs are never reused or skipped):", path, flush=True); sys.exit(2)
        os.remove(path)
    torch.set_num_threads(1)
    t0 = time.time()
    w, cell = load_cell(name)
    cfg = dict(CFG, threads=1)
    pop, col, coords = cell.pop, cell.col, cell.coords
    truth = np.asarray(pop["truth"]); N, E, K, D = truth.shape
    d, q = len(coords), 1 + len(cell.axes)
    H, a, y, s, ep, st = P.flatten_transitions(col)
    # ---- identical split / fit as cwk.pi_shift.run_pcert3
    rng = np.random.default_rng(30_000 + seed)
    eps_ids = rng.permutation(np.unique(ep))
    nA, nB = int(0.5 * len(eps_ids)), int(0.3 * len(eps_ids))
    fold = {}
    for e in eps_ids[:nA]: fold[e] = 0
    for e in eps_ids[nA:nA + nB]: fold[e] = 1
    for e in eps_ids[nA + nB:]: fold[e] = 2
    f = np.array([fold[e] for e in ep])
    A_, B_, C_ = f == 0, f == 1, f == 2
    model, vl = P.fit_mean(H[A_], a[A_], y[A_], s[A_], ep[A_], seed * 7 + 5, epochs=cfg.get("epochs", 30), width=cfg.get("width", 512),
                           batch=cfg.get("batch", 256), threads=1)
    sc = model.sc
    r_all = np.zeros((len(y), d))
    for m in (B_, C_):
        r_all[m] = (y[m] - model.predict(H[m], a[m], s[m]))[:, coords]
    sigma = r_all[B_].std(0) + 1e-9
    rho = r_all / sigma
    psi, _ = KR.psi_features(a, cell.axes, cell.a_lim)
    h = (H - sc.hm) / sc.hs
    bins = cfg.get("bins", 8)
    labeler = PA.make_labeler(h[B_], bins, seed)
    solver = pid.PISolver(q, d)
    psiB, rhoB, epB, hB = psi[B_].astype(np.float64), rho[B_], ep[B_], h[B_]
    labB = labeler(hB)
    binfo = PA.bin_sets(psiB, rhoB, epB, labB, bins, q, d, solver)
    mu = EP.mean_predictions(model, pop)
    Hn, s_pop, Ap = EP.pop_inputs(pop)
    hs_par = (Hn - sc.hm) / sc.hs
    lab_par = labeler(hs_par)
    psi_par = np.stack([KR.psi_features(Ap[:, k], cell.axes, cell.a_lim)[0] for k in range(K)], 1).astype(np.float64)
    r0 = (truth[:, :, 0][..., coords] - mu[:, 0][:, None, coords]) / sigma
    tk = np.stack([(truth[:, :, k][..., coords] - mu[:, k][:, None, coords]) / sigma for k in range(1, K)], 2)
    valid_b = [bi["b"] for bi in binfo if bi is not None]
    arms_pi = RULES_SDP if d == 2 else ["pi_minimax", "pi_lsym"]
    # ---- rules of every bin at EVERY evaluation pair (population target), and own-bin rules for the measured risk
    allL = {}                                    # arm -> (bins, N, K-1, d, d)
    fails = 0
    for bi in binfo:
        if bi is None:
            continue
        b = bi["b"]
        lab_all = np.full(N, b)
        rr = PA.pi_rules([bi], lab_all, psi_par, q, d, solver, arms_pi, want_Y=False)
        fails += rr.pop("_fails")
        Lz = np.zeros((N, K - 1, d, d)); Lh = np.zeros((N, K - 1, d, d))
        m = labB == b
        S_ = KR.hh_moments(psiB[m], rhoB[m])
        Gl, _ = KR.bm_lift(S_, q, d, 4, restarts=4, seed=seed)
        for ii in range(N):
            U = pid.UV(psi_par[ii, 0], d)
            Gs = np.einsum("q,qdr->dr", psi_par[ii, 0], Gl)
            for k in range(1, K):
                V = pid.UV(psi_par[ii, k], d)
                Ks, M = V @ bi["Tc"] @ U.T, U @ bi["Tc"] @ U.T
                Lz[ii, k - 1] = Ks @ np.linalg.pinv(M, rcond=1e-10)
                Gt = np.einsum("q,qdr->dr", psi_par[ii, k], Gl)
                Lh[ii, k - 1] = Gt @ np.linalg.solve(Gs.T @ Gs + KR.TAU * np.eye(Gs.shape[1]), Gs.T)
        rr["zc"], rr["hh_lift"] = Lz, Lh
        rr["reuse"] = np.broadcast_to(np.eye(d), (N, K - 1, d, d)).copy()
        rr["shrunk_reuse"] = rr["reuse"].copy()          # N = 0 known: L_sr = G00 (G00 + 0)^+ = I
        rr["blind"] = np.zeros((N, K - 1, d, d))
        for arm, L in rr.items():
            allL.setdefault(arm, {})[b] = L
    arms = list(allL)
    inval = np.isin(lab_par, valid_b)
    own = {arm: np.stack([allL[arm][lab_par[ii]][ii] if inval[ii] else np.zeros((K - 1, d, d)) for ii in range(N)]) for arm in arms}

    def measured_parent(L):
        pred = np.einsum("nkij,nej->neki", L, r0)
        return ((tk - pred) ** 2).sum(-1).mean((1, 2))
    pp = {arm: measured_parent(own[arm])[inval] for arm in arms}
    # ---- certification data
    psiC, rhoC, epC, hC, stC = psi[C_].astype(np.float64), rho[C_], ep[C_], h[C_], st[C_]
    labC = labeler(hC)
    ex = (stC == 2) & np.isin(labC, valid_b)                 # exchangeable points: third transition of each fold-C episode
    Ainv = np.linalg.inv(design_A(q))
    Bnorm = 1.2 * float(np.linalg.norm(rhoB, axis=1).max())
    exceed = float(np.mean(np.linalg.norm(rhoC[ex], axis=1) > Bnorm))
    n_par = {b: int((lab_par == b).sum()) for b in valid_b}
    Nv = sum(n_par.values())
    res = dict(cell=name, seed=seed, d=d, q=q, N_valid=int(Nv), m_ex=int(ex.sum()), Bnorm=Bnorm, exceed_frac=exceed,
               solver_failures=int(fails), val_loss_A=float(vl), rules={})
    for arm in arms:
        g = np.zeros(int(ex.sum())); gcv = np.zeros(int(ex.sum()))
        lo_all, hi_all = 0.0, 0.0
        lo_cv, hi_cv = 0.0, 0.0
        old = dict(unw=[0.0, 0.0], f1=[0.0, 0.0])
        idx_ex = np.where(ex)[0]
        perbin = {}
        for bi in binfo:
            if bi is None:
                continue
            b = bi["b"]
            L = allL[arm][b]
            Qbar = sum(pid.Q_of(L[ii, k - 1], psi_par[ii, 0], psi_par[ii, k], d) for ii in range(N) for k in range(1, K)) / (N * (K - 1))
            solver.set(bi["T"], bi["eta"])
            Y, _ = solver.dual_certificate(Qbar)
            Y = PA.feasible_Y(Y, Qbar, q, d)
            sel = labC[idx_ex] == b
            g[sel] = g_terms(Y, psiC[idx_ex[sel]], rhoC[idx_ex[sel]], Ainv, d)
            lo, hi = g_range(Y, Ainv, d, q, Bnorm)
            lo_all, hi_all = min(lo_all, lo), max(hi_all, hi)
            # amendment: cross-fitted control variate (beta^ on fold B rows of the bin)
            mBb = labB == b
            colsB, PhiB = pid._products(psiB[mBb])
            tB = np.stack([np.einsum("ni,ij,nj->n", rhoB[mBb], Y[j * d:(j + 1) * d, k * d:(k + 1) * d], rhoB[mBb]) for (j, k) in colsB], 1)
            beta = np.linalg.lstsq(PhiB, tB, rcond=None)[0]                   # (cols, cols): E[t_c | a] ~ phi^T beta[:, c]
            _, PhiC = pid._products(psiC[idx_ex[sel]])
            cC = np.einsum("nc,cd,nd->n", PhiC @ Ainv, beta.T, PhiC)
            gcv[sel] = g[sel] - cC + np.trace(beta)
            xs = np.linspace(-1, 1, 41)
            Xg = np.stack(np.meshgrid(xs, xs, indexing="ij"), -1).reshape(-1, 2) if q == 3 else xs[:, None]
            psig = np.c_[np.ones(len(Xg)), Xg]
            _, Phig = pid._products(psig)
            Ys_ = np.stack([(Y[j * d:(j + 1) * d, k * d:(k + 1) * d] + Y[j * d:(j + 1) * d, k * d:(k + 1) * d].T) / 2 for (j, k) in colsB])
            evg = np.linalg.eigvalsh(np.einsum("nc,cij->nij", Phig @ Ainv, Ys_))
            cg = np.einsum("nc,cd,nd->n", Phig @ Ainv, beta.T, Phig)
            hi_cv = max(hi_cv, float(np.max(Bnorm ** 2 * np.maximum(evg[:, -1], 0) - cg) + np.trace(beta)))
            lo_cv = min(lo_cv, float(np.min(Bnorm ** 2 * np.minimum(evg[:, 0], 0) - cg) + np.trace(beta)))
            # OLD per-bin certificate (paper): Y at the bin's own parents' mean Q, all fold-C transitions of the bin
            Pb = np.where(lab_par == b)[0]
            if len(Pb) == 0:
                continue
            Qown = sum(pid.Q_of(own[arm][ii, k - 1], psi_par[ii, 0], psi_par[ii, k], d) for ii in Pb for k in range(1, K)) / (len(Pb) * (K - 1))
            Yo, _ = solver.dual_certificate(Qown)
            mC = labC == b
            wb = n_par[b] / Nv
            th, se, _ = PS.certificate_ucb_w(Yo, None, psiC[mC], rhoC[mC], epC[mC], None)
            old["unw"][0] += wb * th; old["unw"][1] += (wb * se) ** 2
            wC, _ = PS.context_weights(hC[mC], hs_par[Pb])
            th, se, _ = PS.certificate_ucb_w(Yo, None, psiC[mC], rhoC[mC], epC[mC], wC)
            old["f1"][0] += wb * th; old["f1"][1] += (wb * se) ** 2
            perbin[int(b)] = dict(n_par=n_par[b], meas=float(measured_parent(own[arm])[Pb].mean()), m_ex=int(sel.sum()),
                                  g_mean=float(g[sel].mean()) if sel.sum() else None)
        # ---- v4.2: coverage vs n (nested prefixes of one fixed random order) and the I3 certificate
        perm = np.random.default_rng(40_000 + seed).permutation(len(g))
        by_frac = {}
        for fr in FRACS:
            gg = g[perm[:max(2, int(round(fr * len(g))))]]
            by_frac[str(fr)] = {k: fn(gg, lo_all, hi_all, DELTA) for k, fn in BD.ALL.items()}
        t_i3 = time.time()
        g3 = np.zeros(len(g)); lo3, hi3 = 0.0, 0.0
        i3_ok = True
        for bi in binfo:
            if bi is None:
                continue
            b = bi["b"]
            L = allL[arm][b]
            Qbar = sum(pid.Q_of(L[ii, k - 1], psi_par[ii, 0], psi_par[ii, k], d) for ii in range(N) for k in range(1, K)) / (N * (K - 1))
            try:
                Y3 = i3_dual(Qbar, bi["T"], q, d, Ainv, Bnorm, max(int(ex.sum()), 1), I3_GRID, bi["eta"])
            except Exception:
                i3_ok = False
                break
            sel = labC[idx_ex] == b
            g3[sel] = g_terms(Y3, psiC[idx_ex[sel]], rhoC[idx_ex[sel]], Ainv, d)
            l3, h3 = g_range(Y3, Ainv, d, q, Bnorm)
            lo3, hi3 = min(lo3, l3), max(hi3, h3)
        i3 = dict(bet=BD.ucb_bet(g3, lo3, hi3, DELTA), seconds=time.time() - t_i3, grid=I3_GRID) if i3_ok else dict(failed=True)
        meas = float(pp[arm].mean()); se_meas = float(pp[arm].std(ddof=1) / np.sqrt(len(pp[arm])))
        ent = dict(measured=meas, se_meas=se_meas, theta_ex=float(g.mean()), se_ex=float(g.std(ddof=1) / np.sqrt(len(g))), lo=lo_all, hi=hi_all,
                   ucb={k: fn(g, lo_all, hi_all, DELTA) for k, fn in BD.ALL.items()}, perbin=perbin, by_frac=by_frac, i3=i3,
                   n_ex=int(len(g)),
                   # v4.4 (PROOF_REVIEW 3.12): fold-C points with g_i above the grid-based hi are counted as exceedances
                   g_exceed=int(np.sum(g > hi_all + 1e-12 * (1 + abs(hi_all)))))
        if i3_ok:
            i3["g_exceed"] = int(np.sum(g3 > hi3 + 1e-12 * (1 + abs(hi3))))
        ent["theta_cv"], ent["se_cv"], ent["lo_cv"], ent["hi_cv"] = float(gcv.mean()), float(gcv.std(ddof=1) / np.sqrt(len(gcv))), lo_cv, hi_cv
        for k in ("CLT", "EB", "BET"):
            ent["ucb"]["CV_" + k] = BD.ALL[k](gcv, lo_cv, hi_cv, DELTA)
        ent["ucb"]["OLD_UNW"] = float(old["unw"][0] + 1.645 * np.sqrt(old["unw"][1]))
        ent["ucb"]["OLD_F1"] = float(old["f1"][0] + 1.645 * np.sqrt(old["f1"][1]))
        ent["theta_old_unw"], ent["theta_old_f1"] = float(old["unw"][0]), float(old["f1"][0])
        res["rules"][arm] = ent
    res["seconds"] = time.time() - t0
    json.dump(res, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    print(f"{name} s{seed} done {res['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], 99 if SMOKE else int(sys.argv[2]))


