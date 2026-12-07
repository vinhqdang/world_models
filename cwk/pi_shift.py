"""PREREG v3 (internal/PREREG_v3.md, committed at 75d7827): certificate under context shift.

    F1  ``context_weights``, ``wmoment_regression``, ``certificate_ucb_w``, ``bin_sets_w``: reweight factual contexts of a bin towards the contexts of the
        evaluation population (query law Q). Contexts only, no outcome enters. The sandwich se includes the weights and ignores the estimation of them.
    F2  ``misfit_allowance`` and ``inflate_bound``: detectable-misfit allowance of Prop 9 / (6.2).
    F3  ``SamePredictor``: one fitted mu^ for the fold-C residuals and for the evaluation-population measured risks, with a parameter hash.
    ``run_pcert3`` is the P-cert protocol of cwk/pi_arms.py (same split, same seeds, same rules) with F1, F1+F2, F1B and F3 added.
Nothing in cwk/pid.py or cwk/pi_arms.py is modified; with all weights equal to one every function reduces to its round-2 counterpart (tests/test_pi_shift.py)."""
import hashlib
import time

import numpy as np
import torch

from cwk import pid, pi_arms as PA, kernels as KR, evalpop as EP, predictor as P

W_CLIP = 20.0
Z_NOISE = 1.645


# ------------------------------------------------------------------------------------------------------------------ F1
def context_weights(h0, h1, clip=W_CLIP, C=1.0):
    """Density-ratio weights for the rows of ``h0`` (factual contexts, label 0) towards ``h1`` (query contexts, label 1).
    Logistic regression (L2, C = 1, lbfgs) on the standardised context vector; w = p/(1-p) n0/n1, clipped at ``clip``, self-normalised to mean one.
    Returns (w, info)."""
    from sklearn.linear_model import LogisticRegression
    h0, h1 = np.asarray(h0, float), np.asarray(h1, float)
    n0, n1 = len(h0), len(h1)
    mu, sd = h0.mean(0), h0.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    X = np.vstack([(h0 - mu) / sd, (h1 - mu) / sd])
    y = np.r_[np.zeros(n0), np.ones(n1)]
    clf = LogisticRegression(C=C, solver="lbfgs", max_iter=2000).fit(X, y)
    p = np.clip(clf.predict_proba(X[:n0])[:, 1], 1e-12, 1 - 1e-12)
    w = np.minimum(p / (1 - p) * n0 / n1, clip)
    w = w * (n0 / w.sum())
    return w, dict(n0=n0, n1=n1, n_eff=n_eff(w), w_max=float(w.max()), w_min=float(w.min()), frac_clipped=float(np.mean(p / (1 - p) * n0 / n1 > clip)))


def n_eff(w):
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / (w ** 2).sum())


def _norm_w(w, n):
    if w is None:
        return np.ones(n)
    w = np.asarray(w, float)
    return w * (n / w.sum())


def wmoment_regression(psi, rho, w=None, delta=None, episodes=None, N=None, ridge=1e-9):
    """Weighted version of ``pid.moment_regression`` (weights rescaled to mean one; w = None or all ones gives the same output as pid). The eta_n uses the
    episode-clustered sandwich with the weights in the influence function (weights treated as known)."""
    n, d = rho.shape
    q = psi.shape[1]
    w = _norm_w(w, n)
    cols, Phi = pid._products(psi)
    iu = np.triu_indices(d)
    Y = (rho[:, :, None] * rho[:, None, :])[:, iu[0], iu[1]]
    A = (Phi * w[:, None]).T @ Phi / n + ridge * np.eye(len(cols))
    Ai = np.linalg.inv(A)
    B = Ai @ ((Phi * w[:, None]).T @ Y / n)
    S = {}
    for c, jk in enumerate(cols):
        M_ = np.zeros((d, d)); M_[iu] = B[c]
        S[jk] = M_ + M_.T - np.diag(np.diag(M_))
    out = dict(S=S, T=pid.T_from_moments(S, q, d), n=n)
    out["Tn"] = pid.T_from_moments(S, q, d, N)
    out["B"], out["Phi_cols"] = B, cols
    if delta is not None:
        from scipy.stats import chi2
        R = Y - Phi @ B
        Wn = (Phi @ Ai) * w[:, None]
        infl = (Wn[:, :, None] * R[:, None, :]).reshape(n, -1)
        if episodes is None:
            sums = infl
        else:
            _, inv = np.unique(episodes, return_inverse=True)
            sums = np.zeros((inv.max() + 1, infl.shape[1]))
            np.add.at(sums, inv, infl)
        cov = sums.T @ sums / n ** 2
        wc = np.array([1.0 if j == k else 0.5 for (j, k) in cols])
        mult = np.where(iu[0] == iu[1], 1.0, 2.0)
        wv = np.sqrt((wc[:, None] * mult[None, :]).reshape(-1))
        lam = np.linalg.eigvalsh(cov * wv[:, None] * wv[None, :]).max()
        out["eta"] = float(np.sqrt(chi2.ppf(1 - delta, len(wv)) * lam))
    return out


def certificate_ucb_w(Y, L, psi2, rho2, episodes2, w=None, N=None, z=1.645, noise_L=None):
    """Prop 6 on fold C with context weights ``w``: theta^_w = <Y, T^raw_w> - <Y_00, N> + tr L N L^T, T^raw_w the weighted moment regression (without N).
    se: episode-clustered sandwich of the weighted least-squares functional, weights included, estimation of the weights ignored.
    With w = None this is ``pid.certificate_ucb``. Returns (theta, se, theta + z se)."""
    n, d = rho2.shape
    q = psi2.shape[1]
    N = np.zeros((d, d)) if N is None else N
    w = _norm_w(w, n)
    cols, Phi = pid._products(psi2)
    t = np.stack([np.einsum("ni,ij,nj->n", rho2, Y[j * d:(j + 1) * d, k * d:(k + 1) * d], rho2) for (j, k) in cols], 1)
    Pw = Phi * w[:, None]
    A = Pw.T @ Phi / n
    Wn = Phi @ np.linalg.inv(A)
    beta = np.linalg.solve(Pw.T @ Phi, Pw.T @ t)
    est = float(np.mean(w * (Wn * t).sum(1)))
    s = w * (Wn * (t - Phi @ beta)).sum(1)
    _, inv = np.unique(episodes2, return_inverse=True)
    sums = np.bincount(inv, weights=s)
    se = float(np.sqrt((sums ** 2).sum()) / n)
    if noise_L is None:
        noise_L = float(np.trace(L @ N @ L.T)) if L is not None else 0.0
    theta = est - float(np.trace(Y[:d, :d] @ N)) + noise_L
    return theta, se, theta + z * se


def bin_sets_w(psi_fit, rho_fit, ep_fit, lab_fit, bins, q, d, solver, weights=None, delta=PA.DELTA):
    """Per bin T^_w, tau, nearest completable Tc, eta (Algorithm 1 line 4) with fold-B context weights ``weights`` (dict bin -> weights of the rows of that bin,
    or None for unweighted). Same dict layout as ``pi_arms.bin_sets`` for the keys used by ``pi_rules`` (boxes and (C1)/(C2') are not computed)."""
    out = []
    for b in range(bins):
        m = lab_fit == b
        if m.sum() < 50:
            out.append(None)
            continue
        w = None if weights is None or b not in weights else weights[b]
        mr = wmoment_regression(psi_fit[m], rho_fit[m], w, delta=delta, episodes=ep_fit[m])
        T = mr["T"]
        solver.set(T, 0.0)
        tau, Gc = solver.completability()
        Tc = (Gc + pid.ptrans(Gc, q, d)) / 2
        scale = float(np.trace(T) / (q * d))
        eta = max(1.05 * tau, mr["eta"])
        out.append(dict(b=b, n=int(m.sum()), T=T, Tc=Tc, tau=float(tau), eta=float(eta), eta_n=float(mr["eta"]), eta_p=float(1.05 * tau + 1e-3 * scale), scale=scale))
    return out


def reuse_identified_value(Tc, psi_par, P_, d):
    """Mean over the bin's parents and queries of <Q_reuse, Tc> (identified reuse risk at the nearest completable matrix, as pi_arms.run_pcert)."""
    K = psi_par.shape[1]
    vals = []
    for ii in P_:
        U = pid.UV(psi_par[ii, 0], d)
        for k in range(1, K):
            V = pid.UV(psi_par[ii, k], d)
            vals.append(np.trace(V @ Tc @ V.T) - 2 * np.trace(V @ Tc @ U.T) + np.trace(U @ Tc @ U.T))
    return float(np.mean(vals))


# ------------------------------------------------------------------------------------------------------------------ F2
def action_cells(psi):
    """9 cells: tertiles of x_1 (psi column 1) by tertiles of x_2 (psi column 2); returns integer cell ids (n,)."""
    c = []
    for j in (1, 2):
        qs = np.quantile(psi[:, j], [1 / 3, 2 / 3])
        c.append(np.searchsorted(qs, psi[:, j], side="right"))
    return 3 * c[0] + c[1]


def misfit_allowance(psi, rho, episodes, w, Tc, n_perm=200, seed=0, min_cell=10):
    """Detectable misfit of the quadratic action basis on fold C within a bin (PREREG v3, F2).
    r_obs = cell-size-weighted mean over the 9 action cells of || E^[rho rho^T | cell] - T^(cell) ||_F, T^(cell) = the (weighted) basis fit at the cell's mean
    psi psi^T (= the cell mean of the fitted values, the fit being linear in the products). Noise level = mean of the same statistic over ``n_perm``
    within-cell episode-level random sign permutations of the regression residuals (see PI3.md, Operationalisations); r_b = max(0, r_obs - noise).
    eps^_b = -g + sqrt(g^2 + r_b), g = max_a || G_psi(a) ||_F at the nearest completable matrix ``Tc`` (tr(U Tc U^T) = tr(U Gamma_c U^T)), over fold-C actions."""
    n, d = rho.shape
    q = psi.shape[1]
    w = _norm_w(w, n)
    mr = wmoment_regression(psi, rho, w)
    cols, Phi = pid._products(psi)
    iu = np.triu_indices(d)
    Y = (rho[:, :, None] * rho[:, None, :])[:, iu[0], iu[1]]
    R = Y - Phi @ mr["B"]                                                   # (n, d(d+1)/2) residuals of the moment regression
    mult = np.where(iu[0] == iu[1], 1.0, 2.0)                                # Frobenius weights of the upper-triangular entries
    cell = action_cells(psi)
    _, einv = np.unique(episodes, return_inverse=True)
    ids = [c for c in range(9) if (cell == c).sum() >= min_cell]
    sizes = np.array([(cell == c).sum() for c in ids], float)
    fro = lambda M_: np.sqrt((M_ ** 2 * mult).sum(-1))
    # observed
    obs = np.array([fro((w[cell == c, None] * R[cell == c]).sum(0) / w[cell == c].sum()) for c in ids])
    r_obs = float((sizes * obs).sum() / sizes.sum())
    # noise: sign flips of episode sums within each cell
    rng = np.random.default_rng(seed)
    ep_sums = []                                                             # per cell: (episodes in cell, entries) sums of w R
    for c in ids:
        m = cell == c
        ue, inv = np.unique(einv[m], return_inverse=True)
        S_ = np.zeros((len(ue), R.shape[1])); np.add.at(S_, inv, w[m, None] * R[m])
        ep_sums.append((S_, w[m].sum()))
    perm = np.zeros(n_perm)
    for p in range(n_perm):
        st = np.array([fro((rng.choice([-1.0, 1.0], len(S_))[:, None] * S_).sum(0) / sw) for S_, sw in ep_sums])
        perm[p] = (sizes * st).sum() / sizes.sum()
    noise = float(perm.mean())
    r_b = max(0.0, r_obs - noise)
    g = 0.0
    for row in psi:
        U = pid.UV(row, d)
        g = max(g, float(np.trace(U @ Tc @ U.T)))
    g = float(np.sqrt(max(g, 0.0)))
    eps = float(-g + np.sqrt(g ** 2 + r_b))
    return dict(r_obs=r_obs, noise=noise, r_b=float(r_b), g=g, eps=eps, n_cells=len(ids), cell_sizes=sizes.tolist(), lam_min_phi=float(np.linalg.eigvalsh((Phi * w[:, None]).T @ Phi / n).min()))


def inflate_bound(ucb, eps, lop_rms):
    """(6.2) with N = 0, applied to the square root of the signal part: (sqrt(max(ucb, 0)) + eps (1 + ||L||_op,rms))^2, ||L||_op,rms the root mean square of the
    operator norms of the rule over the bin's queries (so that the aggregate over queries is covered by Minkowski's inequality)."""
    return float((np.sqrt(max(ucb, 0.0)) + eps * (1.0 + lop_rms)) ** 2)


# ------------------------------------------------------------------------------------------------------------------ F3
def params_hash(model):
    h = hashlib.sha256()
    for k, v in sorted(model.net.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    for a in (model.sc.hm, model.sc.hs, model.sc.am, model.sc.as_, model.sc.dm, model.sc.ds):
        h.update(np.asarray(a).tobytes())
    return h.hexdigest()


class SamePredictor:
    """F3: wraps the fold-A predictor; every prediction is tagged ('residual_C', 'residual_B', 'population'); ``check`` asserts that the parameters did not
    change, that fold-C residuals and evaluation-population predictions came from this very object, and returns the log entry."""

    def __init__(self, model):
        self.model = model
        self.hash0 = params_hash(model)
        self.calls = {}

    def predict(self, tag, H, a, s):
        self.calls[tag] = self.calls.get(tag, 0) + 1
        return self.model.predict(H, a, s)

    def population(self, pop):
        self.calls["population"] = self.calls.get("population", 0) + 1
        return EP.mean_predictions(self.model, pop)

    def check(self):
        h1 = params_hash(self.model)
        assert h1 == self.hash0, "mean predictor parameters changed between fit and use"
        assert self.calls.get("residual_C", 0) >= 1 and self.calls.get("population", 0) >= 1, "residual_C and population must both use the fold-A predictor"
        return dict(hash=self.hash0, calls=dict(self.calls), same_object=True)


# ------------------------------------------------------------------------------------------------------------------ P-cert with F1, F2, F3
def _agg_lop(L, P_, K):
    """Root mean square over the bin's queries of the operator norm of the rule."""
    nrm = np.array([np.linalg.norm(L[ii, k - 1], 2) for ii in P_ for k in range(1, K)])
    return float(np.sqrt(np.mean((nrm) ** 2)))


def run_pcert3(cell, seed, cfg, log=print, boot_B=2000):
    """P-cert (cwk.pi_arms.run_pcert: three-way episode split 50/30/20, same seeds, same rules) with F1/F1B weights, F2 allowance and F3 assertion.
    Returns a JSON-able dict. No evaluation outcome (truth) enters any weight, rule, set or certificate: truth is used only for the measured risks."""
    torch.set_num_threads(cfg.get("threads", 1))
    t0 = time.time()
    pop, col, coords = cell.pop, cell.col, cell.coords
    truth = np.asarray(pop["truth"]); N, E, K, D = truth.shape
    d, q = len(coords), 1 + len(cell.axes)
    H, a, y, s, ep, st = P.flatten_transitions(col)
    rng = np.random.default_rng(30_000 + seed)
    eps_ids = rng.permutation(np.unique(ep))
    nA, nB = int(0.5 * len(eps_ids)), int(0.3 * len(eps_ids))
    fold = {}
    for e in eps_ids[:nA]: fold[e] = 0
    for e in eps_ids[nA:nA + nB]: fold[e] = 1
    for e in eps_ids[nA + nB:]: fold[e] = 2
    f = np.array([fold[e] for e in ep])
    A, B, C = f == 0, f == 1, f == 2
    model, vl = P.fit_mean(H[A], a[A], y[A], s[A], ep[A], seed * 7 + 5, epochs=cfg.get("epochs", 30), width=cfg.get("width", 512),
                           batch=cfg.get("batch", 256), threads=cfg.get("threads", 1))
    sp = SamePredictor(model)
    log(f"[{cell.name} s{seed}] P-cert3 mean predictor on fold A {time.time() - t0:.0f}s val {vl:.4f} hash {sp.hash0[:12]}", flush=True)
    sc = model.sc
    r_all = np.zeros((len(y), d))
    for m, tag in ((B, "residual_B"), (C, "residual_C")):
        r_all[m] = (y[m] - sp.predict(tag, H[m], a[m], s[m]))[:, coords]
    sigma = r_all[B].std(0) + 1e-9
    rho = r_all / sigma
    psi, _ = KR.psi_features(a, cell.axes, cell.a_lim)
    h = (H - sc.hm) / sc.hs
    bins = cfg.get("bins", 8)
    labeler = PA.make_labeler(h[B], bins, seed)
    solver = pid.PISolver(q, d)
    psiB, rhoB, epB, hB = psi[B].astype(np.float64), rho[B], ep[B], h[B]
    labB = labeler(hB)
    binfo = PA.bin_sets(psiB, rhoB, epB, labB, bins, q, d, solver)
    mu = sp.population(pop)
    Hn, s_pop, Ap = EP.pop_inputs(pop)
    hs_par = (Hn - sc.hm) / sc.hs
    lab_par = labeler(hs_par)
    psi_par = np.stack([KR.psi_features(Ap[:, k], cell.axes, cell.a_lim)[0] for k in range(K)], 1).astype(np.float64)
    r0 = (truth[:, :, 0][..., coords] - mu[:, 0][:, None, coords]) / sigma
    tk = np.stack([(truth[:, :, k][..., coords] - mu[:, k][:, None, coords]) / sigma for k in range(1, K)], 2)
    arms_pi = ["pi_minimax", "pi_centre", "pi_lsym"] if d == 2 else ["pi_minimax", "pi_lsym"]
    rules = PA.pi_rules(binfo, lab_par, psi_par, q, d, solver, arms_pi, want_Y=True)
    Y_mm = rules.pop("Y_pi_minimax"); fails = rules.pop("_fails")
    rules["reuse"] = np.broadcast_to(np.eye(d), (N, K - 1, d, d)).copy()
    rules["blind"] = np.zeros((N, K - 1, d, d))
    lift = np.zeros((N, K - 1, d, d))
    for bi in binfo:
        if bi is None:
            continue
        m = labB == bi["b"]
        S_ = KR.hh_moments(psiB[m], rhoB[m])
        Gl, _ = KR.bm_lift(S_, q, d, 4, restarts=4, seed=seed)
        for ii in np.where(lab_par == bi["b"])[0]:
            Gs = np.einsum("q,qdr->dr", psi_par[ii, 0], Gl)
            for k in range(1, K):
                Gt = np.einsum("q,qdr->dr", psi_par[ii, k], Gl)
                lift[ii, k - 1] = Gt @ np.linalg.solve(Gs.T @ Gs + KR.TAU * np.eye(Gs.shape[1]), Gs.T)
    rules["hh_lift"] = lift

    def measured_parent(L):
        pred = np.einsum("nkij,nej->neki", L, r0)
        return ((tk - pred) ** 2).sum(-1).mean((1, 2))
    per_parent = {arm: measured_parent(L) for arm, L in rules.items()}
    # ---- fold-C and fold-B data per bin
    psiC, rhoC, epC, hC = psi[C].astype(np.float64), rho[C], ep[C], h[C]
    labC = labeler(hC)
    # ---- F1B: fold-B weights per bin and weighted sets / rules
    wB, wC, winfo = {}, {}, {}
    for bi in binfo:
        if bi is None:
            continue
        b = bi["b"]
        P_ = np.where(lab_par == b)[0]
        if len(P_) == 0:
            continue
        mC, mB = labC == b, labB == b
        wC[b], infC = context_weights(hC[mC], hs_par[P_])
        wB[b], infB = context_weights(hB[mB], hs_par[P_])
        winfo[b] = dict(C=infC, B=infB)
    binfo_w = bin_sets_w(psiB, rhoB, epB, labB, bins, q, d, solver, weights=wB)
    binfo_w = [None if (bw is None or bw["b"] not in wB) else bw for bw in binfo_w]
    rules_w = PA.pi_rules([bw if bw is not None else None for bw in binfo_w], lab_par, psi_par, q, d, solver, arms_pi, want_Y=True)
    Y_mm_w = rules_w.pop("Y_pi_minimax"); fails_w = rules_w.pop("_fails")
    per_parent_w = {arm: measured_parent(L) for arm, L in rules_w.items()}
    out = dict(cell=cell.name, seed=seed, q=q, d=d, bins=bins, solver_failures=int(fails), solver_failures_f1b=int(fails_w), val_loss_A=float(vl),
               n_episodes=dict(A=int(nA), B=int(nB), C=int(len(eps_ids) - nA - nB)), sigma=sigma.tolist(), f3=None, per_bin=[], arms_pi=arms_pi)
    boot = np.random.default_rng(2026).multinomial(N, np.full(N, 1 / N), size=boot_B)

    def bound(Y, L, mC, w_, z=Z_NOISE):
        th, se, _ = certificate_ucb_w(Y, L, psiC[mC], rhoC[mC], epC[mC], w_, None, z)
        return dict(theta=float(th), se=float(se))

    for bi in binfo:
        if bi is None:
            out["per_bin"].append(None)
            continue
        b = bi["b"]
        P_ = np.where(lab_par == b)[0]
        if len(P_) == 0:
            out["per_bin"].append(None)
            continue
        mC = labC == b
        bw = binfo_w[b]
        entry = dict(b=b, n_parents=int(len(P_)), n_B=bi["n"], n_C=int(mC.sum()), tau=bi["tau"], eta=bi["eta"], tau_w=bw["tau"], eta_w=bw["eta"], F1=winfo[b], arms={})
        entry["F2"] = misfit_allowance(psiC[mC], rhoC[mC], epC[mC], wC[b], bi["Tc"], seed=1000 * seed + b)
        entry["F2_unweighted"] = misfit_allowance(psiC[mC], rhoC[mC], epC[mC], None, bi["Tc"], seed=1000 * seed + b)
        for arm, L in rules.items():
            Qb = sum(pid.Q_of(L[ii, k - 1], psi_par[ii, 0], psi_par[ii, k], d) for ii in P_ for k in range(1, K)) / (len(P_) * (K - 1))
            solver.set(bi["T"], bi["eta"])
            lo, hi = solver.support(Qb, -1)[0], solver.support(Qb, 1)[0]
            Yagg, _ = solver.dual_certificate(Qb)
            pp = per_parent[arm][P_]
            ent = dict(lo=float(lo), hi=float(hi), measured=float(pp.mean()), se_meas=float(pp.std(ddof=1) / np.sqrt(len(pp))) if len(pp) > 1 else None,
                       lop_rms=_agg_lop(L, P_, K), cert={})
            Ys = {"agg": Yagg}
            if arm == "pi_minimax":
                Ys["query"] = Y_mm[P_].reshape(-1, q * d, q * d).mean(0)
            for kind, Y in Ys.items():
                c = dict(unw=bound(Y, None, mC, None), f1=bound(Y, None, mC, wC[b]))
                if arm == "reuse":                                           # lower certificate for the ranking claim: Y >= -Q_reuse
                    Yl, _ = solver.dual_certificate(-Qb)
                    c["f1_low"] = bound(Yl, None, mC, wC[b])
                    c["unw_low"] = bound(Yl, None, mC, None)
                ent["cert"][kind] = c
            if arm in rules_w:                                               # F1B: weighted fold B before the set, rule and Y
                Lw = rules_w[arm]
                Qw = sum(pid.Q_of(Lw[ii, k - 1], psi_par[ii, 0], psi_par[ii, k], d) for ii in P_ for k in range(1, K)) / (len(P_) * (K - 1))
                solver.set(bw["T"], bw["eta"])
                Ywagg, _ = solver.dual_certificate(Qw)
                ppw = per_parent_w[arm][P_]
                e2 = dict(measured=float(ppw.mean()), se_meas=float(ppw.std(ddof=1) / np.sqrt(len(ppw))) if len(ppw) > 1 else None, lop_rms=_agg_lop(Lw, P_, K), cert={})
                Ysw = {"agg": Ywagg}
                if arm == "pi_minimax":
                    Ysw["query"] = Y_mm_w[P_].reshape(-1, q * d, q * d).mean(0)
                for kind, Y in Ysw.items():
                    e2["cert"][kind] = dict(f1=bound(Y, None, mC, wC[b]))
                ent["f1b"] = ent.get("f1b", {}); ent["f1b"][arm] = e2
            entry["arms"][arm] = ent
        # H2: identified reuse risk, unweighted and with fold-B weights (F1)
        entry["reuse_identified_unw"] = reuse_identified_value(bi["Tc"], psi_par, P_, d)
        entry["reuse_identified_f1"] = reuse_identified_value(bw["Tc"], psi_par, P_, d)
        out["per_bin"].append(entry)
    out["f3"] = sp.check()
    valid = [e for e in out["per_bin"] if e]
    wv = np.array([e["n_parents"] for e in valid], float)
    pr = per_parent["reuse"]
    sel = np.isin(lab_par, [e["b"] for e in valid])
    bt = (boot[:, sel] * pr[sel]).sum(1) / boot[:, sel].sum(1)
    out["H2"] = dict(reuse_measured=float(pr[sel].mean()), reuse_ci=[float(np.quantile(bt, .025)), float(np.quantile(bt, .975))], boot_B=boot_B,
                     reuse_identified_unw=float(np.sum([e["reuse_identified_unw"] * e["n_parents"] for e in valid]) / wv.sum()),
                     reuse_identified_f1=float(np.sum([e["reuse_identified_f1"] * e["n_parents"] for e in valid]) / wv.sum()))
    out["H2"]["inside_f1"] = bool(out["H2"]["reuse_ci"][0] <= out["H2"]["reuse_identified_f1"] <= out["H2"]["reuse_ci"][1])
    out["H2"]["inside_unw"] = bool(out["H2"]["reuse_ci"][0] <= out["H2"]["reuse_identified_unw"] <= out["H2"]["reuse_ci"][1])
    out["measured_overall"] = {a_: float(v[sel].mean()) for a_, v in per_parent.items()}
    out["seconds"] = time.time() - t0
    return out
