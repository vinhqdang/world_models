"""PI arms for the real pipeline (internal/THEORY_v2.md 9.4, 9.6): registered into cwk.pipeline at run time (``install()``), as cwk/posthoc.py.

    pi_minimax      Algorithm 1 line 6: SDP (7.1) per query on the bin's relaxed set, eta_b = max(1.05 tau_b, eta_n(0.05)); known N = 0
    pi_centre       line 7 (d = 2): midpoint of the skew interval, K_s and M from the nearest completable matrix
    pi_lsym         L_sym of (4.2) from the nearest completable matrix
    pi_minimax_N    line 6 with unknown fresh noise (Prop 2)
    hh_single_<k>   k = 1..20: binned Hildreth-Houck BLUP of ONE Burer-Monteiro restart (rank 4), transport and nugget as hh_binned_nug
    pi_centre_r     EXPLORATORY (added after G5/G3 first results showed pi_centre unstable when M is nearly singular): pi_centre with pinv(M, rcond = 1e-3)
    pi_minimax_p, pi_centre_p
                    EXPLORATORY (not pre-specified): same as pi_minimax / pi_centre with the development pilot's small relaxation
                    eta = 1.05 tau + 1e-3 scale instead of eta_n(0.05)
Binning, moment fits and the learned mean are those of the existing pipeline (P-acc: cross-fitted residuals, moments from the training
transitions ``ctx['tr']`` of ``HHModel``). ``run_pcert`` is the P-cert protocol (three-way episode split 50/30/20)."""
import time

import numpy as np
import torch

from cwk import pipeline as PL, kernels as KR, pid, evalpop as EP, predictor as P

NSINGLE = 20
SINGLE_ARMS = {f"hh_single_{k}" for k in range(1, NSINGLE + 1)}
PI_ARMS_D2 = ["pi_minimax", "pi_centre", "pi_lsym", "pi_minimax_N", "pi_minimax_p", "pi_centre_p", "pi_centre_r"]
PI_ARMS_D3 = ["pi_minimax", "pi_lsym", "pi_minimax_N"]
NEW_ARMS = set(PI_ARMS_D2) | SINGLE_ARMS
_orig = {}
DELTA = 0.05


# ------------------------------------------------------------------------------------------------------------ binning (as HHModel)
def make_labeler(h_tr, bins, seed):
    if bins == 1:
        return lambda h: np.zeros(len(h), int)
    mean = h_tr.mean(0)
    _, _, Vt = np.linalg.svd(h_tr - mean, full_matrices=False)
    proj = Vt[:8].T
    z = (h_tr - mean) @ proj
    rng = np.random.default_rng(seed)
    centers = z[rng.choice(len(z), bins, replace=False)]
    for _ in range(25):
        lab = ((z[:, None] - centers[None]) ** 2).sum(-1).argmin(1)
        for b in range(bins):
            if (lab == b).sum() > 10:
                centers[b] = z[lab == b].mean(0)

    def labeler(h):
        zz = (np.asarray(h) - mean) @ proj
        return ((zz[:, None] - centers[None]) ** 2).sum(-1).argmin(1)
    return labeler


def feasible_Y(Y, Q, q, d):
    Y = (Y + pid.ptrans(Y, q, d)) / 2
    Y = (Y + Y.T) / 2
    lam = np.linalg.eigvalsh(Y - Q).min()
    return Y + max(0.0, -lam) * np.eye(q * d)


# ------------------------------------------------------------------------------------------------------------ bin sets
def bin_sets(psi_fit, rho_fit, ep_fit, lab_fit, bins, q, d, solver, log=None):
    """Per bin: T^ (moment regression), tau, nearest completable Tc, eta (Algorithm 1 line 4), eta_p (pilot), scale, box of the skew coordinates
    (scaled by tr(T)/n) and (C1), (C2') at the nearest completable Gamma."""
    out = []
    Fs, idx = pid.gen_basis(q, d)
    for b in range(bins):
        m = lab_fit == b
        if m.sum() < 50:
            out.append(None)
            continue
        mr = pid.moment_regression(psi_fit[m], rho_fit[m], delta=DELTA, episodes=ep_fit[m])
        T = mr["T"]
        solver.set(T, 0.0)
        tau, Gc = solver.completability()
        Tc = (Gc + pid.ptrans(Gc, q, d)) / 2
        scale = float(np.trace(T) / (q * d))
        eta = max(1.05 * tau, mr["eta"])
        eta_p = 1.05 * tau + 1e-3 * scale
        solver.set(T, eta)
        box = [[solver.support(F, -1)[0] / np.sum(F * F) / scale, solver.support(F, 1)[0] / np.sum(F * F) / scale] for F in Fs]
        solver.set(T, eta_p)
        box_p = [[solver.support(F, -1)[0] / np.sum(F * F) / scale, solver.support(F, 1)[0] / np.sum(F * F) / scale] for F in Fs]
        try:
            c1, c2p = pid.stable_pinned_certificate(Gc, q, d)
        except Exception:
            c1, c2p = None, None
        out.append(dict(b=b, n=int(m.sum()), T=T, Tc=Tc, tau=float(tau), eta=float(eta), eta_n=float(mr["eta"]), eta_p=float(eta_p), scale=scale,
                        lam_min=float(np.linalg.eigvalsh(T).min()), box=box, box_p=box_p, alpha_pairs=[list(i) for i in idx], c1=c1, c2p=c2p))
    return out


def pi_rules(binfo, lab_par, psi_par, q, d, solver, arms, want_Y=False, log=None):
    """Rules of the PI arms for every (parent, alternative action). psi_par (N, K, q); lab_par (N,). Returns dict arm -> (N, K-1, d, d) and,
    if ``want_Y``, 'Y_pi_minimax' -> (N, K-1, n, n) exactly feasible certificates of (7.1) at each query."""
    N, K, _ = psi_par.shape
    out = {a: np.zeros((N, K - 1, d, d)) for a in arms}
    Ys = np.zeros((N, K - 1, q * d, q * d)) if want_Y else None
    fails = 0
    for bi in binfo:
        if bi is None:
            continue
        sel = np.where(lab_par == bi["b"])[0]
        T, Tc = bi["T"], bi["Tc"]
        for ii in sel:
            u = psi_par[ii, 0]; U = pid.UV(u, d)
            for k in range(1, K):
                v = psi_par[ii, k]; V = pid.UV(v, d)
                Ks, M = V @ Tc @ U.T, U @ Tc @ U.T
                if "pi_lsym" in out:
                    out["pi_lsym"][ii, k - 1] = pid.lsym(Ks, M)
        # eta pass
        solver.set(T, bi["eta"])
        for ii in sel:
            u = psi_par[ii, 0]
            for k in range(1, K):
                v = psi_par[ii, k]
                if "pi_minimax" in out:
                    try:
                        L, Y, _ = solver.minimax_rule(u, v)
                    except RuntimeError:
                        fails += 1
                        out["pi_minimax"][ii, k - 1] = out["pi_lsym"][ii, k - 1] if "pi_lsym" in out else 0.0
                        continue
                    out["pi_minimax"][ii, k - 1] = L
                    if want_Y:
                        Ys[ii, k - 1] = feasible_Y(Y, pid.Q_of(L, u, v, d), q, d)
                if "pi_minimax_N" in out:
                    try:
                        out["pi_minimax_N"][ii, k - 1] = solver.minimax_rule(u, v, unknown_N=True)[0]
                    except RuntimeError:
                        fails += 1
                        out["pi_minimax_N"][ii, k - 1] = out["pi_lsym"][ii, k - 1] if "pi_lsym" in out else 0.0
                if "pi_centre" in out:
                    pw = pid.pointwise_d2(T, bi["eta"], u, v, None, solver=solver, Tc=Tc)
                    out["pi_centre"][ii, k - 1] = pw["L_c"]
                    if "pi_centre_r" in out:      # EXPLORATORY: same centre rule with the inverse of M truncated at 1e-3 of its largest eigenvalue
                        out["pi_centre_r"][ii, k - 1] = (pw["Ks"] + (pw["delta_minus"] + pw["delta_plus"]) / 2 * pid.J2) @ np.linalg.pinv(pw["M"], rcond=1e-3)
        if "pi_minimax_p" in out or "pi_centre_p" in out:
            solver.set(T, bi["eta_p"])
            for ii in sel:
                u = psi_par[ii, 0]
                for k in range(1, K):
                    v = psi_par[ii, k]
                    if "pi_minimax_p" in out:
                        try:
                            out["pi_minimax_p"][ii, k - 1] = solver.minimax_rule(u, v)[0]
                        except RuntimeError:
                            fails += 1
                    if "pi_centre_p" in out:
                        out["pi_centre_p"][ii, k - 1] = pid.pointwise_d2(T, bi["eta_p"], u, v, None, solver=solver, Tc=Tc)["L_c"]
        if log:
            log(f"    PI rules bin {bi['b']} ({len(sel)} parents) done")
    out["_fails"] = fails
    if want_Y:
        out["Y_pi_minimax"] = Ys
    return out


# ------------------------------------------------------------------------------------------------------------ P-acc arms (pipeline context)
def _pacc_state(ctx):
    if "pi" in ctx["cache"]:
        return ctx["cache"]["pi"]
    kd, tr, cfg, cell, E = ctx["kd"], ctx["tr"], ctx["cfg"], ctx["cell"], ctx["E"]
    bins = cfg.get("bins", 8)
    q, d = kd.q, kd.d
    t0 = time.time()
    h = kd.h.numpy(); psi = kd.psi.numpy().astype(np.float64); r = kd.r.numpy().astype(np.float64)
    labeler = make_labeler(h[tr], bins, ctx["seed"])
    solver = pid.PISolver(q, d)
    binfo = bin_sets(psi[tr], r[tr], kd.ep[tr], labeler(h[tr]), bins, q, d, solver)
    hs = ctx["hs"].numpy()
    lab_par = labeler(hs[::E])
    psi_par = np.stack([ctx["psi_pop"][k].numpy()[::E].astype(np.float64) for k in range(ctx["K"])], 1)
    arms = PI_ARMS_D2 if d == 2 else PI_ARMS_D3
    rules = pi_rules(binfo, lab_par, psi_par, q, d, solver, arms, log=None)
    ctx["log"](f"  PI sets and rules {time.time() - t0:.0f}s (solver failures {rules['_fails']})")
    ctx["diag"]["pi_bins"] = [None if b is None else {k: v for k, v in b.items() if k not in ("T", "Tc")} for b in binfo]
    ctx["diag"]["pi_fails"] = rules["_fails"]
    ctx["cache"]["pi"] = dict(rules=rules, binfo=binfo, labeler=labeler)
    return ctx["cache"]["pi"]


def _record_L(ctx, arm, Larr):
    N, E, K, d = ctx["N"], ctx["E"], ctx["K"], ctx["d"]
    r = ctx["r_std"].numpy().astype(np.float64).reshape(N, E, d)
    deltas = []
    for k in range(1, K):
        deltas.append(torch.as_tensor(np.einsum("nij,nej->nei", Larr[:, k - 1], r).reshape(N * E, d), dtype=torch.float32))
    ctx["record"](arm, ctx["from_delta"](deltas))


class _SingleModel:
    def __init__(self, Gs, labeler):
        self.Gs, self.labeler = Gs, labeler

    def G(self, h, psi):
        lab = torch.as_tensor(self.labeler(np.asarray(h)))
        return torch.einsum("bq,bqdr->bdr", torch.as_tensor(psi, dtype=torch.float64), self.Gs[lab])


def _single_arm(ctx, arm):
    k = int(arm.split("_")[-1])
    st = _pacc_state(ctx)
    kd, tr, cfg = ctx["kd"], ctx["tr"], ctx["cfg"]
    bins = cfg.get("bins", 8)
    q, d = kd.q, kd.d
    h = kd.h.numpy(); psi = kd.psi.numpy().astype(np.float64); r = kd.r.numpy().astype(np.float64)
    lab_tr = st["labeler"](h[tr])
    Gs = []
    for b in range(bins):
        m = lab_tr == b
        S_ = KR.hh_moments(psi[tr][m], r[tr][m])
        G, _ = KR.bm_lift(S_, q, d, 4, restarts=1, seed=1000 * ctx["seed"] + k)
        Gs.append(torch.as_tensor(G, dtype=torch.float64))
    model = _SingleModel(torch.stack(Gs), st["labeler"])
    Gtr, rtr, Gva, rva = PL._split_G(ctx, model, psi)
    ll = {c: PL.nug_loglik(Gva, rva, c) for c in PL.NUG_GRID}
    c_use = max(ll, key=ll.get)
    ctx["diag"][f"nug_c_{arm}"] = c_use
    hs = ctx["hs"].numpy()
    Gs0 = model.G(hs, PL._pop_psi(ctx, 0, "x").numpy())
    Gts = [model.G(hs, PL._pop_psi(ctx, kk, "x").numpy()) for kk in range(1, ctx["K"])]
    ctx["record"](arm, ctx["from_delta"]([t.float() for t in PL.nug_transport(Gs0, Gts, ctx["r_std"].double(), c_use)]))


def run_arm(ctx, arm):
    if arm in NEW_ARMS:
        if arm in SINGLE_ARMS:
            _single_arm(ctx, arm)
        else:
            st = _pacc_state(ctx)
            if arm not in st["rules"]:
                raise ValueError(f"{arm} is not defined for d = {ctx['d']}")
            _record_L(ctx, arm, st["rules"][arm])
    else:
        return _orig["run"](ctx, arm)


def install():
    if _orig:
        return
    _orig["run"] = PL.run_paper_arm
    PL.run_paper_arm = run_arm
    PL.PAPER_ARMS = set(PL.PAPER_ARMS) | NEW_ARMS


# ------------------------------------------------------------------------------------------------------------ P-cert protocol
def run_pcert(cell, seed, cfg, log=print):
    """Three-way episode split 50/30/20: fold A fits the mean predictor, fold B the moments, sets and rules, fold C the certificate.
    Risks are measured on the evaluation population about the same mean predictor (Lemma 0), in standardised coordinates.
    Returns a JSON-able dict."""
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
    log(f"[{cell.name} s{seed}] P-cert mean predictor on fold A {time.time() - t0:.0f}s val {vl:.4f}", flush=True)
    sc = model.sc
    r_all = np.zeros((len(y), d))
    for m in (B, C):
        r_all[m] = (y[m] - model.predict(H[m], a[m], s[m]))[:, coords]
    sigma = r_all[B].std(0) + 1e-9
    rho = r_all / sigma
    psi, _ = KR.psi_features(a, cell.axes, cell.a_lim)
    h = (H - sc.hm) / sc.hs
    labeler = make_labeler(h[B], cfg.get("bins", 8), seed)
    bins = cfg.get("bins", 8)
    solver = pid.PISolver(q, d)
    binfo = bin_sets(psi[B].astype(np.float64), rho[B], ep[B], labeler(h[B]), bins, q, d, solver)
    # population
    mu = EP.mean_predictions(model, pop)
    Hn, s_pop, Ap = EP.pop_inputs(pop)
    hs_par = (Hn - sc.hm) / sc.hs
    lab_par = labeler(hs_par)
    psi_par = np.stack([KR.psi_features(Ap[:, k], cell.axes, cell.a_lim)[0] for k in range(K)], 1).astype(np.float64)
    r0 = (truth[:, :, 0][..., coords] - mu[:, 0][:, None, coords]) / sigma                    # (N, E, d)
    tk = np.stack([(truth[:, :, k][..., coords] - mu[:, k][:, None, coords]) / sigma for k in range(1, K)], 2)   # (N, E, K-1, d)
    arms = PI_ARMS_D2 if d == 2 else PI_ARMS_D3
    rules = pi_rules(binfo, lab_par, psi_par, q, d, solver, arms, want_Y=True)
    Y_mm = rules.pop("Y_pi_minimax"); fails = rules.pop("_fails")
    # extra linear arms: reuse, blind, hh_lift (best of 4 restarts per bin, BLUP with the pipeline ridge)
    rules["reuse"] = np.broadcast_to(np.eye(d), (N, K - 1, d, d)).copy()
    rules["blind"] = np.zeros((N, K - 1, d, d))
    lift = np.zeros((N, K - 1, d, d))
    labB = labeler(h[B])
    for bi in binfo:
        if bi is None:
            continue
        m = labB == bi["b"]
        S_ = KR.hh_moments(psi[B][m].astype(np.float64), rho[B][m])
        Gl, _ = KR.bm_lift(S_, q, d, 4, restarts=4, seed=seed)                                  # (q, d, R)
        for ii in np.where(lab_par == bi["b"])[0]:
            Gs = np.einsum("q,qdr->dr", psi_par[ii, 0], Gl)
            for k in range(1, K):
                Gt = np.einsum("q,qdr->dr", psi_par[ii, k], Gl)
                lift[ii, k - 1] = Gt @ np.linalg.solve(Gs.T @ Gs + KR.TAU * np.eye(Gs.shape[1]), Gs.T)
    rules["hh_lift"] = lift
    # measured risks per parent per arm (standardised units)
    per_parent = {}
    for arm, L in rules.items():
        pred = np.einsum("nkij,nej->neki", L, r0)
        per_parent[arm] = ((tk - pred) ** 2).sum(-1).mean((1, 2))                               # (N,)
    out = dict(cell=cell.name, seed=seed, q=q, d=d, bins=bins, solver_failures=int(fails), val_loss_A=float(vl), n_episodes=dict(A=int(nA), B=int(nB), C=int(len(eps_ids) - nA - nB)),
               sigma=sigma.tolist(), per_bin=[])
    Fs, idx = pid.gen_basis(q, d)
    maskC = C
    psiC, rhoC, epC = psi[maskC].astype(np.float64), rho[maskC], ep[maskC]
    labC = labeler(h[maskC])
    # fold-C raw moment regression per bin is implicit in certificate_ucb
    boot = np.random.default_rng(2026).multinomial(N, np.full(N, 1 / N), size=1000)
    for bi in binfo:
        if bi is None:
            out["per_bin"].append(None)
            continue
        b = bi["b"]
        P_ = np.where(lab_par == b)[0]
        if len(P_) == 0:                                   # no evaluation parent in this bin: nothing to compare
            out["per_bin"].append(None)
            continue
        entry = dict(b=b, n_parents=int(len(P_)), n_B=bi["n"], tau=bi["tau"], eta=bi["eta"], eta_p=bi["eta_p"], eta_n=bi["eta_n"], scale=bi["scale"], lam_min_over_scale=bi["lam_min"] / bi["scale"],
                     box=bi["box"], box_p=bi["box_p"], c1=bi["c1"], c2p=bi["c2p"], arms={})
        mC = labC == b
        entry["n_C"] = int(mC.sum())
        T = bi["T"]
        for arm, L in rules.items():
            Qb = sum(pid.Q_of(L[ii, k - 1], psi_par[ii, 0], psi_par[ii, k], d) for ii in P_ for k in range(1, K)) / (len(P_) * (K - 1))
            solver.set(T, bi["eta"])
            lo, hi = solver.support(Qb, -1)[0], solver.support(Qb, 1)[0]
            solver.set(T, bi["eta_p"])
            lop, hip = solver.support(Qb, -1)[0], solver.support(Qb, 1)[0]
            solver.set(T, bi["eta"])
            Ycert, _ = solver.dual_certificate(Qb)
            th, se, ucb = pid.certificate_ucb(Ycert, None, psiC[mC], rhoC[mC], epC[mC], None)
            ent = dict(lo=lo, hi=hi, lo_p=lop, hi_p=hip, measured=float(per_parent[arm][P_].mean()), ucb_agg=ucb, theta_agg=th, se_agg=se)
            if arm == "pi_minimax":
                Ybar = Y_mm[P_].reshape(-1, q * d, q * d).mean(0)
                th2, se2, ucb2 = pid.certificate_ucb(Ybar, None, psiC[mC], rhoC[mC], epC[mC], None)
                ent.update(ucb=ucb2, theta=th2, se=se2, covered=bool(ucb2 >= ent["measured"]))
            ent["covered_agg"] = bool(ucb >= ent["measured"])
            ent["inside"] = bool(lo - 1e-3 * hi <= ent["measured"] <= hi + 1e-3 * hi)
            ent["inside_p"] = bool(lop - 1e-3 * hip <= ent["measured"] <= hip + 1e-3 * hip)
            entry["arms"][arm] = ent
        # identified reuse risk from fold-B moments (K_s, M of the nearest completable matrix)
        Tc = bi["Tc"]
        idr = np.mean([np.trace(pid.UV(psi_par[ii, k], d) @ Tc @ pid.UV(psi_par[ii, k], d).T) - 2 * np.trace(pid.UV(psi_par[ii, k], d) @ Tc @ pid.UV(psi_par[ii, 0], d).T)
                       + np.trace(pid.UV(psi_par[ii, 0], d) @ Tc @ pid.UV(psi_par[ii, 0], d).T) for ii in P_ for k in range(1, K)])
        entry["reuse_identified"] = float(idr)
        out["per_bin"].append(entry)
    # overall (parent-weighted over bins) identified reuse value vs bootstrap interval of the measured reuse risk
    valid = [e for e in out["per_bin"] if e]
    w = np.array([e["n_parents"] for e in valid], float)
    out["reuse_identified_overall"] = float(np.sum([e["reuse_identified"] * e["n_parents"] for e in valid]) / w.sum())
    pr = per_parent["reuse"]
    sel = np.isin(lab_par, [e["b"] for e in valid])
    bt = (boot[:, sel] * pr[sel]).sum(1) / boot[:, sel].sum(1)
    out["reuse_measured_overall"] = float(pr[sel].mean()); out["reuse_measured_ci"] = [float(np.quantile(bt, .025)), float(np.quantile(bt, .975))]
    out["reuse_identified_inside_ci"] = bool(out["reuse_measured_ci"][0] <= out["reuse_identified_overall"] <= out["reuse_measured_ci"][1])
    # diagnostic: identified reuse risk from the evaluation population's OWN pooled factual marginals (all K actions of all parents, residuals
    # about the same mu^, parent clusters), i.e. without the factual-vs-population context shift; compared with the measured reuse risk of all parents
    Ppop = np.concatenate([psi_par[:, k] for k in range(K)])
    Ppop = np.concatenate([np.repeat(psi_par[:, k], E, 0) for k in range(K)])
    rpop = np.concatenate([r0.reshape(-1, d)] + [tk[:, :, k - 1].reshape(-1, d) for k in range(1, K)])
    clp = np.concatenate([np.repeat(np.arange(N), E) for _ in range(K)])
    Tp = pid.moment_regression(Ppop, rpop, episodes=clp)["T"]
    idp = np.mean([np.sum(pid.Q_of(np.eye(d), psi_par[n, 0], psi_par[n, k], d) * Tp) for n in range(N) for k in range(1, K)])
    out["reuse_identified_popmarginals_all_parents"] = float(idp)
    out["reuse_measured_all_parents"] = float(per_parent["reuse"].mean())
    out["reuse_measured_all_parents_ci"] = [float(np.quantile((boot * per_parent["reuse"]).sum(1) / N, .025)), float(np.quantile((boot * per_parent["reuse"]).sum(1) / N, .975))]
    out["blind_measured_overall"] = float(per_parent["blind"][sel].mean())
    out["measured_overall"] = {a: float(v[sel].mean()) for a, v in per_parent.items()}
    out["seconds"] = time.time() - t0
    return out
