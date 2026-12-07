"""G4 (internal/THEORY_v2.md 9.5): falsification and union of bases (Props 8, 9, 10), minutes.
usage: python3 experiments/paper_pi_g4.py        output: results/paper/raw/pi_g4.json
Real cells hand_affine100 and E1_nu50_gain_iid100 (privileged exact per-parent means, pooled factual marginals of all four actions, one bin, d = 2),
candidates x, abs, x_x3, cubic of cwk.pipeline.basis_features: tau_b / eta_b, lack-of-fit Wald test against the union of all candidates' products,
the Prop 8 union rule over the non-rejected set, the Prop 9 sensitivity curve eps -> B_eps(L) and the breakdown value eps* of pi_minimax against reuse.
Plus a synthetic d = 1 gain world where (1, x) and (1, |x|) have the same factual moments (sign ambiguity; Prop 8(3))."""
import sys, os, json, time, glob
sys.path.insert(0, "/home/user/world_models"); sys.path.insert(0, "/home/user/world_models/experiments")
import numpy as np
import torch
from scipy.stats import chi2
torch.set_num_threads(1)
from cwk import pid, pipeline as PL
from paper_pi_g2 import load_exact, DATA

RAWP = "/home/user/world_models/results/paper/raw"
KINDS = ["x", "abs", "x_x3", "cubic"]
CELLS = ["hand_affine100", "E1_nu50_gain_iid100"]


def union_features(af):
    cols = [np.ones(af.shape[:-1])] + [af[..., j] for j in range(af.shape[-1])] + [np.abs(af[..., j]) for j in range(af.shape[-1])] \
        + [af[..., j] ** 2 for j in range(af.shape[-1])] + [af[..., j] ** 3 for j in range(af.shape[-1])]
    return np.stack(cols, -1)


def lack_of_fit(Xi, Xu, Y, clusters, alpha=0.05):
    """Cluster-robust Wald test that the products of the union add nothing to the products of the candidate (stacked over outputs)."""
    n = len(Y)
    Z = Xu - Xi @ (np.linalg.pinv(Xi) @ Xu)
    u, s, vt = np.linalg.svd(Z, full_matrices=False)
    r = int((s > 1e-6 * s.max()).sum()) if s.max() > 1e-12 else 0
    if r == 0:
        return dict(stat=0.0, df=0, p=1.0, reject=False)
    Zr = u[:, :r] * s[:r]
    X = np.c_[Xi, Zr]
    A = X.T @ X / n
    Ai = np.linalg.pinv(A)
    beta = Ai @ (X.T @ Y / n)
    E = Y - X @ beta
    infl = (X @ Ai)[:, :, None] * E[:, None, :]                       # (n, p, my)
    _, inv = np.unique(clusters, return_inverse=True)
    sums = np.zeros((inv.max() + 1,) + infl.shape[1:])
    np.add.at(sums, inv, infl)
    p0 = Xi.shape[1]
    sel = sums[:, p0:, :].reshape(len(sums), -1)
    cov = sel.T @ sel / n ** 2
    b = beta[p0:, :].reshape(-1)
    stat_wald = float(b @ np.linalg.pinv(cov) @ b)
    df = len(b)
    p_wald = float(1 - chi2.cdf(stat_wald, df))
    # conservative version (the geometry of eta_n): ||b||^2 / lambda_max(cov) <= Wald statistic; used for the decision because the
    # pseudo-inverse Wald statistic is unstable when the number of clusters is not much larger than df
    stat = float(b @ b / np.linalg.eigvalsh(cov).max())
    p = float(1 - chi2.cdf(stat, df))
    # primary decision: cross-validated lack of fit (2-fold over parents; paired per-parent held-out loss, candidate minus union, one-sided t test)
    cv = cv_lack_of_fit(Xi, Xu, Y, clusters, alpha)
    return dict(stat=cv["t"], df=df, p=cv["p"], reject=cv["reject"], cv=cv, stat_cons=stat, p_cons=p, reject_cons=bool(p < alpha), stat_wald=stat_wald, p_wald=p_wald,
                reject_wald=bool(p_wald < alpha), n_clusters=int(len(sums)))


def cv_lack_of_fit(Xi, Xu, Y, clusters, alpha=0.05, seed=0):
    from scipy.stats import norm
    ids, inv = np.unique(clusters, return_inverse=True)
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, 2, len(ids))[inv]
    delta = np.zeros(len(ids)); cnt = np.zeros(len(ids))
    for f in (0, 1):
        tr, te = fold != f, fold == f
        losses = []
        for X in (Xi, Xu):
            beta = np.linalg.lstsq(X[tr], Y[tr], rcond=1e-10)[0]
            losses.append(((Y[te] - X[te] @ beta) ** 2).sum(1))
        d_ = losses[0] - losses[1]
        np.add.at(delta, inv[te], d_); np.add.at(cnt, inv[te], 1)
    m = cnt > 0
    pd_ = delta[m] / cnt[m]
    t = float(pd_.mean() / (pd_.std(ddof=1) / np.sqrt(len(pd_))))
    p = float(1 - norm.cdf(t))
    return dict(t=t, p=p, reject=bool(p < alpha), mean_loss_diff=float(pd_.mean()), n_parents=int(m.sum()))


def real_cell(name, nq=60, log=print):
    X = load_exact(name)
    res, psi0, E, K, N = X["res"], X["psi"], X["E"], X["K"], X["N"]
    d = 2
    D = np.load(glob.glob(f"{DATA}/{name}_pop_*.npz")[0], allow_pickle=True)
    af = (D["actions"][..., [0, 1]] / float(D["action_limit"]))                     # (N, K, 2)
    out = dict(cell=name, candidates={})
    rows_cl = np.concatenate([np.repeat(np.arange(N), E) for _ in range(K)])
    rall = np.concatenate([res[:, :, k].reshape(-1, d) for k in range(K)])
    Uall = union_features(af)                                                            # (N, K, m)
    Xu_rows = np.concatenate([np.repeat(Uall[:, k], E, 0) for k in range(K)])
    iu = np.triu_indices(Xu_rows.shape[1])
    Xu = Xu_rows[:, iu[0]] * Xu_rows[:, iu[1]]
    ju = np.triu_indices(d)
    Yall = (rall[:, :, None] * rall[:, None, :])[:, ju[0], ju[1]]
    solver_cache = {}
    cand = {}
    for kind in KINDS:
        feats = PL.basis_features(af, kind)                                              # (N, K, q)
        q = feats.shape[-1]
        Pall = np.concatenate([np.repeat(feats[:, k], E, 0) for k in range(K)])
        mr = pid.moment_regression(Pall, rall, delta=0.05, episodes=rows_cl)
        T = mr["T"]
        s = solver_cache.setdefault(q, pid.PISolver(q, d))
        s.set(T, 0.0)
        tau, Gc = s.completability()
        Tc = (Gc + pid.ptrans(Gc, q, d)) / 2
        eta = max(1.05 * tau, mr["eta"])
        _, prods = pid._products(Pall)
        lof = lack_of_fit(prods, Xu, Yall, rows_cl)
        scale = float(np.trace(T) / (q * d))
        rej_tau = bool(tau > mr["eta"])
        out["candidates"][kind] = dict(q=q, tau=float(tau), eta_n=float(mr["eta"]), eta=float(eta), tau_over_eta_n=float(tau / mr["eta"]), tau_over_scale=float(tau / scale),
                                       eta_over_scale=float(eta / scale), lam_min_T_over_scale=float(np.linalg.eigvalsh(T).min() / scale), reject_tau=rej_tau, lack_of_fit=lof,
                                       rejected=bool(rej_tau or lof["reject"]))
        cand[kind] = dict(T=T, Tc=Tc, q=q, feats=feats, eta=eta, scale=scale)
        log(f"[g4 {name}] {kind}: tau/eta_n {tau / mr['eta']:.3f} lack-of-fit p {lof['p']:.3g} (df {lof['df']}) rejected {out['candidates'][kind]['rejected']}", flush=True)
    keep = [k for k in KINDS if not out["candidates"][k]["rejected"]]
    out["non_rejected"] = keep
    # union rule over the non-rejected set on a subsample of queries; compare with each candidate's own minimax rule
    rng = np.random.default_rng(3)
    qs = [(int(rng.integers(N)), int(rng.integers(1, K))) for _ in range(nq)]
    blind_loss = own_loss = 0.0
    losses = {k: 0.0 for k in KINDS}
    uni_loss = 0.0
    hedge = []
    wc = {k: [] for k in KINDS}
    if len(keep) >= 1:
        eta_u = max(cand[k]["eta"] for k in keep)
        for (n, k) in qs:
            cl = [dict(T=cand[c]["T"], q=cand[c]["q"], u=cand[c]["feats"][n, 0], v=cand[c]["feats"][n, k]) for c in keep]
            Lu, t, wcs = pid.minimax_union(cl, eta_u)
            r0 = res[n, :, 0]; tg = res[n, :, k]
            uni_loss += ((tg - r0 @ Lu.T) ** 2).sum()
            blind_loss += (tg ** 2).sum()
            for c in KINDS:
                sc = solver_cache[cand[c]["q"]]
                sc.set(cand[c]["T"], cand[c]["eta"])
                Lc_ = sc.minimax_rule(cand[c]["feats"][n, 0], cand[c]["feats"][n, k])[0]
                losses[c] += ((tg - r0 @ Lc_.T) ** 2).sum()
                if c in keep:
                    hedge.append(float(np.abs(Lu - Lc_).max()))
            for c, w_ in zip(keep, wcs):
                wc[c].append(w_)
        out["union"] = dict(candidates=keep, n_queries=nq, eta_u=float(eta_u), score_union=float(100 * (1 - uni_loss / blind_loss)),
                            score_own_minimax={c: float(100 * (1 - losses[c] / blind_loss)) for c in KINDS},
                            median_abs_diff_union_vs_own=float(np.median(hedge)) if hedge else None,
                            worst_case_risk_of_union_rule_mean={c: float(np.mean(w)) for c, w in wc.items()})
    # Prop 9 sensitivity for basis x
    c = cand["x"]
    q = c["q"]; s = solver_cache[q]
    feats = c["feats"]
    Pall = np.concatenate([np.repeat(feats[:, k], E, 0) for k in range(K)])
    _, prods = pid._products(Pall)
    lam = float(np.linalg.eigvalsh(prods.T @ prods / len(prods)).min())
    Uq = [pid.UV(feats[n, 0], d) for (n, k) in qs]
    gbar = float(max(np.sqrt(np.trace(U @ c["Tc"] @ U.T)) for n in range(N) for U in [pid.UV(feats[n, kk], d) for kk in range(K)]))
    s.set(c["T"], c["eta"])
    Lmm = [s.minimax_rule(feats[n, 0], feats[n, k])[0] for (n, k) in qs]
    Lre = [np.eye(d) for _ in qs]
    Qmm = [pid.Q_of(L, feats[n, 0], feats[n, k], d) for L, (n, k) in zip(Lmm, qs)]
    Qre = [pid.Q_of(L, feats[n, 0], feats[n, k], d) for L, (n, k) in zip(Lre, qs)]
    # identified (point) risk of reuse from Tc
    id_reuse = float(np.mean([np.sum(Q * c["Tc"]) for Q in Qre]))
    id_mm_hi = float(np.mean([s.support(Q, 1)[0] for Q in Qmm]))

    def B_eps(Qs, Ls, eps):
        eta_b = (2 * gbar * eps + eps ** 2) / np.sqrt(lam)
        s.set(c["T"], c["eta"] + eta_b)
        tot = 0.0
        for Q, L in zip(Qs, Ls):
            R = max(s.support(Q, 1)[0], 0.0)
            tot += (np.sqrt(R) + eps + np.linalg.norm(L, 2) * eps) ** 2
        return tot / len(Qs)
    grid = gbar * np.array([0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64])
    curve = [dict(eps_over_gbar=float(e / gbar), B_pi_minimax=float(B_eps(Qmm, Lmm, e)), B_reuse=float(B_eps(Qre, Lre, e))) for e in grid]
    br = None
    for i, row in enumerate(curve):
        if row["B_pi_minimax"] >= id_reuse:
            br = row["eps_over_gbar"] if i == 0 else float(np.interp(id_reuse, [curve[i - 1]["B_pi_minimax"], row["B_pi_minimax"]], [curve[i - 1]["eps_over_gbar"], row["eps_over_gbar"]]))
            break
    out["prop9"] = dict(lam_min_features=lam, g_bar=gbar, reuse_identified_risk=id_reuse, pi_minimax_upper_at_eps0=id_mm_hi, curve=curve, eps_star_over_gbar=br,
                        eps_star=None if br is None else float(br * gbar), n_queries=nq)
    log(f"[g4 {name}] Prop 9: id reuse {id_reuse:.3f}, pi_minimax upper(eps=0) {id_mm_hi:.3f}, eps*/g_bar {br}", flush=True)
    return out


def synth_d1(n=40000, log=print):
    rng = np.random.default_rng(11)
    x = rng.uniform(-1, 1, (n, 1))
    xi = rng.standard_normal(n)
    nz = 0.05 ** 2
    rho = (x[:, 0] * xi + 0.05 * rng.standard_normal(n))[:, None]
    out = dict(world="d1_gain_x (loading = x, noise var 0.0025)", candidates={})
    feats = {"x": np.c_[np.ones(n), x[:, 0]], "abs": np.c_[np.ones(n), np.abs(x[:, 0])]}
    Xu = np.c_[np.ones(n), x[:, 0], np.abs(x[:, 0]), x[:, 0] ** 2]
    iu = np.triu_indices(Xu.shape[1])
    Xup = Xu[:, iu[0]] * Xu[:, iu[1]]
    cand = {}
    N1 = nz * np.eye(1)
    for kind, F in feats.items():
        mr = pid.moment_regression(F, rho, delta=0.05, N=N1)
        s = pid.PISolver(2, 1, N1); s.set(mr["Tn"], 0.0); tau, _ = s.completability()
        eta = max(1.05 * tau, mr["eta"])
        _, prods = pid._products(F)
        lof = lack_of_fit(prods, Xup, (rho[:, :, None] * rho[:, None, :])[:, 0, :], np.arange(n))
        out["candidates"][kind] = dict(tau=float(tau), eta_n=float(mr["eta"]), tau_over_eta_n=float(tau / mr["eta"]), lack_of_fit=lof, rejected=bool(tau > mr["eta"] or lof["reject"]),
                                       T=mr["Tn"].tolist())
        cand[kind] = dict(T=mr["Tn"], eta=eta)
    eta_u = max(c["eta"] for c in cand.values())
    queries = {"cross_zero": (-0.6, 0.5), "same_sign": (0.4, 0.7), "cross_zero_small": (-0.2, 0.2), "same_sign_neg": (-0.7, -0.3)}
    out["queries"] = {}
    for qn, (a, ap) in queries.items():
        fx = lambda t, kind: np.array([1.0, t]) if kind == "x" else np.array([1.0, abs(t)])
        cl = [dict(T=cand[k]["T"], q=2, u=fx(a, k), v=fx(ap, k)) for k in ("x", "abs")]
        Lu, t, wcs = pid.minimax_union(cl, eta_u, N1)
        own = {}
        for k in ("x", "abs"):
            s = pid.PISolver(2, 1, N1); s.set(cand[k]["T"], eta_u)
            Lk = s.minimax_rule(fx(a, k)[:], fx(ap, k)[:])[0]
            own[k] = dict(L=float(Lk[0, 0]), worst_case_under_x=None)
            for k2 in ("x", "abs"):
                s2 = pid.PISolver(2, 1, N1); s2.set(cand[k2]["T"], eta_u)
                own[k]["wc_under_" + k2] = float(s2.support(pid.Q_of(Lk, fx(a, k2), fx(ap, k2), 1), 1)[0] + float(Lk[0, 0] ** 2 * nz))
        # kernel values (population): K = x' x vs |x'||x|; M = x^2 + N
        M = a * a + nz
        out["queries"][qn] = dict(a=a, ap=ap, L_union=float(Lu[0, 0]), minimax_value=float(t), wc_union_rule={"x": wcs[0], "abs": wcs[1]}, own=own,
                                  K_x=a * ap, K_abs=abs(a) * abs(ap), M=M, BLUP_x=a * ap / M, BLUP_abs=abs(a) * abs(ap) / M,
                                  regret_lower_bound=float(0.25 * (a * ap - abs(a) * abs(ap)) ** 2 / M))
    log(f"[g4 synth d1] rejected {[(k, v['rejected']) for k, v in out['candidates'].items()]}; cross-zero union L {out['queries']['cross_zero']['L_union']:.3f}", flush=True)
    return out


if __name__ == "__main__":
    path = f"{RAWP}/pi_g4.json"
    log = lambda *a, **k: print(*a, flush=True)
    res = json.load(open(path)) if os.path.exists(path) else {}
    for nm in CELLS:
        if nm not in res:
            res[nm] = real_cell(nm, log=log)
            json.dump(res, open(path, "w"))
    if "synth_d1" not in res:
        res["synth_d1"] = synth_d1(log=log)
        json.dump(res, open(path, "w"))
