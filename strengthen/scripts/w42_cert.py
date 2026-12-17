"""Exchangeable finite-sample certificates for genkd models (PREREG_v4_2.md sections 2 (G5) and 5).

For a rule family with aggregated (Qbar, Wbar), a dual-feasible lambda (D* lambda >= Qbar, lambda_0 >= Wbar under unknown noise)
gives R <= sum_l <lambda_l, m_l> - <lambda_0, N_fix> + tr(Wbar N_fix), with m_l the population moment-regression coefficients
on h. With a KNOWN action design, g_i = sum_l (A_h^-1 h(a_i))_l rho_i^T lambda_l rho_i is unbiased for sum_l <lambda_l, m_l>,
and g_i lies in [B^2 min_a lambda_min(W(a)) ^ 0, B^2 max_a lambda_max(W(a)) v 0], W(a) = sum_l (A_h^-1 h(a))_l lambda_l, whenever
||rho|| <= B. EX-BET bounds E g at level delta.
I3 (the only pre-specified improvement): lambda minimising the standard dual objective <lambda, t_hat_B> + eta ||lambda||
plus kappa log(1/delta)/n_C * r(lambda), r(lambda) = B^2 max over the action grid of lambda_max(W(a)) (kappa = 1). (v4.2: the
eta-term keeps the problem bounded when t_hat is not completable, e.g. the quad basis in dm_control; any lambda fixed on
fold B gives a valid bound, so the choice of objective affects tightness only.)
"""
import numpy as np
import cvxpy as cp

import genkd as GK
import bounds as BD


def design_h(model, phi_fn, k, nodes=10):
    """A_h = E[h h^T] for actions uniform on [-1, 1]^k (Gauss-Legendre, exact for polynomials up to degree 2 nodes - 1)."""
    x, w = np.polynomial.legendre.leggauss(nodes)
    X = np.stack(np.meshgrid(*[x] * k, indexing="ij"), -1).reshape(-1, k)
    Wt = np.ones(len(X))
    for mg in np.meshgrid(*[w] * k, indexing="ij"):
        Wt = Wt * mg.ravel()
    Wt = Wt / Wt.sum()
    H = model.h_of(phi_fn(X))
    return (H * Wt[:, None]).T @ H


def repair_dual(model, lam, Q, W, Eh):
    """Exact dual feasibility (PROOF_REVIEW.md section 3.8). A solver's lambda satisfies D* lambda >= Q (and lambda_0 >= W
    under unknown noise) only to tolerance. Replace lambda_l by lambda_l + s E_pi[h_l(a)] I_d, which adds s P to D* lambda,
    P = E_pi[phi phi^T] kron I_d (positive definite for features linearly independent on the support), with
    s = max{0, -lambda_min(P^-1/2 (D* lambda - Q) P^-1/2), [unknown noise] -lambda_min(lambda_0 - W)} (times 1 + 1e-9).
    Returns (repaired lambda list, s)."""
    d = model.d
    Qs, Ws = (Q + Q.T) / 2, (W + W.T) / 2
    lam = [(x + x.T) / 2 for x in lam]
    P = model.Dstar_np([Eh[l] * np.eye(d) for l in range(model.r)])
    P = (P + P.T) / 2
    w, V = np.linalg.eigh(P)
    if w.min() <= 0:
        raise RuntimeError("dual repair: E[phi phi^T] is not positive definite")
    Pm = (V / np.sqrt(w)) @ V.T
    Y = model.Dstar_np(lam) - Qs
    s = max(0.0, -float(np.linalg.eigvalsh(Pm @ ((Y + Y.T) / 2) @ Pm).min()))
    if model.noise == "unknown":
        s = max(s, -float(np.linalg.eigvalsh(lam[0] - Ws).min()))
    s = s * (1 + 1e-9) + (1e-15 if s > 0 else 0.0)
    return [x + s * Eh[l] * np.eye(d) for l, x in enumerate(lam)], s


def dual_at(model, Q, W, Eh=None):
    """Standard certificate dual (genkd._cert_prob) at aggregated (Q, W). Returns (bound value, lambda list).
    v4.4: with Eh = E_pi[h(a)] (first column of A_h, h_0 = 1), lambda is repaired to exact dual feasibility (repair_dual);
    the certificate is then computed from the repaired lambda (its g-terms), never from the solver value."""
    p = model._cert_prob()
    p["Q"].value = (Q + Q.T) / 2
    p["W"].value = (W + W.T) / 2
    val = GK._solve(p["prob"])
    lam = [x.value.copy() for x in p["lam"]]
    if Eh is not None:
        lam, s = repair_dual(model, lam, Q, W, Eh)
        STATS_REPAIR["n"] += 1
        STATS_REPAIR["max_s"] = max(STATS_REPAIR["max_s"], s)
    return val + float(np.sum(W * model.Nfix)), lam


STATS_REPAIR = {"n": 0, "max_s": 0.0}


def g_exceed(g, hi):
    """Number of g_i above the grid-based hi (PROOF_REVIEW.md section 3.12: hi is a max over a grid and can be below the
    supremum over the continuous action box). v4.4 counts such points as exceedances; a certificate with an exceedance is
    not counted as covered in C1 (convention; PREREG_v4_4 section 5)."""
    return int(np.sum(np.asarray(g) > hi + 1e-12 * (1 + abs(hi))))


def W_of(lam, Ainv, H):
    C = H @ Ainv                                  # (n, r)
    return np.einsum("nl,lij->nij", C, np.stack(lam))


def g_terms(lam, Ainv, H, rho):
    return np.einsum("ni,nij,nj->n", rho, W_of(lam, Ainv, H), rho)


def g_range(lam, Ainv, Hgrid, B):
    ev = np.linalg.eigvalsh(W_of(lam, Ainv, Hgrid))
    return float(B ** 2 * min(ev.min(), 0.0)), float(B ** 2 * max(ev.max(), 0.0))


def shift(model, lam, W):
    """constant part: - <lambda_0, N_fix> + tr(W N_fix)."""
    return -float(np.sum(lam[0] * model.Nfix)) + float(np.sum(W * model.Nfix))


def dual_i3(model, Q, W, Ainv, Hgrid, B, n_C, delta=0.05, kappa=1.0):
    r, d = model.r, model.d
    lam = [cp.Variable((d, d), symmetric=True) for _ in range(r)]
    s = cp.Variable()
    cons = [model._Dstar_expr(lam) - (Q + Q.T) / 2 >> 0]
    if model.noise == "unknown":
        cons.append(lam[0] - (W + W.T) / 2 >> 0)
    C = Hgrid @ Ainv
    for g in range(len(Hgrid)):
        Wg = sum(C[g, l] * lam[l] for l in range(r) if abs(C[g, l]) > 1e-14)
        cons.append(Wg << s * np.eye(d))
    obj = model._dual_obj(lam) + kappa * np.log(1 / delta) / n_C * B ** 2 * cp.pos(s)
    GK._solve(cp.Problem(cp.Minimize(obj), cons))
    return [x.value.copy() for x in lam]


def ucbs(g, lo, hi, delta=0.05):
    return {k: fn(g, lo, hi, delta) for k, fn in BD.ALL.items()}
