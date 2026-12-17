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


def dual_at(model, Q, W):
    """Standard certificate dual (genkd._cert_prob) at aggregated (Q, W). Returns (bound value, lambda list)."""
    p = model._cert_prob()
    p["Q"].value = (Q + Q.T) / 2
    p["W"].value = (W + W.T) / 2
    val = GK._solve(p["prob"])
    return val + float(np.sum(W * model.Nfix)), [x.value.copy() for x in p["lam"]]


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
