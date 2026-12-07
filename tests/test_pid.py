"""Unit tests of cwk/pid.py (internal/THEORY_v2.md section 9.1). Run: python3 -m pytest tests/test_pid.py  or  python3 tests/test_pid.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy.linalg import null_space
from cwk import pid
from cwk.pid import *

TOL = 1e-4


def rel(a, b):
    return abs(a - b) / max(1.0, abs(b))


def rand_world(rng, q, d, r):
    B = rng.standard_normal((q * d, r))
    return B @ B.T


def test_symmetric_rule_degenerate_interval():
    rng = np.random.default_rng(0)
    for (q, d, r) in [(2, 2, 4), (3, 2, 4), (2, 3, 5)]:
        G0 = rand_world(rng, q, d, r); GS, _ = split(G0, q, d)
        u, v = np.r_[1, rng.uniform(-1, 1, q - 1)], np.r_[1, rng.uniform(-1, 1, q - 1)]
        N = 0.1 * np.eye(d)
        Ls = rng.standard_normal((d, d)); Ls = Ls + Ls.T
        for L in (Ls, np.eye(d), np.zeros((d, d))):
            lo, hi = risk_interval(Q_of(L, u, v, d), GS, q, d, 0.0, float(np.trace(L @ N @ L.T)))
            assert hi - lo < TAL(1e-5, G0), (q, d, lo, hi)
            assert rel(lo, risk(L, G0, N, u, v)) < TOL
        Lg = rng.standard_normal((d, d))
        lo, hi = risk_interval(Q_of(Lg, u, v, d), GS, q, d, 0.0)
        assert hi - lo > 1e-3 and lo - 1e-6 <= risk(Lg, G0, np.zeros((d, d)), u, v) <= hi + 1e-6


def TAL(x, G0):
    return x * max(1.0, np.trace(G0))


def test_primal_dual_known_and_unknown_N():
    rng = np.random.default_rng(1)
    for (q, d, r) in [(2, 2, 4), (3, 2, 6), (2, 3, 6)]:
        G0 = rand_world(rng, q, d, r); GS, _ = split(G0, q, d); n = q * d
        u, v = np.r_[1, rng.uniform(-1, 1, q - 1)], np.r_[1, rng.uniform(-1, 1, q - 1)]
        L = rng.standard_normal((d, d)); Q = Q_of(L, u, v, d)
        pv, _ = support(Q, GS, q, d, 0.0, 1)
        Y, dv = dual_certificate(Q, GS, q, d, 0.0)
        assert rel(pv, dv) < 5 * TOL, (pv, dv)                     # (4.3)
        # (3.3): unknown N, T_T = Gamma_S with N added to block 00
        N0 = 0.3 * np.eye(d); GT = GS.copy(); GT[:d, :d] += N0
        pv, _ = support(Q, GT, q, d, 0.0, 1, unknown_N=True, W=L.T @ L)
        Y2, dv2 = dual_certificate(Q, GT, q, d, 0.0, unknown_N=True, L=L)
        assert rel(pv, dv2) < 5 * TOL, (pv, dv2)
        # (4.4): the certificate bounds the true risk
        assert risk(L, G0, N0 * 0, u, v) <= np.sum(Y * GS) + 1e-6


def test_minimax_equals_projection_formula_and_clip():
    rng = np.random.default_rng(2)
    J = J2
    for (q, d, r) in [(2, 2, 4), (3, 2, 6), (3, 2, 3)]:
        G0 = rand_world(rng, q, d, r); GS, _ = split(G0, q, d); N = 0.05 * np.eye(d)
        T = GS.copy()                                              # known N: T = Gamma_S (N not part of Gamma)
        for _ in range(3):
            u, v = np.r_[1, rng.uniform(-1, 1, q - 1)], np.r_[1, rng.uniform(-1, 1, q - 1)]
            U, V = UV(u, d), UV(v, d)
            pw = pointwise_d2(T, 0.0, u, v, N)
            Ks, M = pw["Ks"], pw["M"]
            Lm, Y, val = minimax_rule(T, 0.0, u, v, N)
            Ls = lsym(Ks, M)
            Rplus = float(np.trace(V @ GS @ V.T) - np.trace(Ls @ Ks))      # tr C(a') = tr V Gamma V^T (identified)
            dstar = pw["delta_star"]; Dstar = dstar * J
            assert np.abs((Ls @ M - Ks) - Dstar).max() < 1e-8          # D* = L_sym M - K_s
            Mi = np.linalg.inv(M)
            dist2 = (dstar - pw["delta_mm"]) ** 2 * np.trace(Mi)
            assert rel(val, Rplus - dist2) < TOL, (val, Rplus - dist2)
            assert np.abs(Lm - pw["L_mm"]).max() < 2e-3 * max(1, np.abs(Lm).max()), (Lm, pw["L_mm"])
            # worst-case risk of L° equals the value (saddle)
            wc = support(Q_of(Lm, u, v, d), GS, q, d, 0.0, 1)[0] + float(np.trace(Lm @ N @ Lm.T))
            assert rel(wc, val) < 5 * TOL


def test_midpoint_equalises_regret():
    rng = np.random.default_rng(3)
    q, d = 2, 2
    G0 = rand_world(rng, q, d, 4); GS, _ = split(G0, q, d); N = 0.05 * np.eye(d)
    u, v = np.array([1, 0.6]), np.array([1, -0.5]); U, V = UV(u, d), UV(v, d)
    pw = pointwise_d2(GS, 0.0, u, v, N)
    Lc = pw["L_c"]; Mi = np.linalg.inv(pw["M"]); tm = np.trace(Mi)
    regs = []
    for delta in (pw["delta_minus"], pw["delta_plus"]):
        Ks = pw["Ks"]; K = Ks + delta * J2
        # world with skew coordinate delta: regret of Lc vs its BLUP = ||Lc M - K||_M^2
        regs.append(mnorm2(Lc @ pw["M"] - K, pw["M"]))
    assert abs(regs[0] - regs[1]) < 1e-8 * max(1, regs[0])
    assert rel(regs[0], (pw["delta_plus"] - pw["delta_minus"]) ** 2 * tm / 4) < 1e-8     # Thm 5(3): r^2 = width^2 tr M^{-1} / 4


def test_sandwich_closes_in_d3():
    rng = np.random.default_rng(4)
    q, d = 2, 3
    B = rng.standard_normal((q * d, 6)); G0 = B @ B.T; GS, _ = split(G0, q, d); N = 0.1 * np.eye(d)
    u, v = np.array([1, 0.3]), np.array([1, -0.6]); U, V = UV(u, d), UV(v, d)
    M = U @ G0 @ U.T + N; Mi = np.linalg.inv(M); SB = skew_basis(d)
    H = np.array([[np.trace(a @ Mi @ b.T) for b in SB] for a in SB])
    w, Vv = np.linalg.eigh(H); Hh = Vv @ np.diag(np.sqrt(w)) @ Vv.T
    solver = PISolver(q, d, N); solver.set(GS, 0.0)
    # D coordinates omega_i = <D, SB_i>/2 with D = skew(V Gamma U^T): linear in Gamma
    Cs = []
    for b in SB:
        A = U.T @ b.T @ V
        Cs.append((A + A.T) / 4)
    Cs = np.array(Cs)

    def support_fn(g):
        gg = np.linalg.solve(Hh, g)                       # y = Hh omega  =>  g . y = (Hh g) . omega  (Hh symmetric)
        gg = Hh @ g
        C = np.tensordot(gg, Cs, 1)
        h, G = solver.support(C, 1)
        om = np.array([np.sum(C_ * G) for C_ in Cs])
        return h, Hh @ om
    res = chebyshev_sandwich(support_fn, 3, 100)
    assert res["r_out2"] - res["r_in2"] < 2e-3 * max(res["r_out2"], 1e-9) + 1e-6, res
    assert res["r_in2"] <= res["r_out2"] * (1 + 1e-4), res


def test_rotation_world_interval():
    q, d = 2, 2
    B = np.vstack([np.eye(2), J2])                    # G(x) = I + x J, r = 2
    G0 = B @ B.T; GS, A0 = split(G0, q, d)
    F = calA({(0, 1): E0}, q, d)
    s = PISolver(q, d); s.set(GS, 0.0)
    hi = s.support(F, 1)[0] / np.sum(F * F); lo = s.support(F, -1)[0] / np.sum(F * F)
    assert abs(lo + 1) < 1e-4 and abs(hi - 1) < 1e-4, (lo, hi)


def width_slope(T, F, q, d, etas=(1e-6, 1e-5, 1e-4, 1e-3)):
    ws = [width_in_direction(T, F, q, d, e) for e in etas]
    return np.polyfit(np.log10(etas), np.log10(ws), 1)[0], ws


def test_misalignment_world():
    q, d = 3, 2
    Bm = np.zeros((6, 1)); Bm[2:4, 0] = J2[:, 0]; Bm[4:6, 0] = J2[:, 1]      # B_1 = e_2, B_2 = -e_1
    G0 = Bm @ Bm.T; GS, A0 = split(G0, q, d)
    F12 = calA({(1, 2): E0}, q, d)
    assert abs(np.sum(A0 * F12) / np.sum(F12 * F12) - 0.5) < 1e-12           # alpha_12 = 0.5
    assert abs(np.linalg.eigvalsh(GS).min() + 0.5) < 1e-12                   # lambda_min(Gamma_S) = -1/2
    assert pinned_certificate(G0, q, d) == (True, True)
    c1, c2p = stable_pinned_certificate(G0, q, d)
    assert c1 and c2p
    s = PISolver(q, d); s.set(GS, 0.0)
    nrm = np.sum(F12 * F12)
    assert abs(s.support(F12, 1)[0] - s.support(F12, -1)[0]) / nrm < 1e-4     # a point
    assert abs(s.support(F12, 1)[0] / nrm - 0.5) < 1e-4
    slope, _ = width_slope(GS, F12, q, d)
    assert abs(slope - 1.0) < 0.1, slope


def test_referee_world_fragile():
    q, d = 2, 2
    F = calA({(0, 1): E0}, q, d)                       # kron(E, J) up to sign
    rng = np.random.default_rng(3)
    w, Vv = np.linalg.eigh(F)
    xp, xm = Vv[:, w > 0], Vv[:, w < 0]
    R = np.linalg.qr(rng.standard_normal((2, 2)))[0]
    K = (xp + xm @ R) / np.sqrt(2)
    B = null_space(K.T) @ rng.standard_normal((2, 2)); G0 = B @ B.T; GS, _ = split(G0, q, d)
    c1, c2, c2p = pid._cert(G0, q, d)
    assert c1 and c2 and not c2p, (c1, c2, c2p)
    slope, ws = width_slope(GS, F, q, d)
    assert abs(slope - 0.5) < 0.1, (slope, ws)


def test_certificate_ucb_runs_and_covers():
    rng = np.random.default_rng(5)
    q, d, n = 2, 2, 20000
    B = rng.standard_normal((q * d, 4)); G0 = B @ B.T
    psi = np.c_[np.ones(n), rng.uniform(-1, 1, n)]
    Gs = np.einsum("nq,qdr->ndr", psi, B.reshape(q, d, -1))
    rho = np.einsum("ndr,nr->nd", Gs, rng.standard_normal((n, 4)))
    GS, _ = split(G0, q, d)
    u, v = np.array([1, 0.6]), np.array([1, -0.5]); N = np.zeros((2, 2))
    T1 = moment_regression(psi[:n // 2], rho[:n // 2], delta=0.05, episodes=np.arange(n // 2))
    tau, Tc = completability(T1["T"], q, d)
    Lm, Y, val = minimax_rule(T1["T"], max(1.05 * tau, T1["eta"]), u, v, N)
    Ycert, _ = dual_certificate(Q_of(Lm, u, v, d), T1["T"], q, d, max(1.05 * tau, T1["eta"]))
    th, se, ucb = certificate_ucb(Ycert, Lm, psi[n // 2:], rho[n // 2:], np.arange(n // 2), N)
    assert ucb >= risk(Lm, G0, N, u, v) - 1e-9 and se > 0


if __name__ == "__main__":
    import time
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            t = time.time(); fn(); print(f"PASS {name} ({time.time() - t:.1f}s)", flush=True)
