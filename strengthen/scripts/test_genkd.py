"""Software tests T0(a)-(k) for genkd.py (PREREG_v4_2.md, section 2.1). They test code, not hypotheses.
v4.2 additions: T0(d) also pins the q = 1 unknown-noise minimax rule for N_lb > 0 (L = I/2 iff N_lb <= M/2, else
(1 - n_lb/m) I in the scalar case; review 2b); T0(j) tests zc against pid's zero-skew completion (N-7); T0(k) tests the
tau-centre (N-3); T0(l) tests the inaccurate-solve accounting (N-8).
v4.4 addition: T0(m) tests the general identified-risk constraint off the factual support (PROOF_REVIEW.md section 3.10).

Run: python3 strengthen/scripts/test_genkd.py            (full: 50 instances per test, 200 extremisers in (b))
     GENKD_QUICK=1 python3 strengthen/scripts/test_genkd.py   (5 instances, 20 extremisers; development only)
"""
import os
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/user/world_models")
import genkd as GK  # noqa: E402
from cwk import pid  # noqa: E402

QUICK = os.environ.get("GENKD_QUICK") == "1"
NI = 5 if QUICK else 50
NEXT = 20 if QUICK else 200
d = 2
TIMES = {}


def rand_gamma(rng, n, rank=None):
    B = rng.standard_normal((n, rank or n)) / np.sqrt(n)
    return B @ B.T + (0.05 * np.eye(n) if rank is None else 0)


def lin2_support(rng, S=2000):
    a = rng.uniform(-1, 1, (S, 2))
    return np.c_[np.ones(S), a]


def poly2_support(rng, S=2000):
    a = rng.uniform(-1, 1, S)
    return np.c_[np.ones(S), a, a ** 2]


def binary_support(rng, S=2000):
    m = rng.standard_normal(S)
    s = np.where(rng.uniform(size=S) < 0.5, 1.0, -1.0)
    return np.c_[np.ones(S), m, s]


# (f): poly2 with unknown noise has an empty L_id for every pair a != a' (test i), so it is excluded from (f)
F_CONFIGS = [(poly2_support, "known"), (binary_support, "unknown"), (lin2_support, "unknown"), (binary_support, "known"),
             (lin2_support, "known")]


def draw_pair(m, sup, rng):
    """a random query pair with non-empty L_id (under unknown noise and a binary code, cross-code pairs have none; see test i)."""
    for _ in range(100):
        u, v = sup[rng.integers(len(sup))], sup[rng.integers(len(sup))]
        L, ok = m.L_id(u, v)
        if ok:
            return u, v, L
    raise AssertionError("no pair with non-empty L_id")


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-12)


class T0(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        for k, v in TIMES.items():
            print(f"  [{k}] {v:.1f} s", file=sys.stderr)

    # (a) A1 and A2: genkd reproduces pid (L_sym, interval, certificate)
    def test_a_reproduces_pid(self):
        t0 = time.time()
        rng = np.random.default_rng(1)
        worst = dict(lid=0, iv=0, cert=0)
        for i in range(NI):
            sup = lin2_support(rng)
            q = 3; n = q * d
            N0 = 0.1 * np.eye(d) + 0.02 * np.ones((d, d))
            m = GK.GenKD(sup, d, "known", N0=N0)
            self.assertEqual(m.r, 6)
            G = rand_gamma(rng, n)
            Gs, _ = pid.split(G, q, d)
            u, v = sup[rng.integers(len(sup))], sup[rng.integers(len(sup))]
            # exact moments: L_id == L_sym
            m.set(m.D(G, N0), 0.0)
            L, ok = m.L_id(u, v)
            self.assertTrue(ok)
            U, V = GK.UV(u, d), GK.UV(v, d)
            Ls = pid.lsym(V @ Gs @ U.T, U @ Gs @ U.T + N0)
            worst["lid"] = max(worst["lid"], np.abs(L - Ls).max())
            # relaxed set: interval and certificate against pid
            E = rng.standard_normal((n, n)) * 0.01; E = pid.split(E + E.T, q, d)[0]
            T = Gs + E
            eta = 0.1 * np.linalg.norm(T)
            m.set(m.D(T, N0), eta)
            self.assertAlmostEqual(m.eta_val, eta, delta=1e-12 + 1e-9 * eta)
            Lr = rng.standard_normal((d, d))
            lo, hi, _, _ = m.interval(Lr, u, v)
            ps = pid.PISolver(q, d, N0); ps.set(T, eta)
            Q = pid.Q_of(Lr, u, v, d)
            nz = float(np.trace(Lr @ N0 @ Lr.T))
            plo, phi_ = ps.support(Q, -1)[0] + nz, ps.support(Q, 1)[0] + nz
            worst["iv"] = max(worst["iv"], rel(lo, plo), rel(hi, phi_))
            cv, _ = m.certificate(Lr, u, v)
            _, pv = ps.dual_certificate(Q)
            worst["cert"] = max(worst["cert"], rel(cv, pv + nz), rel(cv, hi))
        TIMES["a"] = time.time() - t0
        print(f"  T0(a) worst: {worst}", file=sys.stderr)
        self.assertLess(worst["lid"], 1e-6)
        self.assertLess(worst["iv"], 1e-6)
        self.assertLess(worst["cert"], 1e-6)

    # (b) A1 fails (poly2 scalar): risk of L_id constant across extremisers of S (tolerance 1e-4 relative)
    def _const_risk(self, support_fn, noise, seed, tag):
        t0 = time.time()
        rng = np.random.default_rng(seed)
        worst, spread_other = 0.0, []
        for i in range(NI):
            sup = support_fn(rng)
            q = sup.shape[1]; n = q * d
            N0 = 0.1 * np.eye(d)
            if noise == "known":
                m = GK.GenKD(sup, d, "known", N0=N0)
            else:
                m = GK.GenKD(sup, d, "unknown", N_lb=0.5 * N0)
            G = rand_gamma(rng, n)
            m.set(m.D(G, N0), 0.0)
            u, v, L = draw_pair(m, sup, rng)
            Rs, Rb = [], []
            for k in range(NEXT):
                C = rng.standard_normal((n, n)); W = rng.standard_normal((d, d))
                _, Gx, Nx = m.support(C + C.T, W + W.T, +1)
                Rs.append(m.risk(L, Gx, Nx, u, v))
                Rb.append(m.risk(np.eye(d), Gx, Nx, u, v))       # reuse: not identified in general
            Rs = np.array(Rs)
            worst = max(worst, (Rs.max() - Rs.min()) / abs(Rs.mean()))
            spread_other.append((max(Rb) - min(Rb)) / abs(np.mean(Rb)))
        TIMES[tag] = time.time() - t0
        print(f"  T0({tag}) worst relative spread of R(L_id): {worst:.2e}; reuse spread median {np.median(spread_other):.2e}",
              file=sys.stderr)
        return worst

    def test_b_poly2_constant_risk(self):
        self.assertLess(self._const_risk(poly2_support, "known", 2, "b"), 1e-4)

    def test_h_binary_unknown_noise_constant_risk(self):
        """(h) G2F-like basis (1, m, s), s in {-1, 1}, unknown noise with a lower bound."""
        self.assertLess(self._const_risk(binary_support, "unknown", 8, "h"), 1e-4)

    # (c) interval endpoints attained by feasible points (1e-4)
    def test_c_endpoints_feasible(self):
        t0 = time.time()
        rng = np.random.default_rng(3)
        for i in range(NI):
            sup = [poly2_support, binary_support, lin2_support][i % 3](rng)
            q = sup.shape[1]; n = q * d
            noise = "unknown" if i % 2 else "known"
            N0 = 0.1 * np.eye(d)
            m = GK.GenKD(sup, d, noise, N0=N0, N_lb=0.5 * N0)
            G = rand_gamma(rng, n)
            t = m.D(G, N0) + 0.01 * rng.standard_normal((m.r, d, d))
            m.set(t, 0.05)
            u, v = sup[rng.integers(len(sup))], sup[rng.integers(len(sup))]
            L = rng.standard_normal((d, d))
            lo, hi, (Gl, Nl), (Gh, Nh) = m.interval(L, u, v)
            for val, Gx, Nx in ((lo, Gl, Nl), (hi, Gh, Nh)):
                self.assertGreater(np.linalg.eigvalsh(Gx).min(), -1e-6)
                self.assertGreater(np.linalg.eigvalsh(Nx - m.Nfix).min(), -1e-6)
                if noise == "known":
                    self.assertLess(np.abs(Nx - N0).max(), 1e-12)
                res = m.wnorm(m.D(Gx, Nx) - m.t_hat)
                self.assertLessEqual(res, m.eta_val * (1 + 1e-4) + 1e-7)
                self.assertLess(rel(m.risk(L, Gx, Nx, u, v), val), 1e-4)
            self.assertLessEqual(lo, hi + 1e-7)
        TIMES["c"] = time.time() - t0

    # (d) q = 1, unknown noise, N_lb = 0: sym L_id = I/2 and the minimax rule is I/2 (it is NOT the blind rule)
    def test_d_q1_unknown_noise(self):
        t0 = time.time()
        rng = np.random.default_rng(4)
        for i in range(NI):
            sup = np.ones((100, 1))
            m = GK.GenKD(sup, d, "unknown", N_lb=np.zeros((d, d)))
            A = rng.standard_normal((d, d)); Mm = A @ A.T + 0.1 * np.eye(d)
            m.set(Mm[None], 0.02 * (i % 2))
            L, ok = m.L_id([1.0], [1.0])
            self.assertTrue(ok)
            self.assertLess(np.abs((L + L.T) / 2 - np.eye(d) / 2).max(), 1e-6)
            Lm, val = m.minimax([1.0], [1.0])
            self.assertLess(np.abs(Lm - np.eye(d) / 2).max(), 1e-5)
            _, hi_blind, _, _ = m.interval(np.zeros((d, d)), [1.0], [1.0])
            self.assertGreater(hi_blind, val * 1.5)                   # blind is strictly worse in the worst case
        TIMES["d"] = time.time() - t0

    # (d2) q = 1, unknown noise, N_lb > 0 (review 2b): scalar case M = m I, N_lb = c m I, eta = 0:
    #      minimax L = I/2 if c <= 1/2, else (1 - c) I. Matrix case: N_lb <= M/2 (random) gives I/2.
    def test_d2_q1_unknown_noise_nlb(self):
        sup = np.ones((100, 1))
        for c, expect in ((0.0, 0.5), (0.3, 0.5), (0.5, 0.5), (0.6, 0.4), (0.8, 0.2)):
            mm = 0.9
            m = GK.GenKD(sup, d, "unknown", N_lb=c * mm * np.eye(d))
            m.set((mm * np.eye(d))[None], 0.0)
            Lm, _ = m.minimax([1.0], [1.0])
            self.assertLess(np.abs(Lm - expect * np.eye(d)).max(), 1e-4, (c, Lm))
        rng = np.random.default_rng(41)
        for i in range(5 if QUICK else 20):
            A = rng.standard_normal((d, d)); Mm = A @ A.T + 0.2 * np.eye(d)
            B = rng.standard_normal((d, d)); Nl = B @ B.T
            w = np.linalg.eigvalsh(np.linalg.solve(np.linalg.cholesky(Mm / 2), np.linalg.solve(np.linalg.cholesky(Mm / 2), Nl).T))
            Nl = Nl * (0.95 / w.max())                                     # N_lb <= 0.95 M/2 in the Loewner order
            m = GK.GenKD(sup, d, "unknown", N_lb=Nl)
            m.set(Mm[None], 0.0)
            Lm, _ = m.minimax([1.0], [1.0])
            self.assertLess(np.abs(Lm - np.eye(d) / 2).max(), 1e-4, (i, Lm))

    # (e) the minimax SDP value equals max_S R(L*) (interval SDP at the returned rule), 1e-5 relative
    def test_e_minimax_value(self):
        t0 = time.time()
        rng = np.random.default_rng(5)
        worst = 0.0
        for i in range(NI):
            sup = [poly2_support, binary_support, lin2_support][i % 3](rng)
            q = sup.shape[1]; n = q * d
            noise = "unknown" if i % 2 else "known"
            N0 = 0.1 * np.eye(d)
            m = GK.GenKD(sup, d, noise, N0=N0, N_lb=0.5 * N0)
            G = rand_gamma(rng, n)
            m.set(m.D(G, N0) + 0.01 * rng.standard_normal((m.r, d, d)), 0.05)
            u, v = sup[rng.integers(len(sup))], sup[rng.integers(len(sup))]
            L, val = m.minimax(u, v)
            _, hi, _, _ = m.interval(L, u, v)
            worst = max(worst, rel(val, hi))
        TIMES["e"] = time.time() - t0
        print(f"  T0(e) worst relative gap minimax value vs interval max: {worst:.2e}", file=sys.stderr)
        self.assertLess(worst, 1e-5)

    # (f) exact moments: Gamma in S and R(L_id; Gamma) = identified value (1e-6 relative)
    def test_f_exact_moments(self):
        t0 = time.time()
        rng = np.random.default_rng(6)
        worst = 0.0
        for i in range(NI):
            fn, noise = F_CONFIGS[i % len(F_CONFIGS)]
            sup = fn(rng)
            q = sup.shape[1]; n = q * d
            N0 = 0.1 * np.eye(d)
            m = GK.GenKD(sup, d, noise, N0=N0, N_lb=0.5 * N0)
            G = rand_gamma(rng, n)
            m.set(m.D(G, N0), 0.0)
            self.assertLess(m.wnorm(m.D(G, N0) - m.t_hat), 1e-12)
            u, v, L = draw_pair(m, sup, rng)
            worst = max(worst, rel(m.risk(L, G, N0, u, v), m.identified_risk(L, u, v)))
        TIMES["f"] = time.time() - t0
        print(f"  T0(f) worst relative error of the identified risk: {worst:.2e}", file=sys.stderr)
        self.assertLess(worst, 1e-6)

    # (i) unknown noise: L_id is empty for cross-code pairs of a binary code and for all pairs of poly2; non-empty under known noise
    def test_i_binary_unknown_noise_empty_lid(self):
        rng = np.random.default_rng(9)
        sup = binary_support(rng)
        for noise in ("known", "unknown"):
            m = GK.GenKD(sup, d, noise, N0=0.1 * np.eye(d), N_lb=0.05 * np.eye(d))
            m.set(m.D(rand_gamma(rng, 6), 0.1 * np.eye(d)), 0.0)
            for _ in range(20):
                u, v = sup[rng.integers(len(sup))], sup[rng.integers(len(sup))]
                _, ok = m.L_id(u, v)
                self.assertEqual(ok, noise == "known" or u[2] == v[2])
        # poly2 scalar + unknown noise: the tau-even direction forces sym L = 0, the noise direction sym L = I/2: empty for a != a'
        sup = poly2_support(rng)
        m = GK.GenKD(sup, d, "unknown", N_lb=0.05 * np.eye(d))
        m.set(m.D(rand_gamma(rng, 6), 0.1 * np.eye(d)), 0.0)
        for _ in range(20):
            u, v = sup[rng.integers(len(sup))], sup[rng.integers(len(sup))]
            self.assertFalse(m.L_id(u, v)[1])


    # (j) zc (N-7): under A1 and A2 with exact moments, zc equals pid's zero-skew completion V T_c U^T (U T_c U^T + N)^-1,
    #     T_c the tau-even part of Gamma; it does not depend on the statistical radius eta_n (tau-centre, N-3).
    def test_j_zc_equals_pid_zero_skew(self):
        rng = np.random.default_rng(10)
        worst, worst_eta = 0.0, 0.0
        for i in range(NI):
            sup = lin2_support(rng)
            q = 3; n = q * d
            N0 = 0.1 * np.eye(d) + 0.02 * np.ones((d, d))
            m = GK.GenKD(sup, d, "known", N0=N0)
            G = rand_gamma(rng, n)
            Gs, _ = pid.split(G, q, d)
            u, v = sup[rng.integers(len(sup))], sup[rng.integers(len(sup))]
            U, V = GK.UV(u, d), GK.UV(v, d)
            ref = V @ Gs @ U.T @ np.linalg.inv(U @ Gs @ U.T + N0)
            m.set(m.D(G, N0), 0.0)
            Lz = m.zc(u, v)
            worst = max(worst, np.abs(Lz - ref).max())
            m.set(m.D(G, N0), 0.3)                                    # large statistical radius: zc unchanged
            worst_eta = max(worst_eta, np.abs(m.zc(u, v) - Lz).max())
        print(f"  T0(j) zc vs pid zero-skew: {worst:.2e}; change with eta_n: {worst_eta:.2e}", file=sys.stderr)
        self.assertLess(worst, 1e-5)
        self.assertLess(worst_eta, 1e-5)

    # (k) tau-centre (N-3): the centre (minimum-norm point) lies in the ball of radius eta_c = max(1.05 tau, 1e-8) around
    #     t_hat, does not move with eta_n, and is at least as close to t_hat as the v4.1 eta-centre
    def test_k_tau_centre(self):
        rng = np.random.default_rng(11)
        for i in range(max(3, NI // 5)):
            sup = [binary_support, lin2_support, poly2_support][i % 3](rng)
            q = sup.shape[1]; n = q * d
            noise = "unknown" if i % 2 else "known"
            N0 = 0.1 * np.eye(d)
            m = GK.GenKD(sup, d, noise, N0=N0, N_lb=0.5 * N0)
            t = m.D(rand_gamma(rng, n), N0) + 0.05 * rng.standard_normal((m.r, d, d))
            m.set(t, 0.0)
            Gc, Nc = m.centre()
            r_tau = m.wnorm(m.D(Gc, Nc) - m.t_hat)
            self.assertLessEqual(r_tau, m.eta_c_val * (1 + 1e-4) + 1e-7)
            m.set(t, 0.5)
            self.assertAlmostEqual(m.eta_c_val, max(1.05 * m.tau, m.tau + 1e-7 * (1 + m.wnorm(m.t_hat)), GK.ETA_FLOOR), delta=1e-9)
            Gc2, Nc2 = m.centre()
            self.assertLess(np.abs(Gc2 - Gc).max(), 1e-4)
            Ge, Ne = m.centre("eta")
            self.assertLessEqual(r_tau, m.wnorm(m.D(Ge, Ne) - m.t_hat) + 1e-7)

    # (l) inaccurate-solve accounting (N-8): counters exist and every inaccurate solve is either confirmed or failed
    def test_l_inaccurate_accounting(self):
        for k in ("inaccurate", "inaccurate_ok", "inaccurate_fail"):
            self.assertIn(k, GK.STATS)
        self.assertEqual(GK.STATS["inaccurate"], GK.STATS["inaccurate_ok"] + GK.STATS["inaccurate_fail"])
        print(f"  T0(l) solver stats: {GK.STATS}", file=sys.stderr)

    # (g) dimension of ker D matches the theory
    def test_g_kernel_dimensions(self):
        rng = np.random.default_rng(7)
        nskew = d * (d - 1) // 2
        nsym = d * (d + 1) // 2
        # A1 + A2, q = 3 (lin2): tau-odd only, C(q,2) * C(d,2)
        m = GK.GenKD(lin2_support(rng), d, "known")
        self.assertEqual(len(m.kerD_basis()), 3 * nskew)
        # unknown noise adds one symmetric d x d block
        m = GK.GenKD(lin2_support(rng), d, "unknown")
        self.assertEqual(len(m.kerD_basis()), 3 * nskew + nsym)
        # poly2 scalar: tau-odd (3) + tau-even direction X_11 = 2E, sym X_02 = -E (one per symmetric E: 3)
        m = GK.GenKD(poly2_support(rng), d, "known")
        self.assertEqual(m.r, 5)
        self.assertEqual(len(m.kerD_basis()), 3 * nskew + nsym)
        # binary code (1, m, s): E_00 - E_ss direction
        m = GK.GenKD(binary_support(rng), d, "known")
        self.assertEqual(m.r, 5)
        self.assertEqual(len(m.kerD_basis()), 3 * nskew + nsym)
        # the G2F primary basis (1, m) satisfies A1
        sup = np.c_[np.ones(500), rng.standard_normal(500)]
        m = GK.GenKD(sup, d, "known")
        self.assertEqual(m.r, 3)
        self.assertEqual(len(m.kerD_basis()), nskew)
        # every kernel element is mapped to zero
        m = GK.GenKD(poly2_support(rng), d, "unknown")
        for X, Z in m.kerD_basis():
            self.assertLess(np.abs(m.D(X, Z)).max(), 1e-10)

    def test_m_lid_off_support(self):
        """T0(m) (PROOF_REVIEW.md section 3.10): the identified-risk constraint uses tr(V X V^T). Support {0, 1} with
        phi = (1, a) (so a^2 = a on the support), a = 0, a' = 2 (off the support): R(L_id) is constant along every ker-D
        direction; on-support queries give the registered right-hand side -tr Z."""
        rng = np.random.default_rng(11)
        sup = np.c_[np.ones(400), rng.integers(0, 2, 400).astype(float)]
        for noise in ("known", "unknown"):
            m = GK.GenKD(sup, d, noise)
            ker = m.kerD_basis()
            self.assertGreater(len(ker), 0)
            m.set(m.D(rand_gamma(rng, m.n), np.eye(d) * 0.1 if noise == "unknown" else None), 0.0)
            for u, v in (([1.0, 0.0], [1.0, 2.0]), ([1.0, 1.0], [1.0, 0.0]), ([1.0, 0.0], [1.0, 1.0])):
                u, v = np.array(u), np.array(v)
                L, ok = m.L_id(u, v, ker=ker)
                if not ok:
                    continue
                U, V = GK.UV(u, d), GK.UV(v, d)
                for X, Z in ker:
                    dR = np.trace(V @ X @ V.T) - 2 * np.sum(L * (V @ X @ U.T)) + np.trace(L @ (U @ X @ U.T + Z) @ L.T)
                    self.assertLess(abs(dR), 1e-7, (noise, u, v))
                if v[1] in (0.0, 1.0):                         # on the support the general form equals -tr Z
                    A, b = m.lid_constraints(u, v, ker)
                    self.assertTrue(np.allclose(b, [-np.trace(Z) for _, Z in ker], atol=1e-9))


if __name__ == "__main__":
    unittest.main(verbosity=2)
