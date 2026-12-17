"""Correctness tests for fastsdp.py (seconds of CPU, one thread).

References: (i) the generic programs of genkd.py; (ii) solver-free closed forms (Example 1 of the paper, the d = 2 clip
formula); (iii) primal sampling of the fibre (feasible points must give risks inside the interval, below the certificate,
and minimax objective values below the minimax value). Edge cases: point identification with a singular Gamma_0 (no Slater
point: the certificate must stay valid), an executed action outside the factual support (ValueError), a centre farther
from t_hat than eta (inner_valid = False), p0 = 0. The matrix-free (ADMM) path is checked against the conic path, against
closed forms for p0 = 1, without a Slater point, and for the feasibility of its lower-end points against the UNSHIFTED S_0
(centre infeasible by 1e-3, so the shift of S_0 is large enough to be seen). The set-up memory estimate is checked against
the benchmark cap.

At "exact moments" (t_hat = D(Gamma_0, N_0)) genkd's centre is taken in a ball of radius ~1e-7 around t_hat while eta ~ 1e-8,
so r_c > eta and inner_valid is False there (Prop. fibre (4)); agreement is then to O(r_c).

Run: OMP_NUM_THREADS=1 python3 strengthen/scripts/test_fastsdp.py
"""
import os
import sys
import time
import unittest

import numpy as np
from scipy.linalg import solve_sylvester

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import genkd as GK  # noqa: E402
import fastsdp as FS  # noqa: E402

TOL = 1e-5          # values (relative); observed worst differences are printed
TOL_RULE = 1e-3     # minimax-rule entries (the rule is less well conditioned than its value)
J0 = np.array([[0.0, 1.0], [-1.0, 0.0]])


def rand_gamma(rng, n):
    B = rng.standard_normal((n, n)) / np.sqrt(n)
    return B @ B.T + 0.05 * np.eye(n)


def support(kind, rng, S=400):
    a = rng.uniform(-1, 1, S)
    if kind == "lin1":                      # phi = (1, a): A1 holds, p0 = 1 under A2 and d = 2 (closed-form path)
        return np.c_[np.ones(S), a]
    if kind == "lin2":                      # phi = (1, a1, a2): A1 holds, p0 = 3 under A2, d = 2
        return np.c_[np.ones(S), a, rng.uniform(-1, 1, S)]
    if kind == "lin3":                      # phi = (1, a1, a2, a3): with d = 4, nbar = 16, p0 = 36
        return np.c_[np.ones(S), a, rng.uniform(-1, 1, S), rng.uniform(-1, 1, S)]
    if kind == "poly2":                     # phi = (1, a, a^2): A1 fails
        return np.c_[np.ones(S), a, a ** 2]
    if kind == "binary":                    # phi = (1, z), z in {-1, 1}: A1 fails (z^2 = 1)
        return np.c_[np.ones(S), np.where(a > 0, 1.0, -1.0)]
    if kind == "const":                     # q = 1: p0 = 0 under A2
        return np.ones((S, 1))
    raise ValueError(kind)


def rel(a, b):
    return abs(a - b) / (1 + abs(b))


def build(kind, noise, seed, relax=0.0, d=2, G=None, centre=None):
    rng = np.random.default_rng(seed)
    sup = support(kind, rng)
    q = sup.shape[1]
    N0 = 0.1 * np.eye(d) + 0.02 * np.ones((d, d))
    m = GK.GenKD(sup, d, "known", N0=N0) if noise == "known" else GK.GenKD(sup, d, "unknown", N_lb=0.3 * N0)
    G = rand_gamma(rng, q * d) if G is None else G
    t = m.D(G, N0)
    if relax > 0:
        E = rng.standard_normal(t.shape) * relax
        t = t + (E + np.transpose(E, (0, 2, 1))) / 2
    m.set(t, relax * 3 * np.sqrt(t.size))
    return m, FS.FibreSDP(m, sup, centre=centre), sup, rng


def pair(sup, rng):
    return sup[rng.integers(len(sup))], sup[rng.integers(len(sup))]


def blp_value(gk, G, N, u, v):
    """min_L R(L; G, N) = tr C - ||K||_M^2 (independent of fastsdp)."""
    d = gk.d
    U, V = GK.UV(u, d), GK.UV(v, d)
    M = U @ G @ U.T + N
    K = V @ G @ U.T
    return float(np.trace(V @ G @ V.T) - np.trace(K @ np.linalg.solve(M, K.T)))


def check_feasible(tc, m, f, lam, L, u, v):
    Q = m.Q_of(L, u, v, m.d)
    tc.assertGreaterEqual(np.linalg.eigvalsh(m.Dstar_np(lam) - Q).min(), -1e-10)
    if f.unknown:
        tc.assertGreaterEqual(np.linalg.eigvalsh(lam[0] - L.T @ L).min(), -1e-10)


def sample_fibre(f, rng, k):
    """k feasible fibre points: random directions in ker D, shrunk from the Slater point X_int (exact eigenvalue test)."""
    out = []
    for _ in range(k):
        dx = rng.standard_normal(f.p0)
        Xb = sum(c * Bk for c, Bk in zip(dx, f.B))
        tmax = f._shrink(f.X_int + 1e3 * Xb) * 1e3            # largest feasible step along Xb (up to the factor 1e3)
        X = f.X_int + rng.uniform(0, 1) * tmax * Xb
        if f._lmin_full(X) >= 0:
            out.append(np.array([np.sum(X * Bk) for Bk in f.B]))
    return out


class TestFibre(unittest.TestCase):
    CASES = [("lin1", "known", 1, 2), ("lin2", "known", 2, 2), ("poly2", "known", 3, 2), ("lin1", "unknown", 4, 2),
             ("lin1", "known", 9, 3)]

    def test_p0(self):
        dims = {}
        for kind, noise, seed, d in self.CASES:
            _, f, _, _ = build(kind, noise, seed, d=d)
            dims[(kind, noise, d)] = f.p0
        self.assertEqual(dims[("lin1", "known", 2)], 1)        # tau-odd only: q(q-1)/2 * d(d-1)/2
        self.assertEqual(dims[("lin2", "known", 2)], 3)
        self.assertEqual(dims[("lin1", "known", 3)], 3)
        self.assertEqual(dims[("lin1", "unknown", 2)], 4)      # plus the d(d+1)/2 unknown-noise directions
        self.assertGreater(dims[("poly2", "known", 2)], 3)     # A1 fails: tau-even directions too

    def test_exact_moments_agree_with_genkd(self):
        worst = dict(lo=0.0, hi=0.0, cert=0.0, mm_val=0.0, mm_L=0.0, mm_cert=0.0, dual_res=0.0)
        npairs = {2: 30, 3: 10}
        for kind, noise, seed, d in self.CASES:
            m, f, sup, rng = build(kind, noise, seed, d=d)
            for _ in range(npairs[d]):
                u, v = pair(sup, rng)
                L = rng.standard_normal((d, d))
                glo, ghi, _, _ = m.interval(L, u, v)
                flo, fhi, cv, lam, info = f.interval_cert(L, u, v)
                worst["lo"] = max(worst["lo"], rel(flo, glo))
                worst["hi"] = max(worst["hi"], rel(fhi, ghi))
                check_feasible(self, m, f, lam, L, u, v)
                self.assertGreaterEqual(cv, ghi - 1e-7 * (1 + abs(ghi)))          # valid upper bound
                worst["cert"] = max(worst["cert"], rel(cv, ghi))                  # and tight at exact moments
                worst["dual_res"] = max(worst["dual_res"], info["dual_res"])
                self.assertFalse(info["degenerate"])
                Lg, vg = m.minimax(u, v)
                Lf, vf, mi = f.minimax(u, v)
                worst["mm_val"] = max(worst["mm_val"], rel(vf, vg))
                worst["mm_L"] = max(worst["mm_L"], np.abs(Lf - Lg).max() / (1 + np.abs(Lg).max()))
                worst["mm_cert"] = max(worst["mm_cert"], rel(mi["cert"], vg))
                self.assertGreaterEqual(mi["cert"], vg - 1e-7 * (1 + abs(vg)))
        print(f"\n  exact-moment worst relative differences: { {k: f'{v:.1e}' for k, v in worst.items()} }", file=sys.stderr)
        for k, v in worst.items():
            self.assertLess(v, TOL_RULE if k == "mm_L" else (1e-6 if k == "dual_res" else TOL), k)

    def test_nbar16(self):
        """One larger instance: q = 4, d = 4 (nbar = 16, p0 = 36), conditioning of the Gram solve and the conic path."""
        m, f, sup, rng = build("lin3", "known", 11, d=4)
        self.assertEqual(f.p0, 36)
        for _ in range(2):
            u, v = pair(sup, rng)
            L = rng.standard_normal((4, 4))
            glo, ghi, _, _ = m.interval(L, u, v)
            flo, fhi, cv, lam, info = f.interval_cert(L, u, v)
            self.assertLess(rel(flo, glo), TOL)
            self.assertLess(rel(fhi, ghi), TOL)
            self.assertLess(rel(cv, ghi), TOL)
            self.assertGreaterEqual(cv, ghi - 1e-7 * (1 + abs(ghi)))
            check_feasible(self, m, f, lam, L, u, v)
            Lg, vg = m.minimax(u, v)
            Lf, vf, mi = f.minimax(u, v)
            self.assertLess(rel(vf, vg), TOL)
            self.assertLess(rel(mi["cert"], vg), TOL)

    def test_example1_closed_form(self):
        """Example 1: d = 2, phi = (1, a), N = 0, World A. F has length 4 in unit-norm coordinates, the endpoints have a
        two-dimensional null space, and the risks of L_sym + l J are 1.6 + 2.5 l^2 -+ 4|l| at a = -0.5, a' = 0.5."""
        rng = np.random.default_rng(0)
        sup = np.c_[np.ones(400), rng.uniform(-1, 1, 400)]
        m = GK.GenKD(sup, 2, "known", N0=np.zeros((2, 2)))
        GA = np.block([[np.eye(2), -J0], [J0, np.eye(2)]])           # b = (xi; J xi): Gamma_01 = J^T
        self.assertGreaterEqual(np.linalg.eigvalsh(GA).min(), -1e-12)
        m.set(m.D(GA, np.zeros((2, 2))), 0.0)
        f = FS.FibreSDP(m, sup, centre=(np.eye(4), np.zeros((2, 2))))
        self.assertEqual(f.p0, 1)
        self.assertTrue(f.inner_valid and f.slater)
        self.assertAlmostEqual(f.x_hi - f.x_lo, 4.0, places=10)
        self.assertAlmostEqual(f.x_hi + f.x_lo, 0.0, places=10)
        lam_end = np.linalg.eigvalsh(np.eye(4) + f.x_hi * f.B[0])
        self.assertLess(abs(lam_end[1]), 1e-12)                       # double null space at the endpoint
        u, v = np.array([1.0, -0.5]), np.array([1.0, 0.5])
        self.assertAlmostEqual(f.risk_c(np.eye(2), u, v), 2.0, places=12)          # reuse
        for ell in (0.0, 0.3, -0.5, 0.8, -0.8, 1.7):
            L = 0.6 * np.eye(2) + ell * J0
            lo, hi, cv, lam, info = f.interval_cert(L, u, v)
            self.assertAlmostEqual(lo, 1.6 + 2.5 * ell ** 2 - 4 * abs(ell), places=10)
            self.assertAlmostEqual(hi, 1.6 + 2.5 * ell ** 2 + 4 * abs(ell), places=10)
            self.assertAlmostEqual(cv, hi, places=6)                   # eta = 1e-8 (floor) enters the certificate
            check_feasible(self, m, f, lam, L, u, v)
        lo, hi = f.interval(np.eye(2), u, v)
        self.assertAlmostEqual(lo, 2.0, places=10); self.assertAlmostEqual(hi, 2.0, places=10)
        Lo, val, mi = f.minimax(u, v)
        self.assertLess(np.abs(Lo - 0.6 * np.eye(2)).max(), 1e-10)
        self.assertAlmostEqual(val, 1.6, places=10)
        self.assertAlmostEqual(mi["cert"], 1.6, places=6)

    def test_clip_formula_d2_q2(self):
        """Random d = 2, q = 2 instances against the closed form of Theorem (structure)(5)/Lemma (robust prediction)(3):
        the skew coordinate alpha ranges over an interval found by bisection on lambda_min (no solver), and the minimax
        value is the max over that interval of the concave scalar tr C - ||K_alpha||_M^2, attained by clipping."""
        XJ = np.zeros((4, 4)); XJ[:2, 2:] = J0; XJ[2:, :2] = J0.T
        for seed in range(10):
            G0 = rand_gamma(np.random.default_rng(100 + seed), 4)
            m, f, sup, rng = build("lin1", "known", 100 + seed, G=G0)
            Gt = G0.copy(); Gt[:2, 2:], Gt[2:, :2] = G0[:2, 2:].T, G0[2:, :2].T       # partial transpose
            Gs = (G0 + Gt) / 2
            a0 = np.sum(G0 * XJ) / np.sum(XJ * XJ)

            def edge(sgn):
                lo_, hi_ = 0.0, 1.0
                while np.linalg.eigvalsh(Gs + (a0 + sgn * hi_) * XJ).min() >= 0:
                    hi_ *= 2
                for _ in range(200):
                    mid = (lo_ + hi_) / 2
                    if np.linalg.eigvalsh(Gs + (a0 + sgn * mid) * XJ).min() >= 0:
                        lo_ = mid
                    else:
                        hi_ = mid
                return a0 + sgn * lo_
            am, ap = edge(-1), edge(1)
            N0 = m.Nfix
            for _ in range(3):
                u, v = pair(sup, rng)
                U, V = GK.UV(u, 2), GK.UV(v, 2)
                M = U @ Gs @ U.T + N0
                Mi = np.linalg.inv(M)
                Ks, S = V @ Gs @ U.T, V @ XJ @ U.T
                aa, bb = np.trace(S @ Mi @ S.T), np.trace(Ks @ Mi @ S.T)
                al = np.clip(-bb / aa, am, ap) if aa > 1e-14 else am
                K = Ks + al * S
                val = np.trace(V @ Gs @ V.T) - np.trace(K @ Mi @ K.T)
                Lo_ref = K @ Mi
                Lo, vf, mi = f.minimax(u, v)
                self.assertLess(rel(vf, val), 1e-6)
                self.assertLess(np.abs(Lo - Lo_ref).max() / (1 + np.abs(Lo_ref).max()), 1e-5)
                # identified-risk rule: L_sym solves L M + M L = 2 Ks, interval is a point
                Lsym = solve_sylvester(M, M, 2 * Ks)
                lo, hi = f.interval(Lsym, u, v)
                self.assertLess(hi - lo, 1e-8 * (1 + abs(hi)))
                self.assertLess(rel(hi, np.trace(V @ Gs @ V.T) - np.sum(Lsym * Ks)), 1e-6)

    def test_relaxed_sandwich(self):
        for kind, noise, seed in [("lin1", "known", 5), ("lin2", "known", 6), ("poly2", "known", 12), ("lin1", "unknown", 13)]:
            m, f, sup, rng = build(kind, noise, seed, relax=0.01)
            self.assertTrue(f.inner_valid)
            for _ in range(4):
                u, v = pair(sup, rng)
                L = rng.standard_normal((2, 2))
                glo, ghi, _, _ = m.interval(L, u, v)
                flo, fhi, cv, lam, info = f.interval_cert(L, u, v)
                self.assertLessEqual(fhi, ghi + 1e-7 * (1 + abs(ghi)))
                self.assertGreaterEqual(flo, glo - 1e-7 * (1 + abs(glo)))
                self.assertGreaterEqual(cv, ghi - 1e-7 * (1 + abs(ghi)))
                self.assertLessEqual(info["gap"], (f.r_c + f.eta) * np.sqrt(sum(np.sum(x ** 2) / w for x, w in zip(lam, m.w)))
                                     + 1e-6 + info["repair"] * 1e3)
                Lg, vg = m.minimax(u, v)
                Lf, vf, mi = f.minimax(u, v)
                self.assertLessEqual(vf, vg + 1e-7 * (1 + abs(vg)))
                self.assertGreaterEqual(mi["cert"], vg - 1e-7 * (1 + abs(vg)))

    def test_primal_sampling(self):
        """Feasible fibre points (no solver): risk affine in x and equal to genkd's risk at (Gamma(x), N(x)), inside the
        interval, below the certificate; min_L R at x below the minimax value."""
        for kind, noise, seed in [("lin2", "known", 21), ("poly2", "known", 22), ("lin1", "unknown", 23), ("lin1", "known", 24)]:
            m, f, sup, rng = build(kind, noise, seed, relax=0.01)
            xs = sample_fibre(f, rng, 25)
            self.assertGreater(len(xs), 15)
            for _ in range(3):
                u, v = pair(sup, rng)
                L = rng.standard_normal((2, 2))
                g, _, _ = f.g_of(L, u, v)
                lo, hi, cv, _, _ = f.interval_cert(L, u, v)
                _, vmm, _ = f.minimax(u, v)
                for x in xs:
                    Gx = f.Gc + sum(c * X for c, (X, _) in zip(x, f.ker))
                    Nx = f.Nc + (sum(c * Z for c, (_, Z) in zip(x, f.ker)) if f.unknown else 0)
                    R = m.risk(L, Gx, Nx, u, v)
                    self.assertLess(abs(R - f.risk_c(L, u, v) - g @ x), 1e-9 * (1 + abs(R)))
                    self.assertLessEqual(R, hi + 1e-7 * (1 + abs(hi)))
                    self.assertGreaterEqual(R, lo - 1e-7 * (1 + abs(lo)))
                    self.assertLessEqual(R, cv + 1e-9 * (1 + abs(cv)))
                    self.assertLessEqual(blp_value(m, Gx, Nx, u, v), vmm + 1e-7 * (1 + abs(vmm)))

    def test_singular_point_identified(self):
        """REVIEW_r2 counterexample: Gamma_0 = diag(I_2, 0), phi = (1, a), N_0 > 0 known. The identified set is the point
        Gamma_0 and no dual matrix exists (Slater fails). The solver must flag it and still return VALID certificates."""
        rng = np.random.default_rng(31)
        sup = np.c_[np.ones(400), rng.uniform(-1, 1, 400)]
        N0 = 0.1 * np.eye(2) + 0.02 * np.ones((2, 2))
        m = GK.GenKD(sup, 2, "known", N0=N0)
        G0 = np.zeros((4, 4)); G0[:2, :2] = np.eye(2)
        m.set(m.D(G0, N0), 0.0)
        for centre in [(G0, N0), None]:                              # exact centre, and genkd's solver centre
            f = FS.FibreSDP(m, sup, centre=centre)
            if centre is not None:
                self.assertFalse(f.slater)
            for _ in range(10):
                u, v = pair(sup, rng)
                L = rng.standard_normal((2, 2))
                R0 = m.risk(L, G0, N0, u, v)
                lo, hi, cv, lam, info = f.interval_cert(L, u, v)
                self.assertTrue(np.isfinite(cv))
                # exact centre: the fibre is the point Gamma_0. Solver centre (in a ball of radius ~1e-7): the fibre is
                # fattened at rate r_c^{1/2} (Prop. stable (c)), so the interval has width of order 1e-4.
                wtol = 1e-5 if centre is not None else 1e-2       # exact centre: fattened by sqrt(shift) ~ 1e-7
                self.assertLess(hi - lo, wtol * (1 + abs(R0)))
                self.assertLessEqual(lo, R0 + wtol); self.assertGreaterEqual(hi, R0 - wtol)
                check_feasible(self, m, f, lam, L, u, v)
                self.assertGreaterEqual(cv, R0 - 1e-9 * (1 + abs(R0)))   # valid
                if centre is not None:
                    self.assertTrue(info["degenerate"])
                    nv, _ = f.naive_certificate(L, u, v)
                    self.assertLessEqual(cv, nv + 1e-12)
                Lo, vf, mi = f.minimax(u, v)
                self.assertGreaterEqual(mi["cert"], blp_value(m, G0, N0, u, v) - 1e-9)

    def test_lid_rule_has_point_interval(self):
        m, f, sup, rng = build("lin2", "known", 7)
        u, v = pair(sup, rng)
        L, ok = m.L_id(u, v)
        self.assertTrue(ok)
        g, _, _ = f.g_of(L, u, v)
        self.assertLess(np.abs(g).max(), 1e-8)
        lo, hi = f.interval(L, u, v)
        self.assertLess(hi - lo, 1e-8)

    def test_naive_certificate_is_valid_and_looser(self):
        m, f, sup, rng = build("lin2", "known", 8)
        for _ in range(5):
            u, v = pair(sup, rng)
            L = rng.standard_normal((2, 2))
            cv, _, _ = f.certificate(L, u, v)
            nv, lam = f.naive_certificate(L, u, v)
            self.assertGreaterEqual(np.linalg.eigvalsh(m.Dstar_np(lam) - m.Q_of(L, u, v, 2)).min(), -1e-10)
            self.assertGreaterEqual(nv, cv - 1e-8)

    def test_solve_pairs(self):
        """Batch = individual calls; three conic solves per pair for p0 > 1."""
        m, f, sup, rng = build("lin2", "known", 41)
        pairs = [pair(sup, rng) for _ in range(4)]
        Ls = {i: rng.standard_normal((2, 2)) for i in range(4)}
        idx = {id(p[0]): i for i, p in enumerate(pairs)}
        rule = lambda u, v: Ls[idx[id(u)]]                     # noqa: E731
        s0 = GK.STATS["solves"]
        out = f.solve_pairs(pairs, rule)
        self.assertEqual(GK.STATS["solves"] - s0, 3 * len(pairs))
        for (u, v), rec in zip(pairs, out):
            L = rule(u, v)
            lo, hi = f.interval(L, u, v)
            cv, _, _ = f.certificate(L, u, v)
            Lo, val, mi = f.minimax(u, v)
            self.assertLess(rel(rec["lo"], lo), 1e-9); self.assertLess(rel(rec["hi"], hi), 1e-9)
            self.assertLess(rel(rec["cert"], cv), 1e-9)
            self.assertLess(rel(rec["v_fibre"], val), 1e-9); self.assertLess(rel(rec["cert_minimax"], mi["cert"]), 1e-9)
        m1, f1, sup1, rng1 = build("lin1", "known", 42)                # p0 = 1: no conic solve at all
        s0 = GK.STATS["solves"]
        f1.solve_pairs([pair(sup1, rng1) for _ in range(5)], lambda u, v: np.eye(2))
        self.assertEqual(GK.STATS["solves"], s0)

    def test_drift_raises_off_support(self):
        m, f, sup, rng = build("binary", "known", 51)
        with self.assertRaises(ValueError):
            f.minimax(np.array([1.0, 0.5]), np.array([1.0, 1.0]))      # executed action z = 0.5 is not in {-1, 1}
        f.minimax(np.array([1.0, -1.0]), np.array([1.0, 1.0]))         # in the support: fine

    def test_inner_valid_false(self):
        """Centre farther from t_hat than eta: inner_valid is False and the outer certificate is still valid."""
        m, f0, sup, rng = build("lin2", "known", 61, relax=0.01)
        Gc, Nc = m.centre()
        f = FS.FibreSDP(m, sup, centre=(1.5 * Gc, Nc))
        self.assertFalse(f.inner_valid)
        self.assertGreater(f.r_c, f.eta)
        for _ in range(4):
            u, v = pair(sup, rng)
            L = rng.standard_normal((2, 2))
            glo, ghi, _, _ = m.interval(L, u, v)
            _, _, cv, lam, info = f.interval_cert(L, u, v)
            self.assertFalse(info["inner_valid"])
            check_feasible(self, m, f, lam, L, u, v)
            self.assertGreaterEqual(cv, ghi - 1e-7 * (1 + abs(ghi)))
            Lg, vg = m.minimax(u, v)
            _, _, mi = f.minimax(u, v)
            self.assertGreaterEqual(mi["cert"], vg - 1e-7 * (1 + abs(vg)))

    def test_p0_zero(self):
        m, f, sup, rng = build("const", "known", 71)
        self.assertEqual(f.p0, 0)
        u = v = np.array([1.0])
        L = rng.standard_normal((2, 2))
        glo, ghi, _, _ = m.interval(L, u, v)
        lo, hi, cv, lam, _ = f.interval_cert(L, u, v)
        self.assertLess(rel(lo, glo), TOL); self.assertLess(rel(hi, ghi), TOL); self.assertLess(rel(cv, ghi), TOL)
        Lg, vg = m.minimax(u, v)
        Lf, vf, mi = f.minimax(u, v)
        self.assertLess(rel(vf, vg), TOL)

    def test_matrix_free_against_conic(self):
        """ADMM path: certified brackets (feasible point below, repaired certificate above) that contain the conic values
        and close to 1e-5 relative. The shift of S_0 is about 1e-14 relative here, so the 1e-7 tolerances of this test
        would NOT detect an error caused by the shift; test_mf_lower_end_unshifted does (shift 1e-3)."""
        worst = dict(hi=0.0, lo=0.0, mm=0.0)
        iters = []
        for kind, noise, seed, d, relax in [("lin2", "known", 81, 2, 0.0), ("poly2", "known", 82, 2, 0.0),
                                            ("lin1", "unknown", 83, 2, 0.0), ("lin1", "known", 84, 3, 0.0),
                                            ("lin2", "known", 85, 2, 0.01), ("lin1", "unknown", 86, 2, 0.01),
                                            ("lin3", "known", 87, 4, 0.0)]:
            m, f, sup, rng = build(kind, noise, seed, relax=relax, d=d)
            self.assertTrue(f.slater)
            for _ in range(2):
                u, v = pair(sup, rng)
                L = rng.standard_normal((d, d))
                flo, fhi, cv, _, _ = f.interval_cert(L, u, v)
                r = f.interval_mf(L, u, v, tol=1e-6)
                iters.append(r["iters"])
                sc = 1e-7 * (1 + abs(fhi))
                self.assertLessEqual(r["hi"][0], fhi + sc)              # feasible point: below the fibre maximum
                self.assertGreaterEqual(r["lo"][0], flo - sc)           # feasible point: above the fibre minimum
                if f.inner_valid:
                    glo, ghi, _, _ = m.interval(L, u, v)
                    self.assertGreaterEqual(r["hi"][1], ghi - sc)       # valid outer bounds for S_eta
                    self.assertLessEqual(r["lo"][1], glo + sc)
                else:
                    self.assertGreaterEqual(r["hi"][1], fhi - 1e-5 * (1 + abs(fhi)))
                worst["hi"] = max(worst["hi"], rel(r["hi"][0], fhi), rel(r["hi"][1], cv) if relax == 0 else 0.0)
                worst["lo"] = max(worst["lo"], rel(r["lo"][0], flo))
                _, vf, mi = f.minimax(u, v)
                Lm, lo_mm, mm = f.minimax_mf(u, v, tol=1e-6)
                self.assertLessEqual(lo_mm, vf + sc)
                self.assertGreaterEqual(mm["cert"], vf - (sc if f.inner_valid else 1e-5 * (1 + abs(vf))))
                worst["mm"] = max(worst["mm"], rel(lo_mm, vf), rel(mm["cert"], mi["cert"]) if relax == 0 else 0.0)
        print(f"\n  matrix-free worst relative differences to the conic path: { {k: f'{v:.1e}' for k, v in worst.items()} }; "
              f"ADMM iterations (lo + hi) median {int(np.median(iters))}, max {max(iters)}", file=sys.stderr)
        for k, v in worst.items():
            self.assertLess(v, 2e-5, k)


class TestMatrixFreeEdges(unittest.TestCase):
    """REVIEW_r3 R3-2 and R3-5: unshifted feasibility of the lower ends, no Slater point, p0 = 1, set-up memory."""

    @staticmethod
    def _lmin_blocks(f, X):
        return min(float(np.linalg.eigvalsh((b + b.T) / 2)[0]) for b in f._blocks(f.S0 + X))

    def test_mf_lower_end_unshifted(self):
        """Centre moved along ker D until lambda_min(Gamma_c) = -1e-3: same fibre, shift about 1e-3. The certified Slater
        margin exceeds the shift, so lower_exact holds and every returned lower-end point must satisfy
        lambda_min(S_0 + X) >= 0 for the UNSHIFTED S_0 (to rounding), and stay inside the generic interval."""
        m, f0, sup, rng = build("lin2", "known", 91, relax=0.01)
        Gc, Nc = m.centre()
        X1 = f0.ker[0][0]
        target = -1e-3
        lo_s, hi_s = 0.0, 1.0
        while np.linalg.eigvalsh(Gc + hi_s * X1).min() > target:
            hi_s *= 2
        for _ in range(100):
            mid = (lo_s + hi_s) / 2
            if np.linalg.eigvalsh(Gc + mid * X1).min() > target:
                lo_s = mid
            else:
                hi_s = mid
        f = FS.FibreSDP(m, sup, centre=(Gc + hi_s * X1, Nc))
        self.assertGreater(f.shift, 5e-4)
        self.assertTrue(f.slater and f.lower_exact and f.inner_valid)
        sc0 = 1e-10 * (1 + np.abs(f.S0).max())
        for _ in range(3):
            u, v = pair(sup, rng)
            L = rng.standard_normal((2, 2))
            r = f.interval_mf(L, u, v, tol=1e-6)
            self.assertTrue(r["lower_exact"])
            for X in (r["X_lo"], r["X_hi"]):
                self.assertGreaterEqual(self._lmin_blocks(f, X), -sc0)
            glo, ghi, _, _ = m.interval(L, u, v)
            sc = 1e-7 * (1 + abs(ghi))
            self.assertLessEqual(r["hi"][0], ghi + sc); self.assertGreaterEqual(r["lo"][0], glo - sc)
            self.assertGreaterEqual(r["hi"][1], ghi - sc); self.assertLessEqual(r["lo"][1], glo + sc)
            _, vg = m.minimax(u, v)
            _, lo_mm, mm = f.minimax_mf(u, v, tol=1e-6)
            self.assertGreaterEqual(self._lmin_blocks(f, mm["X"]), -sc0)
            self.assertLessEqual(lo_mm, vg + 1e-7 * (1 + abs(vg)))
            self.assertGreaterEqual(mm["cert"], vg - 1e-7 * (1 + abs(vg)))

    def test_mf_no_slater(self):
        """Singular Gamma_0 = diag(I_2, 0), exact centre: no Slater point, lower_exact False (the lower ends are for
        S_0 + shift I, shift ~ 1e-14, so within shift^(1/2) of the point value). Upper ends must stay valid.
        REVIEW_r4 N6: the lower ends (risk and minimax value) must lie within C_LOW_SIGMA * shift^(1/2) * (1 + max|S_0|) of the
        point value, with C_LOW_SIGMA = 2 (the sigma^(1/2) law stated in Sect. 4.5). Observed worst ratio over the three pairs:
        about 0.46 for the risk, about 1e-15 for the minimax value."""
        C_LOW_SIGMA = 2.0
        rng = np.random.default_rng(31)
        sup = np.c_[np.ones(400), rng.uniform(-1, 1, 400)]
        N0 = 0.1 * np.eye(2) + 0.02 * np.ones((2, 2))
        m = GK.GenKD(sup, 2, "known", N0=N0)
        G0 = np.zeros((4, 4)); G0[:2, :2] = np.eye(2)
        m.set(m.D(G0, N0), 0.0)
        f = FS.FibreSDP(m, sup, centre=(G0, N0))
        self.assertFalse(f.slater)
        self.assertFalse(f.lower_exact)
        sig_bound = C_LOW_SIGMA * np.sqrt(f.shift) * (1 + np.abs(f.S0).max())
        self.assertGreater(f.shift, 0.0)
        for _ in range(3):
            u, v = pair(sup, rng)
            L = rng.standard_normal((2, 2))
            R0 = m.risk(L, G0, N0, u, v)
            r = f.interval_mf(L, u, v, tol=1e-6, max_iter=3000)
            self.assertFalse(r["lower_exact"])
            self.assertGreaterEqual(r["hi"][1], R0 - 1e-9 * (1 + abs(R0)))
            self.assertLessEqual(r["lo"][1], R0 + 1e-9 * (1 + abs(R0)))
            self.assertLess(abs(r["hi"][0] - R0), 1e-5 * (1 + abs(R0)))
            self.assertLess(abs(r["lo"][0] - R0), 1e-5 * (1 + abs(R0)))
            self.assertLessEqual(abs(r["lo"][0] - R0), sig_bound)          # N6: sigma^(1/2) law, lower end
            vb = blp_value(m, G0, N0, u, v)
            _, lo_mm, mm = f.minimax_mf(u, v, tol=1e-6, max_iter=3000)
            self.assertGreaterEqual(mm["cert"], vb - 1e-9 * (1 + abs(vb)))
            self.assertLess(abs(lo_mm - vb), 1e-5 * (1 + abs(vb)))
            self.assertLessEqual(abs(lo_mm - vb), sig_bound)               # N6: minimax lower value

    def test_mf_p0_one(self):
        """p0 = 1: Example 1 closed forms (interval 1.6 + 2.5 l^2 -+ 4|l|, minimax value 1.6) and a random lin1 instance
        against the closed-form (pencil) path."""
        rng = np.random.default_rng(0)
        sup = np.c_[np.ones(400), rng.uniform(-1, 1, 400)]
        m = GK.GenKD(sup, 2, "known", N0=np.zeros((2, 2)))
        GA = np.block([[np.eye(2), -J0], [J0, np.eye(2)]])
        m.set(m.D(GA, np.zeros((2, 2))), 0.0)
        f = FS.FibreSDP(m, sup, centre=(np.eye(4), np.zeros((2, 2))))
        self.assertEqual(f.p0, 1)
        self.assertTrue(f.lower_exact)
        u, v = np.array([1.0, -0.5]), np.array([1.0, 0.5])
        for ell in (0.3, -0.8):
            L = 0.6 * np.eye(2) + ell * J0
            r = f.interval_mf(L, u, v, tol=1e-7)
            lo_x, hi_x = 1.6 + 2.5 * ell ** 2 - 4 * abs(ell), 1.6 + 2.5 * ell ** 2 + 4 * abs(ell)
            self.assertLessEqual(r["hi"][0], hi_x + 1e-9); self.assertGreaterEqual(r["hi"][1], hi_x - 1e-9)
            self.assertGreaterEqual(r["lo"][0], lo_x - 1e-9); self.assertLessEqual(r["lo"][1], lo_x + 1e-9)
            self.assertLess(r["hi"][1] - r["hi"][0], 1e-5); self.assertLess(r["lo"][0] - r["lo"][1], 1e-5)
        _, lo_mm, mm = f.minimax_mf(u, v, tol=1e-7)
        self.assertLessEqual(lo_mm, 1.6 + 1e-9); self.assertGreaterEqual(mm["cert"], 1.6 - 1e-9)
        self.assertLess(mm["cert"] - lo_mm, 1e-5)
        m1, f1, sup1, rng1 = build("lin1", "known", 88)
        self.assertEqual(f1.p0, 1)
        for _ in range(2):
            u, v = pair(sup1, rng1)
            L = rng1.standard_normal((2, 2))
            flo, fhi = f1.interval(L, u, v)
            r = f1.interval_mf(L, u, v, tol=1e-6)
            sc = 1e-7 * (1 + abs(fhi))
            self.assertLessEqual(r["hi"][0], fhi + sc); self.assertGreaterEqual(r["lo"][0], flo - sc)
            self.assertLess(rel(r["hi"][0], fhi), 2e-5); self.assertLess(rel(r["lo"][0], flo), 2e-5)
            _, vf, _ = f1.minimax(u, v)
            _, lo_mm, mm = f1.minimax_mf(u, v, tol=1e-6)
            self.assertLessEqual(lo_mm, vf + sc)
            self.assertLess(rel(lo_mm, vf), 2e-5)

    def test_mf_drift_raises_off_support(self):
        m, f, sup, rng = build("binary", "known", 51)
        with self.assertRaises(ValueError):
            f.minimax_mf(np.array([1.0, 0.5]), np.array([1.0, 1.0]))
        f.minimax_mf(np.array([1.0, -1.0]), np.array([1.0, 1.0]), max_iter=500)

    def test_setup_memory_estimate(self):
        """The estimate grows like nbar^4, the benchmark grid stops at the largest size below the budget, and the p0 it
        assumes matches the solver on small instances."""
        import bench_fastsdp as BF
        self.assertEqual(max(q * d for d in BF.DS for q in BF.QS if q * d <= BF.MAX_N), 96)
        for d in BF.DS:
            for q in BF.QS:
                for p in (q * (q + 1) // 2, 2 * q - 1):
                    for unk in (False, True):
                        est = FS.setup_memory_bytes(q * d, d, p, unk)
                        if q * d <= BF.MAX_N:
                            self.assertLess(est, FS.SETUP_MEM_BUDGET)
                        else:
                            self.assertGreater(est, FS.SETUP_MEM_BUDGET)
        self.assertGreater(FS.setup_memory_bytes(256, 64, 10) / FS.setup_memory_bytes(128, 32, 10), 10)
        # REVIEW_r4 N5: the SVD terms are counted (copy of A, U, Vt, LAPACK workspace); the worst benchmark cell (nbar = 96,
        # d = 32, q = 3, lin, unknown noise, about 2.75 GiB) lies inside the budget, and the d = 32, q = 4 cell (nbar = 128)
        # lies outside it, so the cap of the benchmark is the largest grid size below the budget.
        R, C = 6144, 4656
        self.assertGreaterEqual(FS._svd_bytes(R, C), 8 * (R * C + 2 * (R * R + C * C)))
        worst = max(FS.setup_memory_bytes(q * d, d, p, unk) for d in BF.DS for q in BF.QS if q * d <= BF.MAX_N
                    for p in (q * (q + 1) // 2, 2 * q - 1) for unk in (False, True))
        self.assertGreater(worst, 2.5 * 2 ** 30)
        self.assertLess(worst, FS.SETUP_MEM_BUDGET)
        self.assertGreater(FS.setup_memory_bytes(128, 32, 10, True), FS.SETUP_MEM_BUDGET)
        for kind, noise, d in [("lin2", "known", 2), ("lin1", "unknown", 2), ("lin1", "known", 3)]:
            m, f, _, _ = build(kind, noise, 5, d=d)
            Nd = d * (d + 1) // 2
            self.assertEqual(f.p0, m.n * (m.n + 1) // 2 + (Nd if f.unknown else 0) - m.r * Nd)


if __name__ == "__main__":
    t0 = time.time()
    unittest.main(verbosity=2, exit=False)
    print(f"total {time.time() - t0:.1f} s", file=sys.stderr)
