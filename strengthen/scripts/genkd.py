"""General kernel-of-D machinery for linear counterfactual transport (PREREG_v4_1.md, section 2.1).

v4.4 (PROOF_REVIEW.md section 3.10): lid_constraints uses the general right-hand side tr(V X V^T) (was -tr Z, correct only
when a' is in the factual support; identical for every confirmatory design, tested by T0(m)).

Model. Features phi(a) in R^q (phi_0 = 1), outcome dimension d, n = q d, U(a) = phi(a)^T kron I_d.
Factual map D(Gamma, N)(a) = U(a) Gamma U(a)^T + N. With a basis h_1..h_r (h_1 = 1) of span{phi_j phi_k} on the action support and
phi_j phi_k = sum_l C[l, (j,k)] h_l, the map in coefficient space is
    D(Gamma, N)_l = sum_{ordered (j,k)} C[l, (j,k)] Gamma_jk + [l = 0] N            (r symmetric d x d matrices).
Noise model: 'known' (N = N0) or 'unknown' (N = N_lb + N', N' >= 0).
Relaxed set S_eta = {Gamma >= 0, N in model : ||D(Gamma, N) - t_hat||_W <= eta}, with ||X||_W^2 = sum_l w_l ||X_l||_F^2,
w_l = 1 if the selected product h_l is a square phi_j^2 and 1/2 otherwise. Under A1 this is exactly the Frobenius geometry of the
matrix T of cwk.pid (off-diagonal blocks S_jk / 2), so the two codes agree (software test T0(a)).

Risk of the rule T_L = mu(a') + L rho:  R(L; Gamma, N) = <Q_L, Gamma> + tr(L N L^T),  Q_L = (V - L U)^T (V - L U).
All SDPs are DPP-parameterised (compiled once per model, re-solved per pair). Solver CLARABEL, fallback SCS.

v4.2 changes (PREREG_v4_2.md, section 2.1):
- N-3: the point estimate ("centre") used by L_id, zc and the identified risk is the minimum-norm point of the small ball
  S_{eta_c}, eta_c = max(1.05 tau, ETA_FLOOR) around t_hat (the "tau-centre"), not the max-min-eigenvalue point of the
  statistical set S_eta. (The max-min-eigenvalue point is not unique and is unstable when D is ill-conditioned, e.g. poly4
  and rff6 in W1; the minimum-norm point is unique.) eta = max(1.05 tau, eta_n) is kept for the minimax rule, the intervals
  and the certificates. centre("eta") is the v4.1 point and is kept only for reporting.
- N-8: CLARABEL "optimal_inaccurate" (AlmostSolved: relative duality gap <= 5e-5, feasibility <= 1e-4) is counted and accepted
  only if no constraint is violated by more than VIOL_TOL (1 + |value|); SCS "optimal_inaccurate" is never accepted; SCS runs
  at eps 1e-8 with at most SCS_MAX_ITERS iterations. Failures are counted. Callers give a failed pair the blind rule and
  count it (section 2.1 item 6).
- N-13: the weights w_l (1 for a selected square product, 1/2 otherwise) depend on the greedy selection order when A1 fails
  (e.g. poly2 selects a^2 as the product (0, 2)); they only rescale the eta-ball geometry, in which eta_n is computed too.
  They are not canonical.
"""
import warnings

import numpy as np
import cvxpy as cp

warnings.filterwarnings("ignore", category=UserWarning, module="cvxpy")
ETA_FLOOR = 1e-8
VIOL_TOL = 1e-5
SCS_MAX_ITERS = 20000     # v4.1: 200 000 (11 s per failing W1 rff6 pair); the cross-check needs agreement, not more iterations
STATS = {"scs": 0, "fail": 0, "solves": 0, "inaccurate": 0, "inaccurate_ok": 0, "inaccurate_fail": 0}


def UV(u, d):
    return np.kron(np.asarray(u, float)[None, :], np.eye(d))


def _max_violation(prob):
    v = 0.0
    for c in prob.constraints:
        try:
            v = max(v, float(np.max(np.atleast_1d(c.violation()))))
        except Exception:                      # noqa: a constraint without a value cannot be checked
            return np.inf
    return v


def _solve(prob):
    """CLARABEL, then SCS. 'optimal' is accepted. 'optimal_inaccurate' (CLARABEL's AlmostSolved: its reduced tolerances,
    relative duality gap <= 5e-5 and feasibility <= 1e-4, are met) is counted and accepted only if the returned point violates
    no constraint by more than VIOL_TOL (1 + |value|); otherwise the next solver is tried. SCS 'optimal_inaccurate' is never
    accepted. A solve with no accepted status fails (RuntimeError, counted)."""
    last = None
    for s in ("CLARABEL", "SCS"):
        try:
            STATS["solves"] += 1
            if s == "SCS":
                STATS["scs"] += 1
                prob.solve(solver=cp.SCS, eps=1e-8, max_iters=SCS_MAX_ITERS)
            else:
                prob.solve(solver=cp.CLARABEL)
        except BaseException as e:   # noqa: Clarabel may raise a pyo3 PanicException (a BaseException)
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            last = e
            continue
        ok = prob.value is not None and np.isfinite(prob.value)
        if ok and prob.status == "optimal":
            return float(prob.value)
        if ok and prob.status == "optimal_inaccurate":
            STATS["inaccurate"] += 1
            viol = _max_violation(prob)
            if s == "CLARABEL" and viol <= VIOL_TOL * (1 + abs(prob.value)):
                STATS["inaccurate_ok"] += 1
                return float(prob.value)
            STATS["inaccurate_fail"] += 1
            last = RuntimeError(f"{s} optimal_inaccurate rejected (violation {viol:.2e})")
    STATS["fail"] += 1
    raise RuntimeError(f"SDP failed: status {getattr(prob, 'status', None)} {last}")


def sym_basis(k):
    """Orthonormal basis (Frobenius) of k x k symmetric matrices."""
    out = []
    for i in range(k):
        for j in range(i, k):
            E = np.zeros((k, k))
            if i == j:
                E[i, i] = 1.0
            else:
                E[i, j] = E[j, i] = 1 / np.sqrt(2)
            out.append(E)
    return out


# ------------------------------------------------------------------------------------------------------------ product reduction
def reduce_products(phi_support, tol=1e-8):
    """phi_support: (S, q) feature values on a sample of the action support, column 0 constant.
    Returns (pairs, sel, C, weights): pairs = list of (j, k) j <= k; sel = indices into pairs of the selected independent products
    (the constant first); C (r x len(pairs)) with phi_j phi_k = sum_l C[l, (jk)] h_l exactly on the sample; weights w_l."""
    P = np.asarray(phi_support, float)
    q = P.shape[1]
    if not np.allclose(P[:, 0], 1.0):
        raise ValueError("phi_0 must be the constant 1")
    pairs = [(j, k) for j in range(q) for k in range(j, q)]
    M = np.stack([P[:, j] * P[:, k] for j, k in pairs], 1)
    scale = np.linalg.norm(M, axis=0) + 1e-300
    sel, Qb = [], np.zeros((len(M), 0))
    for c in range(len(pairs)):
        x = M[:, c] / scale[c]
        r = x - Qb @ (Qb.T @ x)
        if np.linalg.norm(r) > tol * np.sqrt(len(x)) * 1e2 and np.linalg.norm(r) > 1e-6:
            sel.append(c)
            Qb = np.c_[Qb, r / np.linalg.norm(r)]
    H = M[:, sel]
    C = np.linalg.lstsq(H, M, rcond=None)[0]
    C[np.abs(C) < 1e-10] = 0.0
    resid = np.linalg.norm(H @ C - M) / max(np.linalg.norm(M), 1e-300)
    if resid > 1e-6:
        raise ValueError(f"product reduction not exact: {resid}")
    w = np.array([1.0 if pairs[s][0] == pairs[s][1] else 0.5 for s in sel])
    return pairs, sel, C, w


# ------------------------------------------------------------------------------------------------------------ the model
class GenKD:
    def __init__(self, phi_support, d, noise="known", N0=None, N_lb=None, tol=1e-8):
        self.pairs, self.sel, self.C, self.w = reduce_products(phi_support, tol)
        self.q = np.asarray(phi_support).shape[1]
        self.d, self.n, self.r = d, self.q * d, len(self.sel)
        self.noise = noise
        if noise == "known":
            self.Nfix = np.zeros((d, d)) if N0 is None else np.asarray(N0, float)
        elif noise == "unknown":
            self.Nfix = np.zeros((d, d)) if N_lb is None else np.asarray(N_lb, float)
        else:
            raise ValueError(noise)
        self.Nfix = (self.Nfix + self.Nfix.T) / 2
        self.Nh = np.linalg.cholesky(self.Nfix + 1e-13 * np.eye(d))
        # c[l][j][k] for ordered (j, k)
        q = self.q
        self.c = np.zeros((self.r, q, q))
        for col, (j, k) in enumerate(self.pairs):
            self.c[:, j, k] = self.C[:, col]
            self.c[:, k, j] = self.C[:, col]
        self.tp = [cp.Parameter((d, d), symmetric=True) for _ in range(self.r)]   # t_hat - [l = 0] Nfix
        self.eta = cp.Parameter(nonneg=True)
        self.eta_c = cp.Parameter(nonneg=True)        # tau-ball radius for the centre (N-3)
        self._cache = {}
        self.t_hat = None

    # ---------------------------------------------------------------- features of the reduced basis
    def h_of(self, phi):
        phi = np.atleast_2d(np.asarray(phi, float))
        M = np.stack([phi[:, j] * phi[:, k] for j, k in self.pairs], 1)
        return M[:, self.sel]

    # ---------------------------------------------------------------- the linear map (numpy)
    def D(self, G, N=None):
        q, d = self.q, self.d
        out = np.zeros((self.r, d, d))
        for l in range(self.r):
            for j in range(q):
                for k in range(q):
                    if self.c[l, j, k] != 0:
                        out[l] += self.c[l, j, k] * G[j * d:(j + 1) * d, k * d:(k + 1) * d]
        if N is not None:
            out[0] += N
        return out

    def Dstar_np(self, lam):
        q, d = self.q, self.d
        Y = np.zeros((self.n, self.n))
        for j in range(q):
            for k in range(q):
                Y[j * d:(j + 1) * d, k * d:(k + 1) * d] = sum(self.c[l, j, k] * lam[l] for l in range(self.r))
        return Y

    def wnorm(self, X):
        return float(np.sqrt(sum(self.w[l] * np.sum(X[l] ** 2) for l in range(self.r))))

    def m_of(self, phi_a, G, N):
        """factual second moment E[rho rho^T | a] = U G U^T + N."""
        U = UV(phi_a, self.d)
        return U @ G @ U.T + N

    # ---------------------------------------------------------------- ker D
    def kerD_basis(self, tol=1e-9):
        """Orthonormal basis (Frobenius on (Gamma, N) jointly, unit weights) of ker D on symmetric (X, Z);
        Z is present only under unknown noise. Returns list of (X, Z)."""
        Bg, Bn = sym_basis(self.n), sym_basis(self.d)
        cols = []
        for E in Bg:
            cols.append(np.concatenate([x.ravel() for x in self.D(E)]))
        if self.noise == "unknown":
            for E in Bn:
                Z = np.zeros((self.r, self.d, self.d)); Z[0] = E
                cols.append(Z.ravel())
        A = np.stack(cols, 1)
        _, s, Vt = np.linalg.svd(A)
        rank = int(np.sum(s > tol * max(s.max(), 1.0)))
        out = []
        for vec in Vt[rank:]:
            X = sum(vec[i] * Bg[i] for i in range(len(Bg)))
            Z = sum(vec[len(Bg) + i] * Bn[i] for i in range(len(Bn))) if self.noise == "unknown" else np.zeros((self.d, self.d))
            out.append((X, Z))
        return out

    # ---------------------------------------------------------------- moments
    def fit_moments(self, phi, rho, delta=0.05, clusters=None, chi2_dim=None):
        """Least squares of rho rho^T on h(a). Returns (t_hat (r, d, d) raw, eta_n(delta), cluster-robust cov)."""
        from scipy.stats import chi2
        rho = np.asarray(rho, float)
        n, d = rho.shape
        H = self.h_of(phi)
        iu = np.triu_indices(d)
        Y = (rho[:, :, None] * rho[:, None, :])[:, iu[0], iu[1]]
        A = H.T @ H / n
        Ai = np.linalg.inv(A)
        B = Ai @ (H.T @ Y / n)
        t = np.zeros((self.r, d, d))
        for l in range(self.r):
            M_ = np.zeros((d, d)); M_[iu] = B[l]
            t[l] = M_ + M_.T - np.diag(np.diag(M_))
        R = Y - H @ B
        infl = ((H @ Ai)[:, :, None] * R[:, None, :]).reshape(n, -1)
        if clusters is None:
            sums = infl
        else:
            _, inv = np.unique(clusters, return_inverse=True)
            sums = np.zeros((inv.max() + 1, infl.shape[1]))
            np.add.at(sums, inv, infl)
        cov = sums.T @ sums / n ** 2
        mult = np.where(iu[0] == iu[1], 1.0, 2.0)
        wv = np.sqrt((self.w[:, None] * mult[None, :]).reshape(-1))
        lam = np.linalg.eigvalsh(cov * wv[:, None] * wv[None, :]).max()
        eta = float(np.sqrt(chi2.ppf(1 - delta, len(wv) if chi2_dim is None else chi2_dim) * lam))
        return t, eta, cov

    # ---------------------------------------------------------------- set the data
    def set(self, t_hat, eta_n=0.0, inflate=1.05):
        """Sets t_hat (raw: N not subtracted) and eta = max(inflate * tau, eta_n, ETA_FLOOR), tau = completability distance."""
        t_hat = np.asarray(t_hat, float)
        t_hat = (t_hat + np.transpose(t_hat, (0, 2, 1))) / 2
        self.t_hat = t_hat
        tt = t_hat.copy(); tt[0] = tt[0] - self.Nfix
        for l in range(self.r):
            self.tp[l].value = tt[l]
        self.tau = self.completability()
        self.eta_val = max(inflate * self.tau, float(eta_n), ETA_FLOOR)
        self.eta.value = self.eta_val
        self.eta_c_val = max(inflate * self.tau, self.tau + 1e-7 * (1 + self.wnorm(t_hat)), ETA_FLOOR)
        self.eta_c.value = self.eta_c_val
        self._centre = {}
        return self.eta_val

    def _get(self, key, build):
        if key not in self._cache:
            self._cache[key] = build()
        return self._cache[key]

    def _Dexpr(self, G, Np):
        q, d = self.q, self.d
        out = []
        for l in range(self.r):
            e = 0
            for j in range(q):
                for k in range(q):
                    if self.c[l, j, k] != 0:
                        e = e + self.c[l, j, k] * G[j * d:(j + 1) * d, k * d:(k + 1) * d]
            if l == 0 and Np is not None:
                e = e + Np
            out.append(e)
        return out

    def _resid(self, G, Np):
        De = self._Dexpr(G, Np)
        return cp.hstack([np.sqrt(self.w[l]) * cp.vec(De[l] - self.tp[l], order="F") for l in range(self.r)])

    def _vars(self):
        G = cp.Variable((self.n, self.n), PSD=True)
        Np = cp.Variable((self.d, self.d), PSD=True) if self.noise == "unknown" else None
        return G, Np

    # ---------------------------------------------------------------- completability and centre
    def completability(self):
        def build():
            G, Np = self._vars()
            return dict(G=G, prob=cp.Problem(cp.Minimize(cp.norm(self._resid(G, Np), 2))))
        p = self._get("comp", build)
        try:
            return max(_solve(p["prob"]), 0.0)
        except RuntimeError:
            # fallback (counted): an UPPER bound on tau from a feasible point, the PSD clip of the minimum-norm solution of
            # D(Gamma) = t_hat - D(0, N_fix) with N' = 0. A larger tau only enlarges eta and eta_c (conservative).
            STATS["tau_fallback"] = STATS.get("tau_fallback", 0) + 1
            Bg = sym_basis(self.n)
            A = np.stack([np.concatenate([np.sqrt(self.w[l]) * x.ravel() for l, x in enumerate(self.D(E))]) for E in Bg], 1)
            tt = np.concatenate([np.sqrt(self.w[l]) * self.tp[l].value.ravel() for l in range(self.r)])
            coef = np.linalg.lstsq(A, tt, rcond=None)[0]
            G = sum(c * E for c, E in zip(coef, Bg))
            w_, V_ = np.linalg.eigh((G + G.T) / 2)
            G = (V_ * np.maximum(w_, 0)) @ V_.T
            tfix = self.t_hat.copy(); tfix[0] = tfix[0] - self.Nfix
            return float(self.wnorm(self.D(G) - tfix))

    def centre(self, kind="tau"):
        """Point estimate (Gamma_c, N_c).
        kind 'tau' (v4.2, N-3): the minimum joint-Frobenius-norm point (||Gamma||^2 + ||N - N_lb||^2) of S_{eta_c},
          eta_c = max(1.05 tau, ETA_FLOOR). Unique (strictly convex objective) and stable when D is ill-conditioned.
        kind 'eta' (v4.1, reported only): the max-min-eigenvalue point of S_eta."""
        if kind in self._centre:
            return self._centre[kind]

        def build_tau():
            G, Np = self._vars()
            obj = cp.sum_squares(G) + (cp.sum_squares(Np) if Np is not None else 0)
            return dict(G=G, Np=Np, prob=cp.Problem(cp.Minimize(obj), [cp.norm(self._resid(G, Np), 2) <= self.eta_c]))

        def build_eta():
            G, Np = self._vars()
            t = cp.Variable()
            cons = [cp.norm(self._resid(G, Np), 2) <= self.eta, G >> t * np.eye(self.n), t <= 1e6]
            if Np is not None:
                cons.append(Np >> t * np.eye(self.d))
            return dict(G=G, Np=Np, prob=cp.Problem(cp.Maximize(t), cons))
        p = self._get("centre_" + kind, build_tau if kind == "tau" else build_eta)
        for attempt in range(6):
            try:
                _solve(p["prob"])
                break
            except RuntimeError:
                # tau is itself an SDP value; if the eta_c-ball is numerically empty, enlarge it (counted, reported)
                if kind != "tau" or attempt == 5:
                    raise
                STATS["centre_retry"] = STATS.get("centre_retry", 0) + 1
                self.eta_c_val = max(2 * self.eta_c_val, 1e-6 * (1 + self.wnorm(self.t_hat)))
                self.eta_c.value = self.eta_c_val
        G = (p["G"].value + p["G"].value.T) / 2
        N = self.Nfix + ((p["Np"].value + p["Np"].value.T) / 2 if p["Np"] is not None else 0)
        self._centre[kind] = (G, N)
        return self._centre[kind]

    # ---------------------------------------------------------------- risk
    def risk(self, L, G, N, u, v):
        d = self.d
        E = UV(v, d) - L @ UV(u, d)
        return float(np.trace(E @ G @ E.T) + np.trace(L @ N @ L.T))

    @staticmethod
    def Q_of(L, u, v, d):
        E = UV(v, d) - L @ UV(u, d)
        return E.T @ E

    # ---------------------------------------------------------------- support function (interval)
    def _sup_prob(self):
        def build():
            G, Np = self._vars()
            Cp = cp.Parameter((self.n, self.n), symmetric=True)
            Wp = cp.Parameter((self.d, self.d), symmetric=True)
            obj = cp.trace(Cp @ G)
            if Np is not None:
                obj = obj + cp.trace(Wp @ Np)
            return dict(G=G, Np=Np, C=Cp, W=Wp, prob=cp.Problem(cp.Maximize(obj), [cp.norm(self._resid(G, Np), 2) <= self.eta]))
        return self._get("sup", build)

    def support(self, Cm, Wm=None, sense=1):
        """sense * max over S_eta of sense * (<Cm, Gamma> + <Wm, N>). Returns (value, Gamma, N)."""
        p = self._sup_prob()
        Cm = np.asarray(Cm, float); Wm = np.zeros((self.d, self.d)) if Wm is None else np.asarray(Wm, float)
        p["C"].value = sense * (Cm + Cm.T) / 2
        p["W"].value = sense * (Wm + Wm.T) / 2
        val = sense * _solve(p["prob"])
        G = p["G"].value
        N = self.Nfix + (p["Np"].value if p["Np"] is not None else 0)
        return val + float(np.sum(Wm * self.Nfix)), (G + G.T) / 2, (N + N.T) / 2 if np.ndim(N) else N

    def interval(self, L, u, v):
        """Sharp interval [min, max] of R(L) over S_eta (two SDPs)."""
        Q = self.Q_of(L, u, v, self.d)
        W = L.T @ L
        lo = self.support(Q, W, -1)
        hi = self.support(Q, W, +1)
        return lo[0], hi[0], lo[1:], hi[1:]

    # ---------------------------------------------------------------- dual certificate and minimax
    def _lam_vars(self):
        return [cp.Variable((self.d, self.d), symmetric=True) for _ in range(self.r)]

    def _Dstar_expr(self, lam):
        q, d = self.q, self.d
        blocks = []
        for j in range(q):
            row = []
            for k in range(q):
                e = 0
                for l in range(self.r):
                    if self.c[l, j, k] != 0:
                        e = e + self.c[l, j, k] * lam[l]
                row.append(e if not isinstance(e, int) else np.zeros((d, d)))
            blocks.append(row)
        return cp.bmat(blocks)

    def _dual_obj(self, lam):
        lin = sum(cp.trace(lam[l] @ self.tp[l]) for l in range(self.r))
        nrm = cp.norm(cp.hstack([cp.vec(lam[l], order="F") / np.sqrt(self.w[l]) for l in range(self.r)]), 2)
        return lin + self.eta * nrm

    def _cert_prob(self):
        def build():
            lam = self._lam_vars()
            Qp = cp.Parameter((self.n, self.n), symmetric=True)
            Wp = cp.Parameter((self.d, self.d), symmetric=True)
            Ys = self._Dstar_expr(lam)
            cons = [Ys - Qp >> 0]
            if self.noise == "unknown":
                cons.append(lam[0] - Wp >> 0)
            return dict(lam=lam, Q=Qp, W=Wp, prob=cp.Problem(cp.Minimize(self._dual_obj(lam)), cons))
        return self._get("cert", build)

    def certificate(self, L, u, v):
        """Dual certificate of max_S R(L): returns (value, lam). value = <lam, t_hat - D(0, Nfix)> + eta ||lam|| + tr(L Nfix L^T)."""
        p = self._cert_prob()
        p["Q"].value = self.Q_of(L, u, v, self.d)
        p["W"].value = (L.T @ L + (L.T @ L).T) / 2
        val = _solve(p["prob"])
        return val + float(np.trace(L @ self.Nfix @ L.T)), [x.value for x in p["lam"]]

    def _mm_prob(self):
        def build():
            q, d = self.q, self.d
            lam = self._lam_vars()
            L = cp.Variable((d, d))
            u, v = cp.Parameter(q), cp.Parameter(q)
            Ue = cp.hstack([u[j] * np.eye(d) for j in range(q)])
            Ve = cp.hstack([v[j] * np.eye(d) for j in range(q)])
            Er = Ve - L @ Ue
            Ys = self._Dstar_expr(lam)
            cons = [cp.bmat([[Ys, Er.T], [Er, np.eye(d)]]) >> 0]
            if self.noise == "unknown":
                cons.append(cp.bmat([[lam[0], L.T], [L, np.eye(d)]]) >> 0)
            obj = self._dual_obj(lam) + cp.sum_squares(L @ self.Nh)
            return dict(L=L, lam=lam, u=u, v=v, prob=cp.Problem(cp.Minimize(obj), cons))
        return self._get("mm", build)

    def minimax(self, u, v):
        """Minimax rule of G2(6). Returns (L, value)."""
        p = self._mm_prob()
        p["u"].value, p["v"].value = np.asarray(u, float), np.asarray(v, float)
        val = _solve(p["prob"])
        return p["L"].value.copy(), val

    # ---------------------------------------------------------------- identified-risk subspace and L_id
    def lid_constraints(self, u, v, ker=None):
        ker = self.kerD_basis() if ker is None else ker
        U, V = UV(u, self.d), UV(v, self.d)
        rows, rhs = [], []
        for X, Z in ker:
            rows.append((2 * V @ X @ U.T).ravel())
            # general form (PROOF_REVIEW.md section 3.10): 2 <L, V X U^T> = tr(V X V^T). It equals the registered -tr Z when
            # the product relations used by D also hold at a' (a' in the support); it differs only for off-support queries.
            rhs.append(float(np.trace(V @ X @ V.T)))
        return np.array(rows).reshape(-1, self.d * self.d), np.array(rhs)

    def L_id(self, u, v, G=None, N=None, ker=None):
        """argmin over L_id of R(L; Gamma, N) at the centre (default). Returns (L, ok) where ok is False if L_id is empty."""
        d = self.d
        if G is None:
            G, N = self.centre()
        U, V = UV(u, d), UV(v, d)
        M = U @ G @ U.T + N
        K = V @ G @ U.T
        A, b = self.lid_constraints(u, v, ker)
        if len(A):
            Uu, s, Vt = np.linalg.svd(A, full_matrices=False)
            keep = s > 1e-9 * max(s.max(), 1e-300)
            A2 = (np.diag(s[keep]) @ Vt[keep]); b2 = Uu[:, keep].T @ b
            x_ls = np.linalg.lstsq(A, b, rcond=None)[0]
            ok = np.linalg.norm(A @ x_ls - b) <= 1e-8 * (1 + np.linalg.norm(b))   # L_id is empty if the system is inconsistent
        else:
            A2, b2, ok = np.zeros((0, d * d)), np.zeros(0), True
        Hs = 2 * np.kron(np.eye(d), M)
        m = A2.shape[0]
        KKT = np.block([[Hs, A2.T], [A2, np.zeros((m, m))]])
        rhs = np.concatenate([2 * K.ravel(), b2])
        sol = np.linalg.lstsq(KKT, rhs, rcond=None)[0]
        return sol[:d * d].reshape(d, d), bool(ok)

    def identified_risk(self, L, u, v):
        G, N = self.centre()
        return self.risk(L, G, N, u, v)

    # ---------------------------------------------------------------- zero-skew (min-norm) completion
    def zc(self, u, v, ker=None):
        """L = K M^-1 at the min-norm representative: (Gamma_c, N_c) minus its projection on ker D (joint Frobenius, unit weights)."""
        ker = self.kerD_basis() if ker is None else ker
        G, N = self.centre()
        G0, N0 = G.copy(), N.copy()
        for X, Z in ker:
            a = np.sum(X * G) + (np.sum(Z * (N - self.Nfix)) if self.noise == "unknown" else 0.0)
            G0 = G0 - a * X
            if self.noise == "unknown":
                N0 = N0 - a * Z
        U, V = UV(u, self.d), UV(v, self.d)
        M = U @ G0 @ U.T + N0
        return V @ G0 @ U.T @ np.linalg.pinv(M)
