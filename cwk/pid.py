"""Partial identification of the cross-action kernel: identified sets, risk intervals, minimax rules, certificates.

Implements internal/THEORY_v2.md (commit 0b5453f), Sections 1-7 and the module specification of 9.1.

Conventions. ``q`` basis functions, ``d`` outcome coordinates, ``n = q d``. ``T`` is an n x n symmetric matrix that estimates the
tau-even part Gamma_S = Pi_+ Gamma of the coefficient covariance Gamma = B B^T (blocks Gamma_jk = B_j B_k^T); its off-diagonal
blocks are S_jk / 2 where S_jk are the moment-regression coefficients of E[rho rho^T | a] = sum_{j<=k} psi_j psi_k S_jk.
``u = psi(a)`` (executed action), ``v = psi(a')`` (query action); U = u^T kron I_d, V = v^T kron I_d.
A rule is a d x d matrix L: prediction mu(a') + L (y(a) - mu(a)).  R(L; Gamma) = <Q_L, Gamma> + tr(L N L^T), Q_L = (V-LU)^T (V-LU).

Solvers: Clarabel, SCS fallback. The relaxed set is S_eta(T) = {Gamma >= 0 : ||Pi_+ Gamma - T||_F <= eta}; eta is floored at
``ETA_FLOOR`` (an exactly zero SOC radius is numerically degenerate), so "eta = 0" means eta = 1e-8.
"""
import warnings

import numpy as np
import cvxpy as cp
from scipy.linalg import eigh, null_space

warnings.filterwarnings("ignore", category=UserWarning, module="cvxpy")
ETA_FLOOR = 1e-8
J2 = np.array([[0.0, -1.0], [1.0, 0.0]])
E0 = -J2                                     # [[0, 1], [-1, 0]]: generator of the skew coordinate of block (j, k)
LAST_FALLBACK = {"scs": 0, "fail": 0}


# ---------------------------------------------------------------------------------------------------------------- linear algebra
def ptrans(G, q, d):
    """Partial transpose: transpose every d x d block."""
    X = np.zeros_like(G)
    for j in range(q):
        for k in range(q):
            X[j * d:(j + 1) * d, k * d:(k + 1) * d] = G[j * d:(j + 1) * d, k * d:(k + 1) * d].T
    return X


def ptrans_expr(Z, q, d):
    return cp.bmat([[Z[j * d:(j + 1) * d, k * d:(k + 1) * d].T for k in range(q)] for j in range(q)])


def split(G, q, d):
    """(Gamma_S, calA) = (Pi_+ Gamma, Pi_- Gamma)."""
    Gt = ptrans(G, q, d)
    return (G + Gt) / 2, (G - Gt) / 2


def UV(u, d):
    return np.kron(np.asarray(u, float)[None, :], np.eye(d))


def skew_basis(d):
    out = []
    for s in range(d):
        for t in range(s + 1, d):
            E = np.zeros((d, d))
            E[s, t], E[t, s] = 1.0, -1.0
            out.append(E)
    return out


def calA(Alist, q, d):
    """tau-odd symmetric matrix with skew blocks A_jk at (j, k) and -A_jk at (k, j)."""
    X = np.zeros((q * d, q * d))
    for (j, k), A in Alist.items():
        X[j * d:(j + 1) * d, k * d:(k + 1) * d] = A
        X[k * d:(k + 1) * d, j * d:(j + 1) * d] = -A
    return X


def gen_basis(q, d):
    """Orthogonal basis F_i of V_- (tau-odd symmetric matrices) and the block pairs (j, k) they belong to."""
    Fs, idx = [], []
    for j in range(q):
        for k in range(j + 1, q):
            for E in skew_basis(d):
                Fs.append(calA({(j, k): E}, q, d))
                idx.append((j, k))
    return Fs, idx


def T_from_moments(S, q, d, N=None):
    """T from the moment-regression dictionary (j, k) -> S_jk (symmetric d x d). Off-diagonal blocks S_jk / 2.
    ``N`` (d x d, known fresh noise) is subtracted from the (0, 0) block when given."""
    T = np.zeros((q * d, q * d))
    for (j, k), M_ in S.items():
        if j == k:
            T[j * d:(j + 1) * d, j * d:(j + 1) * d] = M_
        else:
            T[j * d:(j + 1) * d, k * d:(k + 1) * d] = M_ / 2
            T[k * d:(k + 1) * d, j * d:(j + 1) * d] = M_.T / 2
    if N is not None:
        T[:d, :d] -= N
    return T


def risk(L, G, N, u, v):
    d = N.shape[0]
    E = UV(v, d) - L @ UV(u, d)
    return float(np.trace(E @ G @ E.T) + np.trace(L @ N @ L.T))


def Q_of(L, u, v, d):
    E = UV(v, d) - L @ UV(u, d)
    return E.T @ E


def mnorm2(X, M):
    return float(np.trace(X @ np.linalg.pinv(M) @ X.T))


def lsym(Ks, M):
    """Unique symmetric solution of L M + M L = 2 Ks (eigenbasis of M; null directions of M give 0), eq. (4.2)."""
    w, Qm = np.linalg.eigh((M + M.T) / 2)
    Kt = Qm.T @ ((Ks + Ks.T) / 2) @ Qm
    den = w[:, None] + w[None, :]
    Lt = np.where(den > 1e-12 * max(w.max(), 1e-300), 2 * Kt / np.where(den > 0, den, 1), 0.0)
    return Qm @ Lt @ Qm.T


def _solve(prob, tries=("CLARABEL", "SCS")):
    last = None
    for s in tries:
        try:
            if s == "SCS":
                prob.solve(solver=cp.SCS, eps=1e-8, max_iters=200000)
                LAST_FALLBACK["scs"] += 1
            else:
                prob.solve(solver=cp.CLARABEL)
            if prob.status in ("optimal", "optimal_inaccurate") and prob.value is not None and np.isfinite(prob.value):
                return prob.value
        except BaseException as e:                  # noqa  (Clarabel can raise pyo3 PanicException, a BaseException, on degenerate data)
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            last = e
    LAST_FALLBACK["fail"] += 1
    raise RuntimeError(f"SDP failed: status {getattr(prob, 'status', None)} {last}")


# ---------------------------------------------------------------------------------------------------------------- compiled problems
class PISolver:
    """All SDPs of one (q, d, N) shape with ``T`` and ``eta`` as DPP parameters: compiled once, re-solved for every bin / replication.

    ``N`` is the known fresh-noise covariance (default 0); ``unknown_N`` problems treat N as a free PSD variable (Prop 2).
    Call ``set(T, eta)`` first."""

    def __init__(self, q, d, N=None):
        self.q, self.d, self.n = q, d, q * d
        self.N = np.zeros((d, d)) if N is None else np.asarray(N, float)
        self.Nh = np.linalg.cholesky(self.N + 1e-14 * np.eye(d))
        self.T = cp.Parameter((self.n, self.n), symmetric=True)
        self.eta = cp.Parameter(nonneg=True)
        self._cache = {}
        self._Tv = None

    def set(self, T, eta):
        T = (np.asarray(T, float) + np.asarray(T, float).T) / 2
        self.T.value = T
        self.eta.value = max(float(eta), ETA_FLOOR)
        self._Tv = T

    def _get(self, key, build):
        if key not in self._cache:
            self._cache[key] = build()
        return self._cache[key]

    # ---- primal: support function over S_eta (known N or unknown N)
    def _support_prob(self, unknown_N):
        def build():
            q, d, n = self.q, self.d, self.n
            G = cp.Variable((n, n), PSD=True)
            C = cp.Parameter((n, n), symmetric=True)
            ex = (G + ptrans_expr(G, q, d)) / 2
            if unknown_N:
                Nv = cp.Variable((d, d), PSD=True)
                W = cp.Parameter((d, d), symmetric=True)
                E00 = np.zeros((q, q)); E00[0, 0] = 1
                cons = [cp.norm(ex + cp.kron(E00, Nv) - self.T, "fro") <= self.eta]
                obj = cp.trace(C @ G) + cp.trace(W @ Nv)
                return dict(G=G, C=C, W=W, Nv=Nv, prob=cp.Problem(cp.Maximize(obj), cons))
            cons = [cp.norm(ex - self.T, "fro") <= self.eta]
            return dict(G=G, C=C, prob=cp.Problem(cp.Maximize(cp.trace(C @ G)), cons))
        return self._get(("sup", unknown_N), build)

    def support(self, C, sense=1, unknown_N=False, W=None):
        """sense * max_{S_eta} sense * <C, Gamma> (+ sense * <W, N> if unknown N): sense=+1 the max, -1 the min. Returns (value, Gamma)."""
        p = self._support_prob(unknown_N)
        C = np.asarray(C, float)
        p["C"].value = sense * (C + C.T) / 2
        if unknown_N:
            p["W"].value = sense * (np.zeros((self.d, self.d)) if W is None else (W + W.T) / 2)
        val = _solve(p["prob"])
        return sense * val, p["G"].value

    # ---- completability distance
    def completability(self):
        def build():
            n = self.n
            G = cp.Variable((n, n), PSD=True)
            return dict(G=G, prob=cp.Problem(cp.Minimize(cp.norm((G + ptrans_expr(G, self.q, self.d)) / 2 - self.T, "fro"))))
        p = self._get("comp", build)
        val = _solve(p["prob"])
        Gc = p["G"].value
        return float(val), (Gc + Gc.T) / 2

    # ---- dual certificate (4.3) / (3.3)
    def _dual_prob(self, unknown_N):
        def build():
            q, d, n = self.q, self.d, self.n
            Y = cp.Variable((n, n), symmetric=True)
            Qp = cp.Parameter((n, n), symmetric=True)
            cons = [Y - Qp >> 0, Y == ptrans_expr(Y, q, d)]
            out = dict(Y=Y, Q=Qp)
            if unknown_N:
                Wp = cp.Parameter((d, d), symmetric=True)
                cons.append(Y[:d, :d] - Wp >> 0)
                out["W"] = Wp
            out["prob"] = cp.Problem(cp.Minimize(cp.trace(Y @ self.T) + self.eta * cp.norm(Y, "fro")), cons)
            return out
        return self._get(("dual", unknown_N), build)

    def dual_certificate(self, Q, unknown_N=False, L=None):
        """argmin <Y, T> + eta ||Y||_F, Y = Y^tau, Y >= Q [, Y_00 >= L^T L]. Returns (Y made exactly feasible, value)."""
        p = self._dual_prob(unknown_N)
        Q = (np.asarray(Q, float) + np.asarray(Q, float).T) / 2
        p["Q"].value = Q
        if unknown_N:
            p["W"].value = np.zeros((self.d, self.d)) if L is None else L.T @ L
        _solve(p["prob"])
        Y = p["Y"].value
        Y = (Y + ptrans(Y, self.q, self.d)) / 2
        Y = (Y + Y.T) / 2
        lam = np.linalg.eigvalsh(Y - Q).min()
        if unknown_N:
            lam = min(lam, np.linalg.eigvalsh(Y[:self.d, :self.d] - (L.T @ L if L is not None else 0)).min())
        Y = Y + max(0.0, -lam) * np.eye(self.n)             # exact feasibility (I is tau-even); needed for validity of (4.4)
        val = float(np.sum(Y * self._Tv) + self.eta.value * np.linalg.norm(Y))
        return Y, val

    # ---- minimax rule (7.1)
    def _mm_prob(self, unknown_N):
        def build():
            q, d, n = self.q, self.d, self.n
            L = cp.Variable((d, d))
            Y = cp.Variable((n, n), symmetric=True)
            u, v = cp.Parameter(q), cp.Parameter(q)
            Ue = cp.hstack([u[j] * np.eye(d) for j in range(q)])
            Ve = cp.hstack([v[j] * np.eye(d) for j in range(q)])
            Er = Ve - L @ Ue
            cons = [Y == ptrans_expr(Y, q, d), cp.bmat([[Y, Er.T], [Er, np.eye(d)]]) >> 0]
            obj = cp.trace(Y @ self.T) + self.eta * cp.norm(Y, "fro")
            if unknown_N:
                cons.append(cp.bmat([[Y[:d, :d], L.T], [L, np.eye(d)]]) >> 0)
            else:
                obj = obj + cp.sum_squares(L @ self.Nh)
            return dict(L=L, Y=Y, u=u, v=v, prob=cp.Problem(cp.Minimize(obj), cons))
        return self._get(("mm", unknown_N), build)

    def minimax_rule(self, u, v, unknown_N=False):
        """SDP (7.1). Returns (L^, Y^, value V^)."""
        p = self._mm_prob(unknown_N)
        p["u"].value, p["v"].value = np.asarray(u, float), np.asarray(v, float)
        val = _solve(p["prob"])
        return p["L"].value.copy(), p["Y"].value.copy(), val


# ---------------------------------------------------------------------------------------------------------------- functional API (9.1)
def completability(T, q, d):
    """tau = min_{Gamma >= 0} ||Pi_+ Gamma - T||_F; returns (tau, Tc = Pi_+ Gamma_c the nearest completable matrix)."""
    s = PISolver(q, d)
    s.set(T, 0.0)
    tau, Gc = s.completability()
    return tau, ptrans(Gc, q, d) / 2 + Gc / 2


def support(Q, T, q, d, eta=0.0, sense=1, N=None, unknown_N=False, W=None):
    """sense * max/min over S_eta(T) of <Q, Gamma>. Returns (value, Gamma)."""
    s = PISolver(q, d, N)
    s.set(T, eta)
    return s.support(Q, sense, unknown_N, W)


def dual_certificate(Q, T, q, d, eta=0.0, unknown_N=False, L=None, N=None):
    s = PISolver(q, d, N)
    s.set(T, eta)
    return s.dual_certificate(Q, unknown_N, L)


def minimax_rule(T, eta, u, v, N=None, unknown_N=False):
    """Rule of (7.1): returns (L, Y, value). ``T`` is Gamma_S-hat (known N, N already subtracted) or T_T (unknown N)."""
    q = len(u)
    d = T.shape[0] // q
    s = PISolver(q, d, N)
    s.set(T, eta)
    return s.minimax_rule(u, v, unknown_N)


def risk_interval(Qbar, T, q, d, eta=0.0, noise=0.0):
    """Identified interval [-h(-Qbar), h(Qbar)] + noise of the (integrated) risk of a linear family, Thm 2(4)."""
    s = PISolver(q, d)
    s.set(T, eta)
    return s.support(Qbar, -1)[0] + noise, s.support(Qbar, 1)[0] + noise


def minimax_union(cands, eta, N=None):
    """Prop 8: minimax rule over a union of candidate bases. ``cands``: list of dict(T, q, u, v) with the same d. Returns (L, t, [per-candidate
    worst-case risk])."""
    d = cands[0]["T"].shape[0] // len(cands[0]["u"])
    N = np.zeros((d, d)) if N is None else N
    L = cp.Variable((d, d))
    t = cp.Variable()
    cons, Ys = [], []
    for c in cands:
        q = len(c["u"]); n = q * d
        Y = cp.Variable((n, n), symmetric=True)
        Er = np.kron(np.asarray(c["v"], float)[None, :], np.eye(d)) - L @ np.kron(np.asarray(c["u"], float)[None, :], np.eye(d))
        cons += [Y == ptrans_expr(Y, q, d), cp.bmat([[Y, Er.T], [Er, np.eye(d)]]) >> 0,
                 cp.trace(Y @ c["T"]) + max(eta, ETA_FLOOR) * cp.norm(Y, "fro") + cp.sum_squares(L @ np.linalg.cholesky(N + 1e-14 * np.eye(d))) <= t]
        Ys.append(Y)
    _solve(cp.Problem(cp.Minimize(t), cons))
    Lv = L.value
    wc = []
    for c in cands:
        q = len(c["u"]); s = PISolver(q, d, N); s.set(c["T"], eta)
        wc.append(s.support(Q_of(Lv, c["u"], c["v"], d), 1)[0] + float(np.trace(Lv @ N @ Lv.T)))
    return Lv, float(t.value), wc


# ---------------------------------------------------------------------------------------------------------------- d = 2 pointwise rules
def pointwise_d2(T, eta, u, v, N=None, solver=None, Tc=None, rcond=1e-15):
    """d = 2 closed forms (Thm 4(6), Thm 5(3), (4.2)). ``Tc``: tau-even matrix used for K_s, M (default T; Algorithm 1 uses the nearest
    completable matrix). delta_pm: range of the skew coordinate of V Gamma U^T over S_eta(T) (two SDPs), delta* = (X_12 - X_21)/tr M^+.
    Returns dict(delta_minus, delta_plus, delta_star, delta_mm, L_mm, L_c, L_sym, Ks, M)."""
    q = len(u)
    d = 2
    N = np.zeros((2, 2)) if N is None else N
    U, V = UV(u, d), UV(v, d)
    Tc = T if Tc is None else Tc
    Ks, M = V @ Tc @ U.T, U @ Tc @ U.T + N
    A = U.T @ J2.T @ V
    C = (A + A.T) / 4                                   # delta(Gamma) = <J, V Gamma U^T> / 2 = <C, Gamma>
    if solver is None:
        solver = PISolver(q, d, N)
        solver.set(T, eta)
    dh = solver.support(C, 1)[0]
    dl = solver.support(C, -1)[0]
    Mi = np.linalg.pinv(M, rcond=rcond)
    X = Ks @ Mi
    dstar = (X[0, 1] - X[1, 0]) / np.trace(Mi)
    dmm = float(np.clip(dstar, dl, dh))
    return dict(delta_minus=dl, delta_plus=dh, delta_star=float(dstar), delta_mm=dmm,
                L_mm=(Ks + dmm * J2) @ Mi, L_c=(Ks + (dl + dh) / 2 * J2) @ Mi, L_sym=lsym(Ks, M), Ks=Ks, M=M)


# ---------------------------------------------------------------------------------------------------------------- Chebyshev sandwich (Thm 5(6))
def _meb(P):
    c = cp.Variable(P.shape[1]); t = cp.Variable()
    _solve(cp.Problem(cp.Minimize(t), [cp.norm(p - c) <= t for p in P]))
    return c.value, float(t.value)


def chebyshev_sandwich(support_fn, k, n_dir=100, seed=0):
    """Inner/outer polyhedral sandwich of a convex body D in R^k (k = 2, 3) given ``support_fn(g) -> (h, y)`` (support value and a support
    point for the unit direction g). Returns dict(r_in2, r_out2, c_in, c_out, cert2): r_in^2 <= r^2 <= r_out^2 and the worst-case squared
    distance of the inner centre to the outer vertices (a bound on its regret)."""
    from scipy.spatial import HalfspaceIntersection
    rng = np.random.default_rng(seed)
    if k == 2:
        ang = np.linspace(0, 2 * np.pi, n_dir, endpoint=False)
        dirs = np.c_[np.cos(ang), np.sin(ang)]
    else:
        dirs = rng.standard_normal((n_dir, k)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    pts, hs = [], []
    for g in dirs:
        h, y = support_fn(g)
        pts.append(np.asarray(y, float)); hs.append(h)
    pts, hs = np.array(pts), np.array(hs)
    c_in, r_in = _meb(pts)
    hsi = HalfspaceIntersection(np.c_[dirs, -hs - 1e-9], pts.mean(0))
    verts = hsi.intersections
    c_out, r_out = _meb(verts)
    cert = float(np.max(np.linalg.norm(verts - c_in, axis=1)))
    return dict(r_in2=r_in ** 2, r_out2=r_out ** 2, c_in=c_in, c_out=c_out, cert2=cert ** 2)


# ---------------------------------------------------------------------------------------------------------------- estimation and certificates
def _products(psi):
    q = psi.shape[1]
    cols = [(j, k) for j in range(q) for k in range(j, q)]
    return cols, np.stack([psi[:, j] * psi[:, k] for j, k in cols], 1)


def moment_regression(psi, rho, delta=None, episodes=None, N=None, ridge=1e-9):
    """Least squares of rho rho^T on the products psi_j psi_k. Returns dict(T (raw, N not subtracted), Tn (N subtracted from block 00),
    S, eta (if ``delta`` is given: eta_n(delta) = sqrt(chi2_{m, 1-delta} lambda_max(Sigma^) / n) with the cluster-robust covariance of the
    coefficients, in the Frobenius geometry of T), n)."""
    n, d = rho.shape
    q = psi.shape[1]
    cols, Phi = _products(psi)
    iu = np.triu_indices(d)
    Y = (rho[:, :, None] * rho[:, None, :])[:, iu[0], iu[1]]
    A = Phi.T @ Phi / n + ridge * np.eye(len(cols))
    Ai = np.linalg.inv(A)
    B = Ai @ (Phi.T @ Y / n)
    S = {}
    for c, jk in enumerate(cols):
        M_ = np.zeros((d, d)); M_[iu] = B[c]
        S[jk] = M_ + M_.T - np.diag(np.diag(M_))
    out = dict(S=S, T=T_from_moments(S, q, d), n=n)
    out["Tn"] = T_from_moments(S, q, d, N)
    if delta is not None:
        from scipy.stats import chi2
        R = Y - Phi @ B
        Wn = Phi @ Ai                                           # (n, m)
        infl = (Wn[:, :, None] * R[:, None, :]).reshape(n, -1)  # influence of vec(B) (m * my)
        if episodes is None:
            sums = infl
        else:
            _, inv = np.unique(episodes, return_inverse=True)
            sums = np.zeros((inv.max() + 1, infl.shape[1]))
            np.add.at(sums, inv, infl)
        cov = sums.T @ sums / n ** 2                            # Cov of vec(B-hat)
        wc = np.array([1.0 if j == k else 0.5 for (j, k) in cols])
        mult = np.where(iu[0] == iu[1], 1.0, 2.0)
        wv = np.sqrt((wc[:, None] * mult[None, :]).reshape(-1))
        lam = np.linalg.eigvalsh(cov * wv[:, None] * wv[None, :]).max()
        out["eta"] = float(np.sqrt(chi2.ppf(1 - delta, len(wv)) * lam))
    return out


def certificate_ucb(Y, L, psi2, rho2, episodes2, N=None, z=1.645, noise_L=None):
    """Prop 6 (split-sample certificate). Y: tau-even (n x n) feasible certificate (an average over queries is allowed); L: the rule (or the
    mean of tr L N L^T over the queries through ``noise_L``). On fold-C data (psi2, rho2) the functional <Y, T_raw2> is estimated by least
    squares; theta = <Y, T_raw2> - <Y_00, N> + tr L N L^T, cluster-robust se. Returns (theta, se, ucb)."""
    n, d = rho2.shape
    q = psi2.shape[1]
    N = np.zeros((d, d)) if N is None else N
    cols, Phi = _products(psi2)
    t = np.stack([np.einsum("ni,ij,nj->n", rho2, Y[j * d:(j + 1) * d, k * d:(k + 1) * d], rho2) for (j, k) in cols], 1)
    A = Phi.T @ Phi / n
    Wn = Phi @ np.linalg.inv(A)
    beta = np.linalg.solve(Phi.T @ Phi, Phi.T @ t)
    est = float(np.mean((Wn * t).sum(1)))
    s = (Wn * (t - Phi @ beta)).sum(1)
    _, inv = np.unique(episodes2, return_inverse=True)
    sums = np.bincount(inv, weights=s)
    se = float(np.sqrt((sums ** 2).sum()) / n)
    if noise_L is None:
        noise_L = float(np.trace(L @ N @ L.T)) if L is not None else 0.0
    theta = est - float(np.trace(Y[:d, :d] @ N)) + noise_L
    return theta, se, theta + z * se


# ---------------------------------------------------------------------------------------------------------------- point-identification certificates
def _cert(G0, q, d, tol=1e-8):
    n = q * d
    Fs, _ = gen_basis(q, d)
    w, Vv = np.linalg.eigh(G0)
    sel = w < tol * w.max()
    Kn = Vv[:, sel]
    k = Kn.shape[1]
    if k == 0:
        return True, True, True
    Y = cp.Variable((k, k), symmetric=True); t = cp.Variable()
    try:
        val = _solve(cp.Problem(cp.Maximize(t), [cp.trace(Kn @ Y @ Kn.T @ F) == 0 for F in Fs] + [Y >> t * np.eye(k), cp.trace(Y) == 1]))
    except RuntimeError:
        val = None
    c1 = val is not None and val > 1e-7
    c2p = np.linalg.matrix_rank(np.array([(Kn.T @ F @ Kn).ravel() for F in Fs]), 1e-8) == len(Fs)
    c2 = np.linalg.matrix_rank(np.array([(F @ Kn).ravel() for F in Fs]), 1e-8) == len(Fs)
    return bool(c1), bool(c2), bool(c2p)


def pinned_certificate(Gamma, q, d):
    """(C1, C2) of Prop 3(a): together they imply S = {Gamma}."""
    c1, c2, _ = _cert(Gamma, q, d)
    return c1, c2


def stable_pinned_certificate(Gamma, q, d):
    """(C1, C2') of Prop 3(b): iff T cap V_- = {0}; stable (linear-rate) point identification."""
    c1, _, c2p = _cert(Gamma, q, d)
    return c1, c2p


def width_in_direction(T, F, q, d, eta):
    """Width of S_eta(T) along the tau-odd direction F."""
    s = PISolver(q, d)
    s.set(T, eta)
    return s.support(F, 1)[0] - s.support(F, -1)[0]
