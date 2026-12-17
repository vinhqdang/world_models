"""Fibre-reduced solver for the per-pair interval, certificate and minimax problems (paper_sc, Section 4.5, Algorithm 3).

Exploratory software; NOT part of the frozen protocol PREREG_v4_4.md. genkd.py stays the reference implementation and is
only read here (never modified).

Idea. Every point of the identified set lies on the affine fibre (Gamma_c, N_c) + ker D through a centre, and on that fibre
    Gamma(x) = Gamma_c + sum_k x_k X_k,   N(x) = N_c + sum_k x_k Z_k,   x in R^p0, p0 = dim ker D,
the factual moments are constant, so
  * the risk of any rule is AFFINE in x:   R(L; x) = R_c(L) + zeta(L)^T x,  zeta_k(L) = <Q_L, X_k> + <L^T L, Z_k>;
  * M(a) = U Gamma(x) U^T + N(x) is the same for every x when the executed action a lies in the factual support;
  * the feasible fibre F = {x : S_0 + sum_k x_k B_k >= 0} (B_k = diag(X_k, Z_k), S_0 = diag(Gamma_c, N_c - N_lb)) does not
    depend on the query pair or the rule.
Hence, for every pair (a, a') and every rule L:
  interval      R_c(L) + [-h_F(-zeta), h_F(zeta)]             (support function of ONE fixed p0-dimensional spectrahedron)
  minimax       max_{x in F} f(x),  f(x) = tr V Gamma(x) V^T - ||V Gamma(x) U^T M^{-1/2}||_F^2   (concave quadratic in x)
                L_o = V Gamma(x_o) U^T M^{-1}  (best linear predictor of the least favourable fibre point)
  certificate   a dual matrix Theta >= 0 of the fibre LMI with <Theta, B_k> = -zeta_k gives Y = Q_L + Theta_Gamma = D*_Gamma(lambda)
                and lambda_0 = L^T L + Theta_N; lambda is recovered by the normal equations of the adjoint (Gram operator
                G kron I_d, G a p x p matrix, factored once per model; O(p nbar^2) per pair) and made feasible, to rounding
                error with a relative margin, by the repair of Lemma (exact dual feasibility).
A dual matrix exists when F has a Slater point (S_0 + sum x_k B_k > 0 for some x, e.g. Gamma_c > 0). Without one (point
identification with a singular Gamma_0) the certificate stays valid after the repair but can be loose; the solver flags
this (`slater`, `degenerate`) and then returns the smaller of the fibre certificate and the set-free one.

Three per-pair conic solves for p0 > 1 (interval ends lo and hi, minimax QP): the certificate of a rule reuses the dual of
the hi solve, and the certificate of the minimax rule uses the dual of the minimax QP (envelope theorem: grad f(x_o) =
zeta(L_o), so the QP's LMI multiplier at x_o is a support dual for zeta(L_o)). For p0 = 1 there is no conic solve: with
S_0 > 0, F = [-1/e_max, -1/e_min] where e_min <= e_max are the extreme generalised eigenvalues of the pencil (B_1, S_0), and
an eigenvector v of the active one is a null vector of the boundary LMI with v^T B_1 v = e (S_0-normalised), so the rank-one
dual Theta = t v v^T, t = -zeta / e, is valid whatever the multiplicity of the eigenvalue.

Matrix-free path (`support_mf`, `minimax_mf`). ADMM on the eta = 0 fibre problem written in matrix space,
    max <C, Y>  s.t.  Y in S_0 + ker D,  Y >= 0,
which needs only applications of D, D* (projection onto ker D through the p x p Gram matrix), and eigendecompositions of
order nbar (and d): no n^2 x n^2 system is formed. Every output is a CERTIFIED BRACKET: the lower end is the value at a
feasible fibre point (the ADMM iterate projected onto the fibre and shrunk towards the centre), the upper end is the repaired
dual certificate built from the ADMM multiplier (valid by weak duality whatever the iterate). The iteration stops when the
bracket is within `tol`, or when the residuals are small (eta > 0, where the bracket keeps the gap of Prop. fibre (4)).

Relaxed set. For eta > 0 the statistical set S_eta is not a fibre. The fibre through the centre lies in S_{r_c} with
r_c = ||D(Gamma_c, N_c) - t_hat||_W, so whenever r_c <= eta (reported as `inner_valid`) the fibre values are INNER bounds
(interval inside the S_eta interval, minimax value <= the S_eta minimax value), and the repaired dual point gives a VALID
outer bound
    <lambda, t_hat - D(0, N_fix)> + eta ||lambda||_{W^-1} + tr(L N_fix L^T)  >=  max_{S_eta} R(L),
by weak duality alone, whether or not r_c <= eta. The gap between the two is reported (`gap`). At eta = 0 (exact moments)
the fibre IS the identified set. S_0 is shifted by `shift` (about 1e-14 relative, more if the solver's centre is
infeasible at 1e-9), so the conic path works on F for Gamma_c + shift I: its inner bounds hold up to that shift. The lower
ends of the matrix-free brackets are exact (feasible for the UNSHIFTED S_0, `lower_exact` = True) whenever the certified
Slater margin exceeds the shift: the shrink step then uses Cholesky factors of S_0 + X_int itself. Otherwise (no Slater
point, or a margin below the shift) `lower_exact` is False and the lower ends are for S_0 + shift I; near a degenerate fibre
their error can be of order shift^(1/2).

Scope and cost (REVIEW_r3, R3-1). The SET-UP is not matrix-free: genkd's completability and centre programs are generic
SDPs with an nbar x nbar PSD variable, and genkd.kerD_basis builds the dense symmetric basis of order nbar (nbar(nbar+1)/2
matrices of order nbar) and a full SVD with nbar(nbar+1)/2 columns; the fibre data store p0 = O(nbar^2) matrices of order
nbar. Set-up memory is therefore O(nbar^4) and its time O(nbar^6) (the full SVD and the assembly of the basis);
`setup_memory_bytes` estimates the peak (float64 arrays and the LAPACK workspace of the SVD; solver internals are not
counted). Over the benchmark cells with nbar <= 96 (d <= 32, q <= 4) the largest estimates are 0.7 GB at nbar = 64 and 3.0 GB
at nbar = 96 (d = 32, q = 3, unknown noise). For ILLUSTRATION, the one further cell of the grid, d = 32 and q = 4 (nbar = 128),
is estimated at 6.3-8.5 GB and is excluded by the cap. The benchmark is capped at nbar = 96, and every cell is checked
against SETUP_MEM_BUDGET = 4 GiB before it is built. Only the ITERATIONS of the matrix-free path avoid
systems of order nbar^2: per iteration O(p nbar^2) for the projection onto ker D and O(nbar^3) for eigendecompositions,
memory O(nbar^2) (support_mf) or O(d^2 nbar^2) (minimax_mf, which keeps d^2 matrices of order nbar). minimax_mf has a
per-pair set-up of O(d^2 (p + d) nbar^2) (d^2 adjoint applications projected onto ker D, the d^2 x d^2 matrix A A^*) plus
an eigendecomposition of order d^2; neither matrix-free routine reads the stored basis of ker D.
"""
import numpy as np
import cvxpy as cp
import scipy.linalg as sla

import genkd as GK

EPS = np.finfo(float).eps


def _sym(A):
    return (A + A.T) / 2


def _blockdiag(A, B):
    if B is None:
        return A
    n, d = A.shape[0], B.shape[0]
    out = np.zeros((n + d, n + d))
    out[:n, :n], out[n:, n:] = A, B
    return out


def _psd_inv_sqrt(A, floor=1e-12):
    w, V = np.linalg.eigh(_sym(A))
    w = np.maximum(w, floor * max(w.max(), 1.0))
    return (V / np.sqrt(w)) @ V.T


def _symexpr(S):
    return (S + S.T) / 2


SETUP_MEM_BUDGET = 4 * 1024 ** 3      # bytes; the benchmark runs only cells whose set-up estimate is below this.
                                      # Worst counted cell at nbar = 96 is 2.75 GiB; the remainder is the allowance for
                                      # uncounted solver internals (generic completability/centre SDPs). REVIEW_r4 N5.


def _svd_bytes(R, C):
    """Peak bytes of numpy.linalg.svd(A, full_matrices=True) for an R x C float64 matrix A (REVIEW_r4, N5): the copy of A
    made for LAPACK (R C), the outputs U (R^2) and Vt (C^2) counted twice (an empirical fit; numpy's Fortran-order buffers
    are one plausible cause) and LAPACK's dgesdd workspace, taken from the library's own workspace query. Fitted to the peak RSS of
    numpy's SVD on this machine: 25 MB at (R, C) = (768, 528) and 148 MB at (2048, 1275); this gives 24 and 153 MB."""
    lwork = float(sla.lapack.dgesdd_lwork(R, C, compute_uv=1, full_matrices=1)[0])
    return 8 * (R * C + 2 * (R * R + C * C)) + 8 * lwork


def setup_memory_bytes(nbar, d, p, unknown=False):
    """Estimated peak memory (bytes, float64 arrays only) of the set-up of FibreSDP for nbar = q d, outcome dimension d and
    p products. Two stages, the larger counts:
      basis stage (genkd.kerD_basis): the symmetric basis of order nbar (N = nbar(nbar+1)/2 matrices of nbar^2 entries; plus
        d(d+1)/2 matrices of d^2 entries under unknown noise), the list of columns of the matrix of D and its stacked copy
        (2 R C, R = p d^2 rows, C = N (+ d(d+1)/2 under unknown noise) columns), and the full SVD (_svd_bytes: the copy of A,
        U, Vt, LAPACK workspace); the p0 basis pairs being assembled are added conservatively;
      fibre stage (FibreSDP.__init__): the basis pairs, the LMI matrices B_k and their stacked copy Bmat (2 p0 m^2, m = nbar
        or nbar + d).
    p0 = C - p d(d+1)/2 (D onto Sym(d)^p, which holds for the designs used here). CVXPY/Clarabel internals of the generic
    completability and centre programs and Python overhead are NOT counted. Conservative in the one check made: the RSS
    increase of kerD_basis at nbar = 64, d = 16, q = 4 was 272 MB against 394 MB estimated (REVIEW_r4 N5)."""
    N = nbar * (nbar + 1) // 2
    Nd = d * (d + 1) // 2
    C = N + (Nd if unknown else 0)
    R = p * d * d
    p0 = max(C - p * Nd, 0)
    m = nbar + (d if unknown else 0)
    pair = nbar * nbar + d * d
    stage1 = 8 * (N * nbar * nbar + (Nd * d * d if unknown else 0) + 2 * R * C) + _svd_bytes(R, C)
    basis = stage1 + 8 * p0 * pair
    fibre = 8 * (p0 * pair + 2 * p0 * m * m)
    return max(basis, fibre)


class FibreSDP:
    """Fibre-reduced per-pair solver on top of a GenKD model on which set() has been called.

    phi_support: (S, q) sample of the factual action support (the one used to build the GenKD model); it gives the
    action-law moments E_pi[h_l] and Phi = E_pi[phi phi^T] kron I_d used by the repair.
    """

    def __init__(self, gk, phi_support, centre=None, ker=None, slater_tol=1e-9):
        if gk.t_hat is None:
            raise ValueError("call gk.set(t_hat, eta_n) first")
        self.gk = gk
        self.d, self.n, self.r, self.q = gk.d, gk.n, gk.r, gk.q
        self.unknown = gk.noise == "unknown"
        self.Gc, self.Nc = centre if centre is not None else gk.centre()
        self.Gc, self.Nc = _sym(np.asarray(self.Gc, float)), _sym(np.asarray(self.Nc, float))
        self.ker = gk.kerD_basis() if ker is None else ker
        self.p0 = len(self.ker)
        # ---- vectorised D, D* and the Gram operator of the adjoint (G kron I_d; G is p x p)
        self.c = np.asarray(gk.c, float)                                     # (p, q, q)
        G = np.einsum("ljk,mjk->lm", self.c, self.c)
        if self.unknown:
            G[0, 0] += 1.0
        self.Gram_inv = np.linalg.inv(G)
        # ---- fixed LMI data: S0 + sum_k x_k B_k >= 0 (block diagonal: Gamma, and N - N_lb without A2)
        self.S0 = _blockdiag(self.Gc, self.Nc - gk.Nfix if self.unknown else None)
        self.B = [_blockdiag(X, Z if self.unknown else None) for X, Z in self.ker]
        self.Bmat = np.stack([Bk.ravel() for Bk in self.B], 1) if self.p0 else np.zeros((len(self.S0) ** 2, 0))
        lmin0 = float(np.linalg.eigvalsh(self.S0).min())
        scale0 = 1.0 + np.abs(self.S0).max()
        self.lmin0 = lmin0
        self.slater_tol = slater_tol * scale0
        self.shift = max(0.0, -lmin0) * (1 + 1e-6) + 1e-14 * scale0          # solver centres can be infeasible at 1e-9
        for _ in range(8):                               # S0s must admit a Cholesky factor (pencil and shrink step)
            self.S0s = self.S0 + self.shift * np.eye(len(self.S0))
            try:
                self._Rinv = [np.linalg.inv(np.linalg.cholesky(_sym(blk))) for blk in self._blocks(self.S0s)]
                break
            except np.linalg.LinAlgError:
                self.shift *= 100
        else:
            raise RuntimeError("could not make the fibre LMI constant positive definite")
        # ---- distance of the fibre from t_hat (inner bounds are for S_eta only if r_c <= eta)
        tp = gk.t_hat.copy(); tp[0] = tp[0] - gk.Nfix
        self.tp = tp
        self.r_c = gk.wnorm(gk.D(self.Gc, self.Nc - gk.Nfix) - tp)
        self.eta = float(gk.eta_val)
        self.inner_valid = bool(self.r_c <= self.eta * (1 + 1e-9) + 1e-12)
        # ---- action-law moments for the repair (Lemma: exact dual feasibility)
        H = gk.h_of(phi_support)
        self.Eh = H.mean(0)
        P = np.asarray(phi_support, float)
        self.Phi = np.kron(P.T @ P / len(P), np.eye(self.d))
        self.Phi_ih = _psd_inv_sqrt(self.Phi)
        # ---- the fibre F for p0 = 1: generalised eigenvalues of the pencil (B_1, S0s)
        self._cache = {}
        if self.p0 == 1:
            e, Vv = sla.eigh(_sym(self.B[0]), _sym(self.S0s))                 # B v = e S0s v, v^T S0s v = 1
            if e[0] >= 0 or e[-1] <= 0:
                raise RuntimeError("fibre is unbounded (Phi not positive definite?)")
            self.e_min, self.e_max = float(e[0]), float(e[-1])
            self.v_min, self.v_max = Vv[:, 0], Vv[:, -1]
            self.x_lo, self.x_hi = -1.0 / self.e_max, -1.0 / self.e_min
        # ---- Slater check with a certified margin: a fibre point X_int with lambda_min(S0s + X_int) = slater_margin
        self.X_int, self.slater_margin = self._interior()
        self.slater = bool(self.slater_margin > self.slater_tol)
        # ---- reference factors for the shrink step of the matrix-free lower ends. If the Slater margin exceeds the shift,
        # X_int is strictly feasible for the UNSHIFTED S0 and the factors are taken at S0 + X_int: every point returned by
        # _shrink is then feasible for the true fibre (lower_exact). Otherwise the factors are at S0s (+ X_int) and the
        # lower ends hold for S0 + shift I only.
        self.lower_exact = False
        if self.slater:
            self.margin_true = min(float(np.linalg.eigvalsh(_sym(b))[0]) for b in self._blocks(self.S0 + self.X_int))
            if self.margin_true > self.slater_tol:
                try:
                    self._Rref = [np.linalg.inv(np.linalg.cholesky(_sym(blk))) for blk in self._blocks(self.S0 + self.X_int)]
                    self.lower_exact = True
                except np.linalg.LinAlgError:
                    pass
            if not self.lower_exact:
                self._Rref = [np.linalg.inv(np.linalg.cholesky(_sym(blk))) for blk in self._blocks(self.S0s + self.X_int)]
        else:
            self.X_int = np.zeros_like(self.S0s)
            self.margin_true = self.lmin0
            self._Rref = self._Rinv

    @property
    def kappa(self):            # backward-compatible name (kappa in r1 of the code); the paper calls it p_0
        return self.p0

    # ------------------------------------------------------------------------------------------- linear algebra of D
    def Dg(self, X):
        q, d = self.q, self.d
        return np.einsum("ljk,jakb->lab", self.c, X.reshape(q, d, q, d))

    def Dstar(self, lam):
        q, d = self.q, self.d
        return np.einsum("ljk,lab->jakb", self.c, np.asarray(lam)).reshape(q * d, q * d)

    def _Djoint(self, X, Z):
        out = self.Dg(X)
        if self.unknown and Z is not None:
            out[0] = out[0] + Z
        return out

    def _gram_solve(self, t):
        return np.einsum("lm,mab->lab", self.Gram_inv, t)

    def _lam_from(self, Y, lam0_target):
        """Least-squares lambda: argmin ||D*_Gamma lam - Y||^2 (+ ||lam_0 - lam0_target||^2 without A2)."""
        lam = self._gram_solve(self._Djoint(_sym(Y), None if lam0_target is None else _sym(lam0_target)))
        return [_sym(lam[l]) for l in range(self.r)]

    def proj_ker(self, X, Z=None):
        """Orthogonal projection (joint Frobenius) of (X, Z) onto ker D."""
        mu = self._gram_solve(self._Djoint(X, Z))
        Xp = X - self.Dstar(mu)
        Zp = (Z - mu[0]) if (self.unknown and Z is not None) else Z
        return Xp, Zp

    def _blocks(self, S):
        n = self.n
        return [S[:n, :n], S[n:, n:]] if self.unknown else [S]

    # ------------------------------------------------------------------------------------------- fibre geometry
    def _lmin(self, x):
        S = self.S0s + sum(xk * Bk for xk, Bk in zip(np.atleast_1d(x), self.B))
        return float(np.linalg.eigvalsh(S).min())

    def _support_prob(self):
        if "sup" not in self._cache:
            x = cp.Variable(self.p0)
            g = cp.Parameter(self.p0)
            m = len(self.S0s)
            Bm = np.stack([Bk.ravel(order="F") for Bk in self.B], 1)
            S = self.S0s + cp.reshape(Bm @ x, (m, m), order="F")
            con = _symexpr(S) >> 0
            self._cache["sup"] = dict(x=x, g=g, con=con, prob=cp.Problem(cp.Maximize(g @ x), [con]))
        return self._cache["sup"]

    def dual_residual(self, Theta, g):
        """max_k |<Theta, B_k> + g_k| / (1 + ||g||): zero for an exact support dual."""
        if self.p0 == 0:
            return 0.0
        return float(np.abs(self.Bmat.T @ Theta.ravel() + g).max() / (1.0 + np.linalg.norm(g)))

    def support(self, g):
        """h_F(g) = max_{x in F} g^T x. Returns (value, x, Theta) with Theta >= 0 the dual matrix of the LMI
        (<Theta, B_k> = -g_k when it exists)."""
        g = np.asarray(g, float)
        if self.p0 == 0 or not np.any(g):
            return 0.0, np.zeros(self.p0), np.zeros_like(self.S0s)
        if self.p0 == 1:
            if g[0] > 0:
                xs, v, e = self.x_hi, self.v_min, self.e_min
            else:
                xs, v, e = self.x_lo, self.v_max, self.e_max
            t = -g[0] / e                                     # > 0: e_min < 0 at x_hi, e_max > 0 at x_lo
            return float(g[0] * xs), np.array([xs]), t * np.outer(v, v)
        p = self._support_prob()
        p["g"].value = g
        val = GK._solve(p["prob"])
        Theta = p["con"].dual_value
        Theta = np.zeros_like(self.S0s) if Theta is None else _sym(np.asarray(Theta, float))
        return float(val), np.asarray(p["x"].value, float), Theta

    # ------------------------------------------------------------------------------------------- per-rule quantities
    def g_of(self, L, u, v):
        """zeta(L) (called g(L) in r1 of the code), Q_L and L^T L."""
        Q = self.gk.Q_of(L, u, v, self.d)
        W = L.T @ L
        return np.array([np.sum(Q * X) + (np.sum(W * Z) if self.unknown else 0.0) for X, Z in self.ker]), Q, W

    def risk_c(self, L, u, v):
        return self.gk.risk(L, self.Gc, self.Nc, u, v)

    def interval(self, L, u, v):
        """[lo, hi] of R(L) over the fibre F (= the identified set when eta = 0)."""
        g, _, _ = self.g_of(L, u, v)
        Rc = self.risk_c(L, u, v)
        return Rc - self.support(-g)[0], Rc + self.support(g)[0]

    # ------------------------------------------------------------------------------------------- certificates
    def _repair(self, lam, CG, CN):
        """Lemma (exact dual feasibility) for a general objective <CG, Gamma> + <CN, N>: lambda_l += gamma E_pi[h_l] I, so
        D*_Gamma(lambda) += gamma Phi and lambda_0 += gamma I. A margin of order m eps ||.|| covers the rounding error of
        the eigenvalue computation (feasible to rounding error, with a relative margin)."""
        S = self.Phi_ih @ (self.Dstar(lam) - CG) @ self.Phi_ih
        w = np.linalg.eigvalsh(_sym(S))
        gam = max(0.0, -float(w[0]))
        marg = 32 * EPS * len(w) * max(1.0, float(np.abs(w).max()))
        if self.unknown:
            w0 = np.linalg.eigvalsh(_sym(lam[0] - CN))
            gam = max(gam, -float(w0[0]))
            marg = max(marg, 32 * EPS * len(w0) * max(1.0, float(np.abs(w0).max())))
        gam = gam * (1 + 1e-12) + marg
        return [lam[l] + gam * self.Eh[l] * np.eye(self.d) for l in range(self.r)], gam

    def repair(self, lam, L, u, v):
        return self._repair(lam, self.gk.Q_of(L, u, v, self.d), L.T @ L)

    def _value(self, lam, CN_fix):
        gk = self.gk
        lin = sum(float(np.sum(lam[l] * self.tp[l])) for l in range(self.r))
        nrm = float(np.sqrt(sum(np.sum(lam[l] ** 2) / gk.w[l] for l in range(self.r))))
        return lin + self.eta * nrm + CN_fix

    def cert_value(self, lam, L):
        return self._value(lam, float(np.trace(L @ self.gk.Nfix @ L.T)))

    def dual_bound(self, CG, CN, Theta):
        """Valid upper bound on max_{S_eta} <CG, Gamma> + <CN, N> from any symmetric Theta (least squares + repair)."""
        n = self.n
        Y = CG + Theta[:n, :n]
        lam0_t = CN + Theta[n:, n:] if self.unknown else None
        lam, gam = self._repair(self._lam_from(Y, lam0_t), CG, CN)
        return self._value(lam, float(np.sum(CN * self.gk.Nfix))), lam, gam

    def _cert_from_dual(self, L, u, v, Theta, g, h):
        Q, W = self.gk.Q_of(L, u, v, self.d), L.T @ L
        val, lam, gam = self.dual_bound(Q, W, Theta)
        hi_f = self.risk_c(L, u, v) + h
        res = self.dual_residual(Theta, g)
        info = dict(hi_fibre=hi_f, repair=gam, dual_res=res, slater=self.slater, inner_valid=self.inner_valid,
                    degenerate=bool((not self.slater) or res > 1e-6), source="fibre")
        if info["degenerate"]:                       # no (accurate) support dual: fall back to the set-free point if better
            nv, nlam = self.naive_certificate(L, u, v)
            if nv < val:
                val, lam, info["source"] = nv, nlam, "set-free"
        info["gap"] = val - hi_f
        return val, lam, info

    def certificate(self, L, u, v):
        """Dual point from the fibre support problem, repaired; its value is a valid upper bound on max_{S_eta} R(L).
        Returns (value, lam, info) with info = dict(hi_fibre, gap, repair, dual_res, slater, inner_valid, degenerate)."""
        g, _, _ = self.g_of(L, u, v)
        h, _, Theta = self.support(g)
        return self._cert_from_dual(L, u, v, Theta, g, h)

    def interval_cert(self, L, u, v):
        """Interval and certificate with two support solves (the certificate reuses the dual of the hi solve)."""
        g, _, _ = self.g_of(L, u, v)
        Rc = self.risk_c(L, u, v)
        h_lo = self.support(-g)[0]
        h_hi, _, Theta = self.support(g)
        cv, lam, info = self._cert_from_dual(L, u, v, Theta, g, h_hi)
        return Rc - h_lo, Rc + h_hi, cv, lam, info

    def naive_certificate(self, L, u, v):
        """Baseline that ignores the identified set: lambda_l = gamma E_pi[h_l] I with the smallest gamma that is feasible."""
        lam0 = [np.zeros((self.d, self.d)) for _ in range(self.r)]
        lam, _ = self.repair(lam0, L, u, v)
        return self.cert_value(lam, L), lam

    # ------------------------------------------------------------------------------------------- minimax
    def _drift_mf(self, U):
        """Matrix-free check that X -> U X U^T + Z vanishes on ker D: max over the d(d+1)/2 unit symmetric E of the norm of
        the projection of the adjoint (U^T E U, E) onto ker D (zero iff M(a) is constant on the fibre). O(d^2 p nbar^2)."""
        d = self.d
        out = 0.0
        for i in range(d):
            for j in range(i, d):
                E = np.zeros((d, d)); E[i, j] = E[j, i] = 1.0 if i == j else 1 / np.sqrt(2)
                X, Z = self.proj_ker(_sym(U.T @ E @ U), E if self.unknown else None)
                out = max(out, float(np.sqrt(np.sum(X ** 2) + (np.sum(Z ** 2) if self.unknown else 0.0))))
        return out

    def _mm_data(self, u, v, basis=True):
        """Pair data of the minimax program. basis=False (matrix-free path): the stored basis of ker D is not read; Ks and c
        are None and the drift check is matrix-free."""
        d = self.d
        U, V = GK.UV(u, d), GK.UV(v, d)
        M = _sym(U @ self.Gc @ U.T + self.Nc)
        Mih = _psd_inv_sqrt(M)
        K0 = V @ self.Gc @ U.T @ Mih
        c0 = float(np.trace(V @ self.Gc @ V.T))
        if basis:
            Ks = [V @ X @ U.T @ Mih for X, _ in self.ker]
            c = np.array([np.trace(V @ X @ V.T) for X, _ in self.ker])
            drift = max([np.abs(U @ X @ U.T + (Z if self.unknown else 0)).max() for X, Z in self.ker] + [0.0])
        else:
            Ks, c = None, None
            drift = self._drift_mf(U)
        if drift > 1e-6 * (1 + np.abs(M).max()):
            raise ValueError("M(a) is not constant on the fibre: the executed action is outside the factual support")
        return U, V, M, Mih, K0, Ks, c0, c, drift

    def _mm_prob(self):
        if "mm" not in self._cache:
            k, d = self.p0, self.d
            x = cp.Variable(k)
            c = cp.Parameter(k)
            A = cp.Parameter((d * d, k))
            a0 = cp.Parameter(d * d)
            m = len(self.S0s)
            Bm = np.stack([Bk.ravel(order="F") for Bk in self.B], 1)
            S = self.S0s + cp.reshape(Bm @ x, (m, m), order="F")
            con = _symexpr(S) >> 0
            prob = cp.Problem(cp.Maximize(c @ x - cp.sum_squares(A @ x + a0)), [con])
            self._cache["mm"] = dict(x=x, c=c, A=A, a0=a0, con=con, prob=prob)
        return self._cache["mm"]

    def minimax(self, u, v):
        """Minimax rule over the fibre. Returns (L_o, value_fibre, info) with info = dict(x, cert, gap, drift, ...).
        value_fibre <= min_L max_{S_eta} R <= cert (the first inequality when inner_valid). One conic solve for p0 > 1."""
        U, V, M, Mih, K0, Ks, c0, c, drift = self._mm_data(u, v)
        a0 = K0.ravel()
        A = np.stack([Kk.ravel() for Kk in Ks], 1) if self.p0 else np.zeros((self.d ** 2, 0))
        Theta = None
        if self.p0 == 0:
            x = np.zeros(0)
        elif self.p0 == 1:
            aa = float(A[:, 0] @ A[:, 0]); bb = float(A[:, 0] @ a0)
            if aa > 1e-300:
                xs = (c[0] - 2 * bb) / (2 * aa)
            else:
                xs = self.x_hi if c[0] - 2 * bb > 0 else self.x_lo
            x = np.array([min(max(xs, self.x_lo), self.x_hi)])
        else:
            p = self._mm_prob()
            p["c"].value, p["A"].value, p["a0"].value = c, A, a0
            GK._solve(p["prob"])
            x = np.asarray(p["x"].value, float)
            Th = p["con"].dual_value
            Theta = np.zeros_like(self.S0s) if Th is None else _sym(np.asarray(Th, float))
        Kx = K0 + sum(xk * Kk for xk, Kk in zip(x, Ks))           # = V Gamma(x) U^T M^{-1/2}
        val = c0 + float(c @ x) - float(np.sum(Kx ** 2))
        Lo = Kx @ Mih                                               # V Gamma(x) U^T M^{-1}
        g, _, _ = self.g_of(Lo, u, v)
        if Theta is None:                                           # p0 <= 1: closed-form support dual for zeta(L_o)
            h, _, Theta = self.support(g)
        else:                                                       # envelope theorem: Theta is a support dual at x
            h = float(g @ x)
        cv, _, ci = self._cert_from_dual(Lo, u, v, Theta, g, h)
        return Lo, val, dict(x=x, cert=cv, gap=cv - val, drift=drift, hi_fibre=ci["hi_fibre"], dual_res=ci["dual_res"],
                             degenerate=ci["degenerate"])

    # ------------------------------------------------------------------------------------------- Slater point
    def _lmin_full(self, Xb):
        return min(float(np.linalg.eigvalsh(_sym(b))[0]) for b in self._blocks(self.S0s + Xb))

    def _interior(self, iters=600):
        """A fibre point with S0s + X_int > 0 and its exact margin lambda_min (the Slater check of Prop. fibre (3)).
        p0 = 1: golden-section search of the concave x -> lambda_min(S0s + x B_1) on [x_lo, x_hi]. p0 > 1: matrix-free
        ADMM for max t s.t. Y in S0s + ker D, Y - t I >= 0; the margin returned is recomputed exactly at the best iterate."""
        Zero = np.zeros_like(self.S0s)
        if self.p0 == 0:
            return Zero, self._lmin_full(Zero)
        if self.p0 == 1:
            a, b = self.x_lo, self.x_hi
            gr = (np.sqrt(5) - 1) / 2
            for _ in range(80):
                c1, c2 = b - gr * (b - a), a + gr * (b - a)
                if self._lmin(c1) < self._lmin(c2):
                    a = c1
                else:
                    b = c2
            x = (a + b) / 2
            return x * self.B[0], self._lmin(x)
        S0 = self.S0s
        Id = np.eye(len(S0))
        PI = self._pk_full(Id)
        bvec = PI - Id
        bb = float(np.sum(bvec * bvec))
        V, Uu = S0.copy(), np.zeros_like(S0)
        best = (Zero, self._lmin_full(Zero))
        rho = 1.0
        for it in range(1, iters + 1):
            W = V - Uu
            a = S0 + self._pk_full(W - S0) - W
            t = (1.0 / rho - float(np.sum(a * bvec))) / bb
            X = self._pk_full(W - S0 + t * Id)
            Ylin = S0 + X - t * Id
            V, Uu = self._psd_parts(Ylin + Uu)
            if it % 20 == 0:
                lm = self._lmin_full(X)
                if lm > best[1]:
                    best = (X, lm)
        return best

    # ------------------------------------------------------------------------------------------- matrix-free path (ADMM)
    def _shrink(self, Xb):
        """Largest t in [0, 1] with S_ref + X_int + t (Xb - X_int) >= 0, blockwise, from the Cholesky factors at the Slater
        point X_int (or at the centre if none was found). S_ref = S0 (unshifted) when lower_exact, else S0s."""
        t = 1.0
        for Ri, Xi in zip(self._Rref, self._blocks(Xb - self.X_int)):
            mu = float(np.linalg.eigvalsh(_sym(Ri @ Xi @ Ri.T))[0])
            if mu < 0:
                t = min(t, -1.0 / mu)
        return max(0.0, t * (1 - 1e-12))

    def _pk_full(self, Xfull):
        n = self.n
        if self.unknown:
            X, Z = self.proj_ker(_sym(Xfull[:n, :n]), _sym(Xfull[n:, n:]))
            return _blockdiag(X, Z)
        return self.proj_ker(_sym(Xfull))[0]

    def _psd_parts(self, S):
        """(positive part, negative part) of the block-diagonal symmetric S, blockwise."""
        pos, neg = [], []
        for blk in self._blocks(S):
            w, Q = np.linalg.eigh(_sym(blk))
            pos.append((Q * np.maximum(w, 0)) @ Q.T)
            neg.append((Q * np.minimum(w, 0)) @ Q.T)
        if self.unknown:
            return _blockdiag(*pos), _blockdiag(*neg)
        return pos[0], neg[0]

    def _admm(self, ystep, bracket, rho, tol, max_iter, check_every, tol_res):
        """Scaled ADMM for max f(Y) s.t. Y in S0s + ker D, Y = V >= 0. ystep(W, rho) returns the Y-update for
        W = V - U; bracket(Y, V, Theta) returns (lower, upper, extra). Returns the best bracket found."""
        S0 = self.S0s
        V = S0.copy()
        Uu = np.zeros_like(S0)
        best = None
        it = 0
        nrm0 = 1.0 + np.linalg.norm(S0)
        for it in range(1, max_iter + 1):
            Y = ystep(V - Uu, rho)
            Vp = V
            V, neg = self._psd_parts(Y + Uu)
            Uu = neg                                            # = Y + U - V  (<= 0)
            rp = np.linalg.norm(Y - V) / nrm0
            rd = rho * np.linalg.norm(V - Vp) / nrm0
            if it % check_every == 0 or it == max_iter:
                lo, up, extra = bracket(Y, V, -rho * Uu)
                if best is None or up - lo < best[1] - best[0]:
                    best = (lo, up, extra, it)
                if best[1] - best[0] <= tol * (1 + abs(best[1])) or (rp < tol_res and rd < tol_res):
                    break
            if it % 10 == 0:                                    # residual balancing
                if rp > 10 * rd:
                    rho *= 2; Uu = Uu / 2
                elif rd > 10 * rp:
                    rho /= 2; Uu = Uu * 2
        return best[0], best[1], best[2], it, best[3]

    def support_mf(self, CG, CN=None, tol=1e-6, max_iter=20000, check_every=25, tol_res=1e-9):
        """Matrix-free certified bracket for max_{S_c} <CG, Gamma> + <CN, N> (the fibre problem; = max over S at eta = 0).
        Returns (lower, upper, info): lower is attained at the fibre point info["X"] (offset from the centre), feasible for
        the unshifted S_0 when info["lower_exact"] (else for S_0 + shift I); it bounds max over S_eta from below only when
        inner_valid (r_c <= eta). upper is the repaired dual certificate, valid for S_eta whatever the multiplier.
        info = dict(iters, gap, X, lam, lower_exact)."""
        CG = _sym(np.asarray(CG, float))
        CN = np.zeros((self.d, self.d)) if CN is None else _sym(np.asarray(CN, float))
        C = _blockdiag(CG, CN if self.unknown else None)
        const = float(np.sum(CG * self.Gc) + np.sum(CN * self.Nc))
        S0 = self.S0s
        if self.p0 == 0:
            up, lam, _ = self.dual_bound(CG, CN, np.zeros_like(S0))
            return const, up, dict(iters=0, gap=up - const, lam=lam, X=np.zeros_like(S0), lower_exact=self.lmin0 >= 0)
        rho0 = max(np.linalg.norm(C), 1e-12) / max(np.linalg.norm(S0), 1e-12)

        def ystep(W, rho):
            return S0 + self._pk_full(W + C / rho - S0)

        Xr = self.X_int
        sr = float(np.sum(C * Xr))

        def bracket(Y, V, Theta):
            X = self._pk_full(V - S0)
            t = self._shrink(X)
            Xf = Xr + t * (X - Xr)                                # feasible fibre point
            s = float(np.sum(C * Xf))
            if sr > s:
                Xf, s = Xr, sr
            up, lam, _ = self.dual_bound(CG, CN, Theta)
            return const + s, up, dict(X=Xf, lam=lam)
        lo, up, ex, it, it_best = self._admm(ystep, bracket, rho0, tol, max_iter, check_every, tol_res)
        return lo, up, dict(iters=it, gap=up - lo, X=ex["X"], lam=ex["lam"], lower_exact=self.lower_exact)

    def interval_mf(self, L, u, v, **kw):
        """Certified brackets for both ends of the fibre interval of R(L), matrix-free.
        Returns dict(lo=(inner, outer), hi=(inner, outer), cert, iters): lo_outer <= min R <= lo_inner and
        hi_inner <= max R <= hi_outer = cert (for S_eta; the inner ends for the fibre, i.e. for S_eta when inner_valid)."""
        Q, W = self.gk.Q_of(L, u, v, self.d), L.T @ L
        h_in, h_out, ih = self.support_mf(Q, W, **kw)
        m_in, m_out, il = self.support_mf(-Q, -W, **kw)
        return dict(lo=(-m_in, -m_out), hi=(h_in, h_out), cert=h_out, lam=ih["lam"], iters=ih["iters"] + il["iters"],
                    X_lo=il["X"], X_hi=ih["X"], lower_exact=ih["lower_exact"] and il["lower_exact"])

    def minimax_mf(self, u, v, tol=1e-6, max_iter=20000, check_every=25, tol_res=1e-9):
        """Matrix-free minimax over the fibre with a certified bracket: lower = f at a feasible fibre point (<= the fibre
        minimax value), upper = repaired certificate of the returned rule L (>= max_{S_eta} R(L) >= the S_eta minimax
        value; the lower end bounds the S_eta minimax value only when inner_valid). The Y-step is a quadratic over ker D
        solved by the Woodbury identity with a d^2 x d^2 matrix per pair; forming it costs O(d^2 (p + d) nbar^2) per pair
        plus an eigendecomposition of order d^2. The stored basis of ker D is not read. The upper end is the smaller of the
        repaired certificate of the multiplier and the set-free certificate (both valid).
        Returns (L, lower, info) with info = dict(cert=upper, gap, iters, X, lower_exact)."""
        U, V, M, Mih, K0, _, c0, _, drift = self._mm_data(u, v, basis=False)
        n, d = self.n, self.d
        S0 = self.S0s
        VtV = V.T @ V
        Clin = _blockdiag(VtV, np.zeros((d, d)) if self.unknown else None)
        const_c = float(np.sum(VtV * self.Gc))

        def Aop(Xf):                                            # X (block diag) -> V X_Gamma U^T M^{-1/2}
            return V @ Xf[:n, :n] @ U.T @ Mih

        def Aadj(E):                                            # adjoint, projected onto ker D
            Xg = _sym(V.T @ E @ Mih @ U)
            return self._pk_full(_blockdiag(Xg, np.zeros((d, d)) if self.unknown else None))
        if self.p0 == 0:
            Lo = K0 @ Mih
            val = c0 - float(np.sum(K0 ** 2))
            g, _, _ = self.g_of(Lo, u, v)
            cv, _, _ = self._cert_from_dual(Lo, u, v, np.zeros_like(S0), g, 0.0)
            return Lo, val, dict(cert=cv, gap=cv - val, iters=0, X=np.zeros_like(S0), lower_exact=self.lmin0 >= 0)
        basis = []
        for i in range(d * d):
            E = np.zeros(d * d); E[i] = 1.0
            basis.append(Aadj(E.reshape(d, d)))
        AAt = np.stack([Aop(Bj).ravel() for Bj in basis], 1)
        lamA, QA = np.linalg.eigh(_sym(AAt))
        lamA = np.maximum(lamA, 0)
        PC = self._pk_full(Clin)
        AK0 = Aadj(K0)

        def apply_inv(b, rho):                                  # (rho I + 2 A*A)^{-1} b on ker D (Woodbury)
            Ab = Aop(b).ravel()
            y = QA @ ((QA.T @ Ab) / (rho + 2 * lamA))
            corr = sum(y[i] * basis[i] for i in range(d * d))
            return (b - 2 * corr) / rho

        def ystep(W, rho):
            b = PC - 2 * AK0 + rho * self._pk_full(W - S0)
            return S0 + apply_inv(b, rho)

        def f_of(X):
            Kx = K0 + Aop(X)
            return c0 + float(np.sum(Clin * X)) - float(np.sum(Kx ** 2)), Kx

        Xr = self.X_int

        def bracket(Y, Vv, Theta):
            X = self._pk_full(Vv - S0)
            tmax = self._shrink(X)
            Dx = X - Xr                                         # f(Xr + t Dx) is a concave quadratic in t
            Kr = K0 + Aop(Xr)
            a1 = float(np.sum(Clin * Dx)) - 2 * float(np.sum(Kr * Aop(Dx)))
            a2 = float(np.sum(Aop(Dx) ** 2))
            ts = min(max(a1 / (2 * a2), 0.0), tmax) if a2 > 1e-300 else (tmax if a1 > 0 else 0.0)
            Xf = Xr + ts * Dx
            lo = f_of(Xf)[0]
            lr = f_of(Xr)[0]
            if lr > lo:
                Xf, lo = Xr, lr
            Kx = f_of(Y - S0)[1]                                # rule from the current (affine) iterate
            Lr = Kx @ Mih
            Q, Wl = self.gk.Q_of(Lr, u, v, d), Lr.T @ Lr
            up = self.dual_bound(Q, Wl, Theta)[0]               # valid whatever Theta (repair, weak duality)
            up = min(up, self.naive_certificate(Lr, u, v)[0])
            return lo, up, dict(L=Lr, X=Xf)
        rho0 = max(np.linalg.norm(Clin) + np.linalg.norm(K0) ** 2, 1e-12) / max(np.linalg.norm(S0), 1e-12)
        lo, up, ex, it, _ = self._admm(ystep, bracket, rho0, tol, max_iter, check_every, tol_res)
        return ex["L"], lo, dict(cert=up, gap=up - lo, iters=it, const=const_c, X=ex["X"], lower_exact=self.lower_exact)

    # ------------------------------------------------------------------------------------------- batch
    def solve_pairs(self, pairs, rule=None):
        """Batch over query pairs: for each (u, v) the minimax rule over the fibre, its certificate, and the interval and
        certificate of `rule(u, v)` (a callable returning a d x d matrix) if given. The fibre, the LMI data, the Gram
        operator of D* and the compiled conic problems are shared by all pairs. Conic solves per pair for p0 > 1: three
        with a rule (lo, hi, minimax), one without; none for p0 <= 1."""
        out = []
        for u, v in pairs:
            Lo, val, info = self.minimax(u, v)
            rec = dict(L_minimax=Lo, v_fibre=val, cert_minimax=info["cert"], gap_minimax=info["gap"])
            if rule is not None:
                L = rule(u, v)
                lo, hi, cv, _, ci = self.interval_cert(L, u, v)
                rec.update(L=L, lo=lo, hi=hi, cert=cv, gap=ci["gap"])
            out.append(rec)
        return out
