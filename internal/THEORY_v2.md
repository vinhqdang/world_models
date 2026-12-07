# THEORY v2: counterfactual prediction under a partially identified cross-kernel

Design document for the rewrite of `paper_cf` (target: Machine Learning, Springer). It replaces Section 3 of the
current paper as the theoretical core. Statements are given with proofs or detailed proof sketches. Every numbered
claim carries a tag: **[V]** verified numerically by the scripts listed in Section 10, **[P]** proved here and not
separately checked, **[C]** classical (cite, do not claim), **[O]** open or only observed numerically.

Scratch scripts (throwaway, not in the repository):
`/tmp/claude-0/-home-user-world-models/7a8731cc-5f08-5928-a11b-35b52e0811dc/scratchpad/{pi,v1,v2,v3,v4,v5,v6,v6b,v7,v8,v8c,v9}.py`.
They should be re-implemented cleanly (Section 9); do not rely on the scratch directory surviving.

---

## 0. Summary of what is new, what is classical, and what turned out false

| item | status |
|---|---|
| The identified set is the fibre of the partial transpose: `S = {Gamma >= 0 : (Gamma + Gamma^tau)/2 = Gamma_S}` (a spectrahedron), with explicit gauge, a contraction form for `p = 1`, and a checkable certificate of point identification | new (Thm 1, Props 1-3) |
| The symmetric part of the cross-kernel `K(a',a)` is point-identified and the skew part ranges over a convex set `D(a',a)`; the risk of a linear rule depends on the unidentified part only through `<skew L, D>` | new (Thm 2) |
| The risk of every symmetric rule (residual reuse, blind rule, the best symmetric rule `L_sym`) is point-identified; sharp identified interval for every other linear rule as an SDP with an exact dual "certificate" form | new (Thm 2, Thm 3) |
| Minimax rule: BLUP at the kernel `K_s + Proj_D(D*)`; minimax risk `= R(L_sym) - dist_M(D*, D)^2`; dichotomy symmetric rule / boundary BLUP; exact conditions for reuse and for the blind rule | new in this form (Thm 4); the abstract saddle point is classical robust linear estimation [C] |
| Minimax regret = squared Chebyshev radius of `D(a',a)`; lower bound `diam^2/4` for every measurable rule in Gaussian worlds | new instantiation (Thm 5); abstract form is [C] (Eldar-Merhav type) |
| Prop. gauge (no basis) extends from `d = 1` to every `d` and becomes a corollary of the abstract theorem | new, small (Cor 1) |
| Plug-in rule with a finite-sample oracle inequality; split-sample dual certificate giving a valid upper confidence bound on the true risk with no regularity condition | new (Thm 6, Prop 6) |
| Basis misspecification: explicit inflation of the bounds; falsification statistic | modest (Prop 7, Prop 8) |
| "The minimax rule is a shrinkage of the BLUP towards a point determined by the symmetric parts" | **true in a precise sense**: `L° = argmin_L { R_+(L) + 2 h_D(-skew L) }`, a support-function penalty on the skew part of `L`; when the set is wide the skew part is thresholded to exactly zero and `L° = L_sym` |
| "The symmetric completion `A = 0` is a natural default" | **false in general**: `A = 0` is admissible iff `Gamma_S >= 0`, which fails in the misalignment worlds (min eigenvalue of `Gamma_S` is -0.5 in R5 `misalign_*`, about -0.8 and -1.5 (scaled) on `MIS_E2o`, `MIS_E2o_nooff`); this is why `hh_sym` scores -960 % there |
| "Low rank generically pins the antisymmetric part below a rank threshold" | **no clean threshold**: for random worlds, point identification occurs with probability strictly between 0 and 1 in a middle range of ranks (Table 2); what is provable is a certificate (Prop 3) |
| "Point identification is fragile (set grows like sqrt of the moment error)" | **not observed**: in all random pinned worlds the growth was linear; only the general Hölder bound is guaranteed |
| "The minimax rule beats HH on the existing real cells" | **false / not expected**: on every existing real cell examined the identified set is narrow and PI rules tie with HH within about 0.2 to 1.6 points (pilot, Section 9.3). The rule matters in rotation-type worlds; new "gain + rotate" cells are needed for an algorithmic claim (Section 9.6) |

---

## 1. Setting and notation

Model (unchanged): `Y(a) = mu(a) + G(a) xi + nu`, `E xi = 0`, `Cov xi = I_r`, `Cov nu = N`, `xi ⟂ nu`, action
independent of `(xi, nu)` given the context. Known basis `psi(a) = (psi_0, ..., psi_p)`, `psi_0 = 1`,
`G(a) = sum_q psi_q(a) B_q`. Put `q = p + 1`, `n = q d`, `B = [B_0; ...; B_p]` (`n x r`), `Gamma = B B^T`
(`n x n`, blocks `Gamma_jk = B_j B_k^T`).

* `u = psi(a)`, `v = psi(a')`, `U = u^T ⊗ I_d`, `V = v^T ⊗ I_d` (both `d x n`). Then
  `C(a) = U Gamma U^T`, `C(a') = V Gamma V^T`, `K(a',a) = V Gamma U^T`, `M(a) = U Gamma U^T + N`.
* Risk of `T_L = mu(a') + L rho` for the target `mu(a') + G(a') xi`:

  **(1.1)** `R(L; Gamma) = tr[(V - L U) Gamma (V - L U)^T] + tr[L N L^T]`,

  which is **linear in `Gamma`** and convex quadratic in `L`. (Same as eq. (risk) of the current paper.)
* Partial transpose `tau`: `(X^tau)_jk = (X_jk)^T` (transpose inside each `d x d` block). It is a self-adjoint
  involution for the Frobenius inner product. `Pi_+ X = (X + X^tau)/2`, `Pi_- X = (X - X^tau)/2`. A symmetric `X`
  is `tau`-even iff all its blocks are symmetric, and `tau`-odd iff its diagonal blocks vanish and its off-diagonal
  blocks are skew. The current paper's `Gamma_S` is `Pi_+ Gamma`, and `calA(A)` is `Pi_- Gamma`.
  `V_- = range(Pi_-)` on symmetric matrices has dimension `f = [q(q-1)/2][d(d-1)/2]`.
* `<X, Y> = tr(X Y^T)`. For `M > 0`: `||X||_M^2 = tr(X M^{-1} X^T)` and `dist_M`, `Proj^M`, `diam_M` are taken in this norm.
* `sym X = (X + X^T)/2`, `skew X = (X - X^T)/2` for `d x d` matrices; `Skew(d)` has dimension `d(d-1)/2`.

Standing assumptions for Sections 2 to 5:

* **(A1)** the products `{psi_j psi_k}_{j<=k}` are linearly independent on the support of the factual actions;
* **(A2)** `N` is known (the experiments have `N = 0` at the simulator level; Prop 5 removes A2);
* **(A3)** `M(a) > 0` at the executed action (otherwise replace `M^{-1}` by `M^+`; rules are then determined only on `range M`).

Under A1 and A2 the factual second moments identify exactly `Gamma_S = Pi_+ Gamma` (current Prop. hh(a), (b)).

---

## 2. A. The identified set

### Theorem 1 (identified set) [P, parts V]

Assume A1, A2. Let `Gamma_0` be the true matrix and `Gamma_S = Pi_+ Gamma_0`.

1. *(Characterisation.)* A matrix `Gamma` is the coefficient covariance of a world with the same factual
   second-moment function `a -> E[rho rho^T | a]` iff

   **(2.1)** `Gamma ∈ S := { Gamma >= 0 : Pi_+ Gamma = Gamma_S } = { Gamma_S + X : X ∈ V_-, Gamma_S + X >= 0 }`.

   If the number of drivers is capped at `r`, the set is `S_r = S ∩ {rank <= r}`. If `xi, nu` are Gaussian, all
   worlds in `S` (resp. `S_r`) have the same factual *laws*, so the set is sharp; without Gaussianity it is the
   sharp set for second-moment information and an outer set for the full laws.
2. *(Geometry.)* `S` is convex and compact (`||Gamma||_F <= tr Gamma = tr Gamma_S`). It is a spectrahedron with
   `f` free parameters. If `rank Gamma_0 < n`, `Gamma_0` is a relative interior point of `S` only if every member of
   `S` has its range inside `range Gamma_0`; under condition (C2) of Prop 3 it is an **extreme point** of `S`
   (the truth then sits at an end of every identified interval for some rule).
3. *(Gauge.)* If some `Gamma_c ∈ S` is positive definite, then
   `S = { Gamma_c + X : X ∈ V_-, lambda_min(Gamma_c^{-1/2} X Gamma_c^{-1/2}) >= -1 }`, so the extent of `S` from
   `Gamma_c` in direction `X` is `1 / lambda_max(-Gamma_c^{-1/2} X Gamma_c^{-1/2})`.
4. *(`p = 1`, any `d`.)* With `Gamma_00, Gamma_11 > 0` and `S_01 = sym Gamma_01`:
   `A ∈ S  iff  || Gamma_00^{-1/2} (S_01 + A) Gamma_11^{-1/2} ||_op <= 1`.
   For `d = 2`, `A = alpha J`, the set is an interval `[alpha_-, alpha_+]`; if `Gamma_S > 0`,
   `alpha_+ = -1/lambda_min(F~)`, `alpha_- = -1/lambda_max(F~)`, `F~ = Gamma_S^{-1/2} (E ⊗ J) Gamma_S^{-1/2}`,
   `E = e_0 e_1^T - e_1 e_0^T`.
5. *(Mirror world, zero completion.)* `Gamma_0^tau ∈ S` iff `Gamma_0^tau >= 0` (the positive-partial-transpose
   condition). `A = 0` is admissible iff `Gamma_S >= 0`. If every driver acts along one fixed direction
   (`B = sum_i (c_i ⊗ g_i) e_i^T`) then `Gamma_0^tau = Gamma_0`, `A_0 = 0` and `Gamma_S = Gamma_0 >= 0`.
   In general `Gamma_S` is **not** positive semidefinite and the "symmetric completion" is not an admissible world.
6. *(Rank.)* Every linear functional on `S` is maximised at an extreme point, and an extreme point of `S` has rank
   `rho` with `rho(rho+1)/2 <= m := [q(q+1)/2][d(d+1)/2]` (Pataki's bound [C]). Hence `conv(S_r) = S` whenever all
   extreme points of `S` have rank `<= r`; otherwise `conv(S_r) ⊂ S` and bounds computed over `S` are valid but
   possibly not sharp for the rank-capped class. In practice the rank of the computed extremiser is reported and
   compared with the cap.

*Proof.* (1) Under A1 and A2 two matrices give the same moment function iff their `tau`-even parts coincide
(current Prop. hh(a,b)); `Gamma >= 0` iff `Gamma = B'B'^T` for some `B'` (with `r` columns iff `rank <= r`). Gaussian
laws are determined by second moments. (2) Convexity is clear; `Pi_+` preserves the trace, and `Gamma >= 0` gives
`||Gamma||_F <= tr Gamma`. If `Gamma_0 ± t X >= 0` for small `t` and `x ∈ ker Gamma_0`, then `x^T X x = 0` and
hence `X x = 0`, so `X = B Z B^T`; this gives the relative-interior statement, and if
`Gamma_0 = (Gamma_1 + Gamma_2)/2` in `S` the same argument gives `Gamma_i - Gamma_0 = B Z_i B^T ∈ V_-`, so
`Z_i = 0` under (C2). (3) is congruence by
`Gamma_c^{-1/2}`. (4) is the Schur-complement criterion for a `2 x 2` block matrix; for `d = 2` every skew matrix
is a multiple of `J` and (3) applies with `X = alpha (E ⊗ J)`. (5) `Pi_+ (Gamma^tau) = Pi_+ Gamma`, so the only
condition is positivity; `Gamma_S = Gamma_S + 0`. For product drivers the blocks
`Gamma_jk = sum_i c_ij c_ik g_i g_i^T` are symmetric. A counterexample to `Gamma_S >= 0`: one driver, `d = 2`,
`B_1 = e_2`, `B_2 = -e_1` (the misalignment world); then `Gamma_S` has eigenvalue `-1/2`. (6) Pataki (1998). ∎

Numerical check [V]: `v2.py` (contraction form and eigenvalue formula agree with the SDP endpoints to 1e-4);
`v6.py` (R5 worlds: rotation gives `alpha_01 ∈ [-1, 1]`, misalignment gives the single point `alpha_12 = 0.5` with
`lambda_min(Gamma_S) = -0.5`).

*Remark (terminology).* Positivity of the partial transpose is the Peres-Horodecki criterion of quantum
information [C]; real "separable" matrices are exactly covariance matrices of drivers with fixed directions. We use
the connection only as a name for item 5. Verify references before citing.

### Proposition 1 (what is and is not identified in the kernel) [P, V]

For every `Gamma ∈ S` and every pair `(a, a')`:

**(2.2)** `K_Gamma(a',a) = K_s(a',a) + D_Gamma(a',a)`, `K_s := V Gamma_S U^T` (symmetric), `D_Gamma := V (Pi_- Gamma) U^T = sum_{j<k} w_jk A_jk` (skew),

with `w_jk = psi_j(a') psi_k(a) - psi_k(a') psi_j(a)`. Hence `sym K(a',a) = K_s(a',a)` and `tr K(a',a)` are
point-identified, and the identified set of the kernel is `K(a',a) = K_s + D(a',a)` with

**(2.3)** `D(a',a) := { sum_{j<k} w_jk A_jk : Gamma_S + calA(A) >= 0 } ⊂ Skew(d)`,

a compact convex set of dimension at most `d(d-1)/2`, equal to `{0}` if `a' = a` or `d = 1`. `M(a)` and `C(a')` are
point-identified.

*Proof.* For a `tau`-even symmetric `X`, `X_kj = X_jk = X_jk^T`, so `V X U^T = sum_{j,k} v_j u_k X_jk` is symmetric;
for a `tau`-odd one, `X_jj = 0` and `X_kj = -X_jk`, giving the displayed skew sum. `U X U^T = 0` for `tau`-odd `X`. ∎

This sharpens eq. (kernel) of the current paper: the decomposition there is exactly the symmetric/skew
decomposition of `K`, so *the factual laws identify the symmetric part of the cross-world covariance and nothing
else about it*. For `d = 2`: `D(a',a) = [delta_-, delta_+] J` with
`delta_+ = h_S(w)`, `delta_- = -h_S(-w)`, `h_S(w) = max{ <w, alpha> : alpha ∈ S }` (an SDP in `q(q-1)/2` variables;
for `p = 1` simply `(a - a') [alpha_-, alpha_+]`).

### Proposition 2 (unknown fresh-noise covariance) [P]

Drop A2. Let `Gamma_T` be the identified `tau`-even matrix whose `(0,0)` block is `Gamma_00 + N`. The identified
set of `(N, Gamma)` is

`Theta = { (N, Gamma_T - E_00 ⊗ N + X) : N >= 0, X ∈ V_-, Gamma_T - E_00 ⊗ N + X >= 0 }`,

convex and compact; `N <= T_00 - Gamma_{0R} Gamma_{RR}^+ Gamma_{R0}` (generalised Schur complement over the blocks
`R = 1..p`) for every member. The kernel is `K = K_T - N + D` and, because `psi_0 = 1`,

`R(L; N, Gamma) = R(L; 0, Gamma_T + X) + tr[ N (L + L^T - I) ]`.

So the risk remains linear in the unidentified quantity `(N, X)`; Theorems 3, 4' and 6 below apply verbatim with
`Theta` in place of `S`; Theorem 4 (which uses that `M` and `K_s` are fixed) does not. With unknown `N` the risk of
reuse is no longer point-identified (it varies by `tr N` over `Theta`), and for `p = 0` (no action-dependence) the
set is `0 <= N <= T_00`, the kernel ranges over `[0, T_00]`, and the blind rule is minimax: this is the classical
"shared or fresh noise" indeterminacy and shows what the basis buys.

*Proof.* Substitution in (1.1) using `(V - LU)(e_0 ⊗ I_d) = I - L`. The Schur bound is the PSD condition. ∎

### Proposition 3 (certificate of point identification) [P; equivalence V on 100 random worlds]

Let `Gamma_0 = B B^T` with `B` of full column rank `r`, `Ker = ker Gamma_0`. Suppose

* **(C1)** there is `Omega >= 0`, `tau`-even, with `Omega Gamma_0 = 0` and `Omega` positive definite on `Ker`; and
* **(C2)** the linear map `Z -> Pi_+(B Z B^T)` is injective on symmetric `r x r` matrices (equivalently: if `B`
  were known, the covariance of `xi` would be identified from the factual second moments).

Then `S = {Gamma_0}`: the cross-kernel is point-identified at every pair of actions. (C1) is an SDP feasibility
problem and (C2) a rank computation.

*Proof.* Let `Gamma = Gamma_0 + X ∈ S`, `X ∈ V_-`. `<Omega, X> = 0` because `Omega` is `tau`-even, so
`<Omega, Gamma> = <Omega, Gamma_0> = 0`; both are PSD, hence `Gamma Omega = 0`, hence `Gamma` vanishes on `Ker`,
i.e. `range Gamma ⊂ range B` and `X = B Z B^T` for a symmetric `Z`. Then `Pi_+(B Z B^T) = Pi_+ X = 0`, so `Z = 0`
by (C2). ∎

Corollary: current Prop. hh(e) (rank-one diagonal blocks) is the special case where `Omega` can be built from the
normals of the blocks. In the experiments the gain-plus-offset cells (drivers with fixed directions, rank-one
blocks) and the misalignment cells are point-identified *per context*; the identified set opens only through
context pooling, estimation error, and extra drivers (cells `*_rd2`).

**Table 2 [O].** Fraction of random Gaussian `B` (`n x r`) for which `S` is a single point (30 draws, `v4.py`):

| `(q, d)` | `r` always pinned | `r` mixed (fraction pinned) | `r` never pinned |
|---|---|---|---|
| (2,2) | 1 | 2 (about 0.8) | 3, 4 |
| (3,2) | 1, 2 | 3 (17/30) | 4, 5, 6 |
| (2,3) | 1, 2 | 3 (13/30) | 4, 5, 6 |
| (3,3) | 1, 2, 3 | 4 (12/30) | 5 to 9 |
| (4,3) | 3, 4 | 5 (23/30) | not run |

There is no rank threshold that is "generic" in the algebraic sense; both outcomes occur on open sets. In 100
further draws (C1) and (C2) held exactly when `S` was a single point (`v9.py`), so the certificate is tight in
practice; necessity is not proved.

*Remark (higher moments) [O].* If the drivers are independent and non-Gaussian, the fourth cumulant of
`rho | a` is `sum_i kappa_i g_i(a)^{⊗4}`, a quartic in `psi(a)` whose coefficients identify the projection of
`sum_i kappa_i b_i^{⊗4}` onto `Sym^4(R^q) ⊗ Sym^4(R^d)`, the fourth-order analogue of `Pi_+`. We expect this to pin
`A` for generic `B` with all `kappa_i != 0`, but we have no proof; the paper should say only that `S` is an outer
set beyond second moments and that the non-Gaussian arms (EB) may exploit this.

---

## 3. B. Sharp bounds on the counterfactual risk

### Theorem 2 (risk under partial identification) [P, V]

Assume A1 to A3. For every `L` and every `Gamma ∈ S`, with `D = D_Gamma(a',a)`:

**(3.1)** `R(L; Gamma) = R_+(L) - 2 <skew L, D>`, `R_+(L) := tr C(a') - 2 <sym L, K_s> + tr(L M L^T)`.

Consequently:

1. *(Identified interval.)* The set of risks of `T_L` compatible with the factual second moments is the interval

   `[ R_+(L) - 2 h_D(skew L),  R_+(L) + 2 h_D(-skew L) ]`, `h_D(X) = max_{D ∈ D(a',a)} <X, D>`,

   every value of which is attained by a world in `S` (sharpness). Each endpoint is one SDP:
   `sup_{Gamma ∈ S} <Q_L, Gamma> + tr L N L^T`, `Q_L = (V - LU)^T (V - LU)`.
2. *(Point-identified risks.)* The risk of `T_L` at `(a, a')` is point-identified iff `skew L` is orthogonal to
   `span(D(a',a) - D(a',a))`. In particular **every symmetric `L` has a point-identified risk**:
   reuse, `R = tr C(a') - 2 tr K_s + tr M`; the blind rule, `tr C(a')`; and the best symmetric rule
   `L_sym`, the unique symmetric solution of the Lyapunov equation

   **(3.2)** `L M + M L = 2 K_s`, with risk `R_+(L_sym) = tr C(a') - <L_sym, K_s>`.

   If `D(a',a)` has nonempty interior in `Skew(d)`, symmetric rules are the only ones with a point-identified risk.
3. *(Oracle.)* The risk of the oracle BLUP of world `D` is `tr C(a') - ||K_s + D||_M^2`; over `S` it ranges over
   the interval between `tr C(a') - max_{D} ||K_s + D||_M^2` and `tr C(a') - min_D ||K_s + D||_M^2`
   (see Theorem 4 for a closed form).
4. *(`d = 2`.)* With `skew L = l J` (`l = (L_21 - L_12)/2`): interval
   `R_+(L) - 4 l [delta_-, delta_+]` (ordered), width `4 |l| (delta_+ - delta_-)`.

*Proof.* `tr(L K^T) = <L, K> = <sym L, K_s> + <skew L, D>` by orthogonality of symmetric and skew matrices and
Prop 1; `M`, `C(a')` do not depend on `Pi_- Gamma`. The map `Gamma -> R(L; Gamma)` is linear and `S` is compact,
convex, connected, which gives the interval and attainment. (2): the risk is constant on `S` iff the linear
functional `D -> <skew L, D>` is constant on `D(a',a)`. Minimising the strictly convex `R_+` over symmetric `L`
gives the first-order condition `L M + M L = 2 K_s`; uniqueness since `M > 0`; then
`tr(L M L) = <L, sym(LM)> = <L, K_s>`. (3) is `min_L` of (1.1). ∎

Checked in `v1.py` for `(q,d) ∈ {(2,2),(3,2),(2,3),(3,3)}`: SDP lower and upper endpoints coincide for symmetric
`L` and for reuse; a non-symmetric `L` has a non-degenerate interval containing the true risk.

### Theorem 3 (dual form: a bound that is itself a factual moment) [P, V]

For every symmetric `Q >= 0` (in particular `Q = Q_L`),

**(3.3)** `max_{Gamma ∈ S} <Q, Gamma> = inf { <Y, Gamma_S> : Y >= Q, Y = Y^tau }`

whenever `S` is nonempty; the infimum is attained if `S` contains a positive definite matrix. Moreover, for
**any** feasible `Y` (optimal or not, and even if `S` is replaced by a rank-capped or otherwise smaller class),

**(3.4)** `R(L; Gamma_0) <= <Y, Gamma_S> + tr L N L^T` for the true `Gamma_0`.

For the `eta`-relaxed set `S_eta(T) = { Gamma >= 0 : ||Pi_+ Gamma - T||_F <= eta }` the dual is
`min { <Y, T> + eta ||Y||_F : Y >= Q, Y = Y^tau }`.

*Proof.* Conic duality for `max <Q, Gamma>` s.t. `Gamma >= 0`, `Pi_+ Gamma = Gamma_S`: the multiplier of the
equality is a `tau`-even `Y`, and dual feasibility is `Y - Q >= 0`. The dual is strictly feasible (`Y = c I`, `c`
large, is `tau`-even) and the primal is feasible and bounded, so there is no gap and the primal is attained; dual
attainment needs a primal Slater point. (3.4): `<Q, Gamma_0> <= <Y, Gamma_0> = <Y, Pi_+ Gamma_0>` because
`Y >= Q`, `Gamma_0 >= 0` and `Y` is `tau`-even. The relaxed dual follows by adding the conjugate of the norm ball. ∎

Interpretation: `<Y, Gamma_S>` is a linear functional of the *identified* factual moments, so a dual-feasible `Y`
is a certificate that turns factual data into an upper bound on a counterfactual risk; this is the device used for
inference in Section 7. Checked in `v1.py` (primal and dual values agree to 5 digits).

---

## 4. C. Minimax rules

### Theorem 4' (abstract saddle point) [C in substance; P]

Let `W` be any class of worlds sharing `tr C(a')` and `M > 0`, with cross-kernels in a bounded set `K`. Then

1. `min_L sup_{K ∈ K} R(L; K) = tr C(a') - min_{K ∈ cl conv K} ||K||_M^2`, attained by the unique rule
   `L° = K° M^{-1}`, `K°` the minimum-`||.||_M`-norm element of `cl conv K`.
2. If the worlds are Gaussian, `L°` is minimax among **all measurable** functions of the factual outcome.
3. The same holds when `tr C(a')` and `M` also vary linearly with the world over a compact convex set `Theta`
   (Prop 2, relaxed sets): `min_L max_theta R(L; theta) = max_theta [ c_theta - tr(K_theta M_theta^{-1} K_theta^T) ]`,
   a concave maximisation representable as one SDP via the Schur complement
   `[[Z, K_theta],[K_theta^T, M_theta]] >= 0`, objective `c_theta - tr Z`.

*Proof.* `R(L; K) = c - 2<L, K> + tr L M L^T` is linear in `K` and strictly convex in `L`, so the supremum over
`K` equals that over `cl conv K`, and Sion's theorem gives the saddle point; the inner minimiser is `K M^{-1}`.
(2) By Carathéodory `K° = sum_i pi_i K_i` with `K_i ∈ K`. Put the prior `pi` on the corresponding worlds. They
share the Gaussian marginal `N(0, M)` of `rho`, so the posterior over worlds given `rho` is `pi`, and the Bayes
rule is `sum_i pi_i K_i M^{-1} rho = L° rho`. Its Bayes risk is `sum_i pi_i R(L°; K_i) = R(L°; K°) = sup_K R(L°; K)`,
so `L°` is minimax (a Bayes rule whose Bayes risk equals its maximum risk). (3) Sion again; joint concavity of
`-tr(K M^{-1} K^T)` in `(K, M)`. ∎

The linear-rule part is the standard minimax argument of robust Wiener filtering and of minimax-MSE estimation
under covariance uncertainty; it must be cited, not claimed. The convex-hull/prior device in (2) is what makes the
result hold for the non-convex rank-capped class `S_r`.

**Corollary 1 (Prop. gauge for every `d`).** Without a basis, `K = { G(a') Q G(a)^T : Q ∈ SO(r) }`, `r >= 2`.
Since `0 ∈ conv SO(r)` (average the signed diagonal matrices with an even number of `-1`), `K° = 0`: the blind
rule is minimax among all measurable rules for **every** `d`, with risk `tr C(a')`. The current Prop. gauge is the
case `d = 1`.

### Theorem 4 (structure of the minimax rule with a known basis) [P, V]

Assume A1 to A3 and let `L_sym` be given by (3.2). Define the **virtual skew kernel**

**(4.1)** `D* := L_sym M - K_s ∈ Skew(d)`.

Then, for all `D ∈ Skew(d)` and all `L`:

1. *(Pythagoras.)* `tr C(a') - ||K_s + D||_M^2 = R_+(L_sym) - ||D - D*||_M^2`, and
   `R(L; D) = R_+(L_sym) - ||D - D*||_M^2 + ||L M - K_s - D||_M^2`.
2. *(Minimax rule.)* `K° = K_s + D°`, `D° = Proj^M_{D(a',a)}(D*)`, `L° = (K_s + D°) M^{-1}`, and

   **(4.2)** `min_L max_{Gamma ∈ S} R(L; Gamma) = R_+(L_sym) - dist_M(D*, D(a',a))^2`.

   Equivalently `L° = argmin_L { R_+(L) + 2 h_D(-skew L) }`: the BLUP objective at the identified symmetric kernel
   plus a support-function penalty on the skew part of `L`.
3. *(Dichotomy.)* `L°` is symmetric iff `D* ∈ D(a',a)`, and then `L° = L_sym`: the minimax rule ignores the skew
   part of the kernel altogether and its risk is the same in every admissible world. If `D* ∉ D(a',a)`, `L°` is
   the BLUP of a world on the boundary of the identified set. If `S` is a single point, `L°` is the oracle BLUP.
4. *(Oracle interval.)* The oracle BLUP risk ranges over
   `[ R_+(L_sym) - max_{D ∈ D} ||D - D*||_M^2 ,  R_+(L_sym) - dist_M(D*, D)^2 ]`; the upper end is the minimax
   risk (the least favourable world is the one whose oracle is worst).
5. *(When classical rules are minimax.)* A symmetric `L` is minimax iff `L = L_sym` and `D* ∈ D(a',a)`. Hence
   * reuse (`L = I`) is minimax over `S` iff `K_s(a',a) = M(a)` and `0 ∈ D(a',a)`, i.e. iff `M(a) ∈ K(a',a)`;
   * the blind rule is minimax over `S` iff `K_s(a',a) = 0` and `0 ∈ D(a',a)`, i.e. iff `0 ∈ K(a',a)`.

   Both conditions involve identified quantities and the set `D` only. In general
   `R(reuse) - minimax risk = ||(I - L_sym) M^{1/2}||_F^2 + dist_M(D*, D)^2`.
6. *(`d = 2`, closed form.)* `D = [delta_-, delta_+] J`, `||J||_M^2 = tr M^{-1}`,
   `delta* = (X_12 - X_21) / tr(M^{-1})` with `X = K_s M^{-1}`, `delta° = clip(delta*, delta_-, delta_+)`,
   `L° = (K_s + delta° J) M^{-1}`, minimax risk `R_+(L_sym) - (delta* - delta°)^2 tr M^{-1}`.

*Proof.* (1) `K_s + D = L_sym M + (D - D*)`. `sym(L_sym M) = (L_sym M + M L_sym)/2 = K_s`, so `D*` is skew. Then
`||L_sym M + X||_M^2 = tr(L_sym M L_sym) + 2 <L_sym, X> + ||X||_M^2` and `<L_sym, X> = 0` for skew `X`, while
`tr(L_sym M L_sym) = <L_sym, K_s>`. The second identity is eq. (excess) of the current paper,
`R(L; D) = R*(D) + ||(L - (K_s + D) M^{-1}) M^{1/2}||_F^2`. (2) By Theorem 4' the least favourable kernel
minimises `||K_s + D||_M^2` over `D(a',a)`, which by (1) is the projection of `D*`. The penalised form is
`max_D` of (3.1). (3) If `(K_s + D) M^{-1} =: L` is symmetric then `L M + M L = 2 sym(K_s + D) = 2 K_s`, so
`L = L_sym`, `D = D*`. (4) from (1). (5) A symmetric `L` has constant risk on `S` (Thm 2); it is minimax iff it
equals the unique minimax rule, which is symmetric iff `D* ∈ D`. `L_sym = I` iff `K_s = M`, and then `D* = 0`;
`L_sym = 0` iff `K_s = 0`, and then `D* = 0`. The gap formula is `R_+(I) - R_+(L_sym) = ||(I - L_sym) M^{1/2}||_F^2`
(quadratic expansion of `R_+` on symmetric matrices) plus (4.2). (6) `<(K_s + delta J) M^{-1}, J> = 0` defines
`delta*`; a one-dimensional projection is a clip. ∎

Checked in `v1.py` (SDP value equals `R_+(L_sym) - dist^2` to 5 digits in 5 configurations; the SDP rule has the
predicted worst-case risk and every perturbed rule is worse) and in `v2.py` (`d = 2`, `p = 1`: clip formula equals
the SDP and a brute-force Nelder-Mead minimisation of the maximum over the two endpoint worlds, for ranks 1 to 4,
clipped and unclipped cases).

*Reading for the paper.* The minimax rule is a shrinkage of the BLUP towards the point determined by the
identified symmetric parts, in this exact sense: the skew part of the transport matrix is penalised by the support
function of the identified set and is set to zero as soon as the set is wide enough to contain `D*`. Reuse is the
further special case in which the identified symmetric kernel equals the factual covariance.

### Corollary 2 (integrated risk gives one coherent lift) [P; V as an SDP in `v7.py`]

For a distribution `pi` of query pairs `(a, a')` and rule families `{L(a,a')}`,

`min_{L(.)} max_{Gamma ∈ S} E_pi R(L(a,a'); Gamma) = max_{Gamma ∈ S} E_pi [ tr C(a') - ||K_Gamma(a',a)||_{M(a)}^2 ]`,

attained by `L°(a,a') = K_{Gamma°}(a',a) M(a)^{-1}` for a single least favourable `Gamma° ∈ S` (unique kernel
`pi`-a.e.). This is a convex quadratic SDP in `Gamma`. The integrated minimax value is at most the `pi`-average of
the pointwise values (4.2). So the integrated minimax rule is **the Hildreth-Houck BLUP with a specific
factorisation**: the Burer-Monteiro lift, which returns an arbitrary element of `S_r`, is replaced by the solution
of a convex program.

---

## 5. D. Regret and the fundamental limit

Regret of a rule `f` in a world with kernel `K`: `Reg(f; K) = R(f; K) - R(K M^{-1}; K)`. For linear rules
`Reg(L; K) = ||L M - K||_M^2`; in Gaussian worlds `Reg(f; K) = E|| f(rho) - K M^{-1} rho ||^2`.

### Theorem 5 (minimax regret) [P; `d = 2` and `d = 3` V]

Assume A1 to A3 and let `r_M(D)` and `diam_M(D)` be the Chebyshev radius and the diameter of `D(a',a)` in
`||.||_M`, with Chebyshev centre `D_c`.

1. `min_L max_{Gamma ∈ S} Reg(L; Gamma) = r_M(D)^2`, attained uniquely by `L_c = (K_s + D_c) M^{-1}`.
2. *(Lower bound for every rule.)* If the worlds are Gaussian, every measurable `f` satisfies
   `sup_{Gamma ∈ S} Reg(f; Gamma) >= r_M(D)^2 >= diam_M(D)^2 / 4`. So the regret `r_M(D)^2` cannot be improved by
   any procedure, linear or not, with any amount of factual data.
3. `diam_M^2/4 <= r_M^2 <= [k/(2(k+1))] diam_M^2` with `k = dim D <= d(d-1)/2` (Jung's theorem); for `d = 2`
   `r_M^2 = (delta_+ - delta_-)^2 tr(M^{-1}) / 4` and `D_c` is the midpoint.
4. *(Arbitrary lift.)* A rule that uses the BLUP of an arbitrary element of `S` (the Burer-Monteiro lift) has
   worst-case regret up to `diam_M(D)^2`, between `2(k+1)/k` and 4 times `r_M^2` (exactly 4 times for `d = 2`).
5. *(Minimax-risk rule.)* `r_M^2 <= max_Gamma Reg(L°; Gamma) = max_{D ∈ D} ||D - D°||_M^2 <= diam_M^2`, and
   `Reg(L°; Gamma) <= [minimax risk] - [oracle risk of Gamma]` for each `Gamma`. If `D* ∈ D`, the regret of
   `L° = L_sym` in world `D` is exactly `||D - D*||_M^2`.

*Proof.* (1) `Reg(L; D) = ||(LM - K_s) - D||_M^2` and `LM - K_s` ranges over all matrices; the minimiser of the
maximal distance to a compact convex set lies in its affine hull, giving the Chebyshev centre. (2) For a prior
`pi` on `D(a',a)` (on worlds; they share the law of `rho`),
`sup Reg >= E_pi E|| f(rho) - K M^{-1} rho ||^2 >= E_pi E|| (K - K_pi) M^{-1} rho ||^2 = E_pi ||K - K_pi||_M^2`,
and `max_pi E_pi ||K - K_pi||_M^2 = min_c max_K ||K - c||_M^2 = r_M^2` by the minimax theorem applied to
`(c, pi) -> E_pi ||K - c||_M^2`. The two-point prior on a diameter gives `diam^2/4`. (3) Jung. (4), (5) triangle
inequality and the definition of minimax risk. ∎

Checked: `v2.py` (`d = 2`: midpoint rule has equal regret at both endpoints, equal to the formula); `v8.py`
(`d = 3`: `diam^2/4 <= r^2 <= 3 diam^2/8` on three random worlds, and the minimax-risk rule's worst regret lies in
`[r^2, diam^2]`, reaching `diam^2` when `D°` is an extreme point).

The rotation example of the current paper is the instance `delta ∈ [-|a'-a|, |a'-a|]`, `tr M^{-1} = 2/(1+a^2)`:
`diam_M^2 = 8 (a'-a)^2/(1+a^2)` (wrong orientation) and `r_M^2 = 2 (a'-a)^2/(1+a^2)` (symmetric completion), now
seen as the general factor of four between an arbitrary lift and the centre.

For `d >= 3` the Chebyshev centre of a spectrahedron's linear image has no closed form; compute it from sampled
support points (as in `v8.py`) or use the relaxed Chebyshev centre SDP [C]. This is a limitation to state.

---

## 6. E. Robustness to the basis (modest)

### Proposition 7 (validity under an approximate basis) [P; inequality V]

Let the true loading `G~(a)` be arbitrary and let `G_psi(a) = sum_q psi_q(a) B_q` be any basis loading, with
`eps(a) = ||G~(a) - G_psi(a)||_F` and `Gamma = B B^T`. Write `R_sig = R - tr L N L^T`. Then for every `L`

**(6.1)** `| sqrt(R~_sig(L)) - sqrt(R_sig(L; Gamma)) | <= eps(a') + ||L||_op eps(a)`.

Let `T~` be the population limit of the moment regression (the `L^2(P_a)` projection of `a -> E[rho rho^T | a]` on
the products), `lambda = lambda_min(E[phi phi^T])` for the product features `phi`, `eps_bar = sup_a eps(a)` and
`g_bar = sup_a ||G_psi(a)||_F` over the action support. Then
`||Pi_+ Gamma - T~||_F <= eta_basis := lambda^{-1/2} (2 g_bar eps_bar + eps_bar^2)`, so `Gamma ∈ S_eta(T~)` for
`eta >= eta_basis`, and for every `L`

**(6.2)** `R~(L) <= ( sqrt( Rbar_eta(L) - tr L N L^T ) + eps(a') + ||L||_op eps(a) )^2 + tr L N L^T`,

where `Rbar_eta(L) = sup_{S_eta(T~)} R(L; .)`. In words: an `eps`-misspecified basis costs an additive
`O(eps)` in root-risk and an `O(eps / sqrt(lambda))` inflation of the set; the dependence on the conditioning
`lambda` of the product design is the quantity the paper already reports as `cond(Phi^T Phi)`.

*Proof.* `sqrt(R_sig) = ||G(a') - L G(a)||_F`; triangle inequality. The moment functions differ by at most
`2 g_bar eps_bar + eps_bar^2` in Frobenius norm pointwise, and least-squares coefficients satisfy
`||coef|| <= lambda^{-1/2} ||f||_{L^2}`. ∎

### Proposition 8 (falsification of the basis from factual data) [P; pilot numbers O]

Under Assumption (known basis), (i) `a -> E[rho rho^T | a]` lies in the span of the products, and (ii) the
coefficient matrix `T` is *completable*: `tau_stat(T) := min_{Gamma >= 0} ||Pi_+ Gamma - T||_F = 0`.
Condition (ii) is strictly stronger than `M(a) >= 0` for all `a` (for `d = 1`, `psi = (1, a)`, `a ∈ [1/2, 1]`,
`T = [[-e, .],[., .]]` can give a nonnegative quadratic on the support without being PSD). Both are testable:
reject the basis if the lack-of-fit statistic against an enlarged basis is significant, or if
`tau_stat(T^) > eta_n(delta)` with `eta_n(delta)` as in Theorem 6; under the null the second test has level at most
`delta`. Neither test has power against a misspecification that preserves the factual second moments (the sign
ambiguity of current Prop. sign is of this kind), which must be said.

Pilot (privileged exact means, one bin, Section 9.3): `tau_stat / scale` is 0.000 on `E1o_P`, `E1o_rd2`,
`E2o_rd2`; 0.018 on `E2o_rd`; 0.031 on `E2o_P`; 0.025 on `MIS_E2o_nooff`; 0.062 on `MIS_E2o`. The nonzero values
are small but, with about 1.3e5 samples, probably significant: the linear basis is slightly wrong on Ball-in-Cup.
No sampling distribution was computed.

---

## 7. F. Estimation and the algorithm

Data: `n` factual transitions `(H_i, a_i, rho^_i)` with cross-fitted residuals, in one context bin (repeat per bin).
`T^`: least-squares regression of `rho^ rho^^T` on the products (the existing `hh_moments`), minus the known `N`
on the `(0,0)` block. `Sigma^`: cluster-robust (by episode) covariance of `vec T^`.

* Relaxed set: `S^_eta = { Gamma >= 0 : ||Pi_+ Gamma - T^||_F <= eta }`.
* Plug-in worst-case risk `Rbar_n(L) = sup_{S^_eta} R(L; .)`, plug-in minimax rule `L^ = argmin_L Rbar_n(L)`
  (Theorem 4'(3)), value `V^ = Rbar_n(L^)`. Population analogues `Rbar(L)`, `L°`, `V` are over `S`.

### Theorem 6 (plug-in guarantee) [P; behaviour V in simulation]

Let `E_n = { ||T^ - T||_F <= eta }`.

1. *(Coverage, uniform.)* On `E_n`, `Gamma_0 ∈ S ⊂ S^_eta`, hence simultaneously for all `L` and all query pairs
   `R(L; Gamma_0) <= Rbar(L) <= Rbar_n(L)`; in particular the true risk of the plug-in rule is at most `V^`.
2. *(Oracle inequality.)* If `S` contains a positive definite matrix, let `Y*_L` be an optimal dual certificate of
   Theorem 3 for `Q_L`. On `E_n`:
   `0 <= Rbar_n(L) - Rbar(L) <= 2 eta ||Y*_L||_F` for all `L`, and

   **(7.1)** `sup_{Gamma ∈ S} R(L^; Gamma) <= V^ <= V + 2 eta ||Y*_{L°}||_F`.

   So the plug-in rule is minimax up to `O(eta)`, and `L^ -> L°` by strict convexity.
3. *(Without a Slater point.)* `Rbar_n(L) -> Rbar(L)` and `V^ -> V` as `eta -> 0` on `E_n`, with a Hölder rate
   `O(eta^{2^{-s}})`, `s` the singularity degree of the feasibility problem (Sturm's error bound [C]); `s = 0`
   under Slater. In all random point-identified worlds we tried the growth was linear in `eta` (`v5.py`), but we
   have no proof that it always is.
4. *(Choice of `eta`.)* If the episodes are iid, `rho` has finite fourth moments, `E[phi phi^T] > 0` and the
   cross-fitted mean error satisfies `||mu^ - mu||_{L^4} = o(n^{-1/4})`, then
   `sqrt(n) (T^ - T) -> N(0, Sigma)`, and `eta_n(delta) = sqrt( chi^2_{m, 1-delta} lambda_max(Sigma^) / n )` gives
   `P(E_n) -> >= 1 - delta`. The mean error enters only at second order because
   `E[(rho + e)(rho + e)^T | H, a] = M + e e^T` when `e` is a function of `(H, a)` independent of the evaluation
   fold.

*Proof.* (1) inclusion of sets. (2) Lower bound from (1). Upper bound: by the relaxed dual,
`Rbar_n(L) <= <Y*_L, T^> + eta ||Y*_L|| + tr L N L^T <= <Y*_L, T> + ||Y*_L|| (||T^ - T|| + eta) + tr L N L^T
= Rbar(L) + 2 eta ||Y*_L||`. Then `V^ = min_L Rbar_n(L) <= Rbar_n(L°) <= V + 2 eta ||Y*_{L°}||`, and
`sup_S R(L^; .) = Rbar(L^) <= Rbar_n(L^) = V^`. (3) Without attainment take `eps`-optimal certificates:
`Rbar_n(L) - Rbar(L) <= inf_eps { eps + 2 eta ||Y_eps|| } -> 0`; the rate is Sturm's bound applied to the distance
from `S^_eta` to `S`. (4) Delta method for least squares with clustered errors; the bias term is `E[e e^T]`. ∎

### Proposition 6 (split-sample certificate: a confidence bound with no regularity condition) [P, V]

Split the episodes into two halves. On half 1 compute any rule `L` (for example `L^`) and any `tau`-even
`Y >= Q_L` (for example the optimal relaxed dual). On half 2 compute `theta^ = <Y, T^_2> - <Y_00, N> + tr L N L^T`,
which is a linear functional of the half-2 moment regression, with cluster-robust standard error `se^`. Then

`P( R(L; Gamma_0) <= theta^ + z_{1-delta} se^ ) -> >= 1 - delta`,

whatever the rank of `Gamma_0`, whether or not `S` has an interior, and whether or not a rank cap holds.

*Proof.* (3.4) holds deterministically for the fixed `(L, Y)`; `theta^` is an asymptotically normal estimator of
`<Y, Gamma_S> + tr L N L^T`. ∎

Simulation (`v8c.py`, Gaussian worlds, `q = d = 2`, 120 replications each): coverage of the nominal 95 % bound
113/120, 114/120, 112/120, 113/120 for (rank 4, n = 4000), (rank 2, n = 4000), (rank 3, n = 1000),
(rank 2, n = 20000). The bound is conservative when the world is low-rank and `eta` is not small (median slack
0.25 for the full-rank world, 0.6 to 2.5 times the true risk for low-rank worlds). The *uncorrected* plug-in value
`V^` with a small `eta` is not a confidence bound (it covered in only 71 % of the full-rank replications); the
paper must present `V^` as an estimate and Prop 6 as the certified bound.

### Algorithm 1 (PI-BLUP: partially identified best linear predictor)

```
Input : factual transitions (H_i, a_i, y_i); basis psi; mean predictor (cross-fitted); N (default 0);
        context bins b = 1..B; query pairs (a, a'); level delta; mode in {minimax, centre}
Output: predictions, per-bin identified-set diagnostics, certified risk bounds

1  rho^_i <- y_i - mu^(-fold(i))(H_i, a_i); standardise coordinates.
2  for each bin b:
3      T^_b <- least squares of rho^ rho^T on {psi_j psi_k}; subtract N from block (0,0).
4      tau_b <- min_{Gamma >= 0} || Pi_+ Gamma - T^_b ||_F                       (SDP; falsification statistic)
5      eta_b <- max( 1.05 tau_b , eta_n(delta) )                                 (Theorem 6(4))
6      S^_b  <- { Gamma >= 0 : || Pi_+ Gamma - T^_b ||_F <= eta_b }
7      if mode = minimax:  Gamma°_b <- argmax_{Gamma in S^_b}  sum_{queries in b} [ tr C' - tr(K M^{-1} K^T) ]
                                                                                (one SDP, Corollary 2)
8      if mode = centre:   Gamma°_b <- Chebyshev centre of S^_b in the query-integrated ||.||_M norm
                           (d = 2 pointwise: midpoint of [delta_-, delta_+]; else analytic centre as surrogate)
9      report width of S^_b (support function along coordinate directions), rank(Gamma°_b), min eig(T^_b).
10 for each query (H, a, a') in bin b:
11     K <- V Gamma°_b U^T;  M <- U Gamma°_b U^T + N + nugget;  predict mu^(H, a') + K M^{-1} rho^
12     (optional, d = 2) pointwise rule: delta° = clip(delta*, delta_-, delta_+), L° = (K_s + delta° J) M^{-1}
13 Certification (optional): on a held-out half, for the fitted rule family compute a tau-even Y >= sum Q_L
   (one SDP per bin) and report the upper confidence bound of Proposition 6; report the identified interval
   [ -h(-Qbar), h(Qbar) ] of the integrated risk of any linear arm (HH, reuse, blind), Qbar = sum_queries Q_L.
```

Cost: per bin a handful of SDPs with one `n x n` LMI (`n = 6` for the hand and cup cells, 12 for Fetch) and, in
line 7, one `2d x 2d` LMI per query pair (subsample the queries to about 250 per bin); seconds per bin with
Clarabel. Degenerate (no-Slater) instances made Clarabel fail occasionally at `eta = 0`; with `eta > 0` it did not;
keep SCS as a fallback.

Design choices to state honestly: (i) minimax (risk) is conservative and shrinks towards the symmetric rule;
centre (regret) is the choice when the benchmark is the oracle; (ii) the rank cap is not used, so information in a
known small number of drivers is discarded (Theorem 1(6)); a rank-capped variant is not convex; (iii) the analytic
centre is a surrogate for the Chebyshev centre when `d >= 3`.

---

## 8. Where each current result goes

* Thm. nested: kept as a short preliminary (risk formula, excess-risk identity); it is the tool, not a result.
* Prop. hh: (a), (b) become the identification lemma before Theorem 1; (c), (d) are subsumed by Theorem 1;
  (e) becomes a corollary of Prop 3.
* Example rotation: kept as the running example of Theorems 4 and 5.
* Prop. gauge: becomes Corollary 1 (all `d`).
* Prop. sign: moves to the limitations section as "what the set `S` does not capture" (basis-level ambiguity).
* Thm. headroom and Prop. ceiling: supplementary; one paragraph in the main text explaining that all bounds are for
  linear rules and second moments, and that nonlinear rules can beat the lower end of the oracle-BLUP interval.

---

## 9. G. Testable predictions and implementation specification

All numbers below come from scratch computations: population calculations for the synthetic worlds (exact up to
Monte Carlo over 300 query pairs) and a **privileged pilot** on real cells (exact per-parent means from the 64
draws of the evaluation population, one context bin, all four actions pooled as factual marginals, no learned
predictor). They are predictions for the proper runs, not results.

### 9.1 New module `cwk/pid.py` (numpy + cvxpy; Clarabel, SCS fallback)

Functions (signatures indicative):

* `T_from_moments(S_dict, q, d)`: the `tau`-even matrix from `kernels.hh_moments` (off-diagonal blocks are
  `S_jk/2` because the regression coefficient of `psi_j psi_k` is `2 sym Gamma_jk`).
* `completability(T)` -> `tau`, nearest completable `Gamma`.
* `support(Q, T, eta, sense)` -> `sup/inf <Q, Gamma>` over `S^_eta` and the extremiser; `dual_certificate(Q, T, eta)`.
* `risk_interval(L_list, U_list, V_list, T, eta, N)` -> interval of the integrated risk (one aggregated `Qbar`).
* `least_favourable_lift(T, eta, queries, N, nugget)`; `centre_lift(T, eta)` (analytic centre);
  `pointwise_d2(T, eta, u, v, N)` -> `delta_-, delta_+, delta*, L°, L_c, L_sym`.
* `lsym(Ks, M)` (Lyapunov), `certificate_ucb(Y, L, psi2, rho2, N)` (Prop 6, cluster-robust).
* `pinned_certificate(Gamma)` (Prop 3, C1 and C2).

Unit tests (each reproduces a scratch check; tolerances 1e-4 relative):
symmetric `L` has a degenerate interval; primal equals dual (Thm 3); SDP minimax value equals
`R_+(L_sym) - dist^2` (Thm 4); `d = 2` clip formula equals the SDP; midpoint rule equalises regret; rotation world
gives `alpha_01 ∈ [-1, 1]`; misalignment world gives the single point `alpha_12 = 0.5` and
`lambda_min(Gamma_S) = -0.5`.

### 9.2 Experiment G1: synthetic worlds of `experiments/paper_r5.py` (minutes of CPU)

Add arms `pi_minimax` (pointwise, `d = 2` closed form), `pi_centre`, `pi_lsym` and report every Burer-Monteiro
restart separately (20 restarts, ranks as now) instead of best-of. Population predictions (R^2 %, uniform
`x, x'` on `[-1,1]^2`, noise 0.05; "worst lift" is the BLUP of the admissible world farthest from the truth):

| world | set `S` | oracle | reuse (identified) | `A = 0` | `L_sym` | minimax = centre | worst lift | already reported |
|---|---|---|---|---|---|---|---|---|
| channel_syn2 | point | 79.6 | 40.0 | 79.6 | 72.3 | 79.6 | 79.6 | oracle 80.4, rr 43.2, hh_sym 80.4 |
| rotation_plusJ | `alpha_01 ∈ [-1,1]` | 99.8 | 45.2 | 61.9 | 61.9 | 61.9 | -51.8 | oracle 99.8, rr 49.6, hh_sym 64.0, lifts 4.4 ± 67 |
| misalign_only | point (`A = 0` inadmissible) | 98.7 | -99.2 | about -2800 | 98.2 | 98.7 | 98.7 | oracle 98.8, rr -100.7, hh_sym -960, lifts 98.8 |
| misalign_offset | point (`A = 0` inadmissible) | 65.5 | -14.7 | 43.1 | 61.7 | 65.5 | 65.5 | oracle 65.7, rr -14.7, hh_sym 42.7, lifts 65.5 |

(Differences of 1 to 4 points from the reported values are Monte Carlo error of the 300-pair population average
and the different handling of the nugget; the `hh_sym` value on `misalign_only` depends on how the non-PSD
covariance is projected and is meaningless either way.)

Predictions:

* **G1a.** In the rotation worlds each single restart of the rank-2 lift scores either about 99.8 or about -52
  (bimodal), never in between; `pi_minimax = pi_centre = hh_sym` at 62 to 64, identical across seeds.
* **G1b.** The measured risk of reuse equals the identified value computed from factual moments in all worlds
  (Theorem 2(2)) within Monte Carlo error.
* **G1c.** In the misalignment worlds `pi_minimax` equals the oracle within 0.3 points, whereas `hh_sym` fails;
  `lambda_min(T^)` is about -0.5 times the scale (the diagnostic that `A = 0` is inadmissible).
* **G1d.** The risk of every linear arm lies inside its computed identified interval; for the lifts in the
  rotation world the interval is wide and its two ends are the two modes.

### 9.3 Experiment G2: real cells with exact means (privileged pilot, minutes per cell, no network training)

Procedure (as in scratch `v7.py`): residuals `truth - mean over draws` on the scored coordinates, standardised;
all `K = 4` actions of every parent pooled as factual marginals (512 x 4 x 64 samples, 2048 distinct actions);
`psi = (1, a_axes / a_lim)` with the declared axes (hand: axes 0, 1); `T^` by `hh_moments`; set `S^_eta` with
`eta = 1.05 tau + 1e-3 scale`; evaluation of each rule from action 0 to actions 1..3 against the simulated
counterfactual residuals; score `100 (1 - loss / loss of blind rule)`. Also 8 bins as in the pipeline.

Pilot numbers (one bin):

| cell | `lambda_min(T^)/scale` | `tau/scale` | box of `S^_eta` (scaled `alpha_01, alpha_02, alpha_12`) | reuse | `L_sym` | minimax lift | centre lift | six single-restart rank-4 lifts |
|---|---|---|---|---|---|---|---|---|
| E1o_P | 0.003 | 0.000 | ±0.02, ±0.02, [-0.04, 0.03] | 49.3 | 74.0 | 81.7 | 81.8 | 81.7 to 81.8 |
| E1o_rd2 | -0.006 | 0.000 | [0, 0.02], [-0.01, 0.03], [-0.03, 0] | 61.6 | 79.2 | 85.5 | 85.6 | 85.5 to 85.6 |
| E2o_P | -0.041 | 0.031 | ±0.025, [-0.02, 0], [0.01, 0.03] | 50.6 | 74.8 | 81.7 | 81.8 | 81.9 |
| E2o_rd | -0.020 | 0.018 | all within ±0.015 | -100.4 | 94.0 | 93.5 | 94.0 | 94.3 |
| E2o_rd2 | -0.012 | 0.000 | [-0.11, 0.14], [-0.08, 0.03], [0.01, 0.03] | 63.9 | 73.6 | 74.6 | 74.5 | 74.2 to 74.4 |
| MIS_E2o | -0.769 | 0.062 | ±0.04, [-0.03, 0.01], [0.73, 0.76] | 51.0 | 80.0 | 93.3 | 93.9 | 94.9 to 95.0 |
| MIS_E2o_nooff | -1.502 | 0.025 | ±0.01, ±0.01, [1.48, 1.50] | -95.7 | 99.2 | 99.3 | 99.4 | 99.4 |

Predictions for the proper runs (these are the honest expectations; several are "no difference" predictions):

* **G2a (narrow sets explain when HH is safe).** On the gain(+offset) and misalignment cells the identified set
  has relative width below 0.1 in every coordinate, and all PI rules are within 1 point of HH except
  `pi_minimax` on `MIS_E2o` (pilot: 1.6 points below, because the least favourable world shrinks a true skew
  kernel). The paper's claim is then explanatory: HH is close to the oracle on these cells *because* the kernel is
  nearly point-identified, which the factual data themselves certify.
* **G2b (wider set with more drivers).** On `E2o_rd2` the set is an order of magnitude wider in `alpha_01`
  (pilot width 0.25), the single-restart lifts scatter across it (pilot sd of `alpha_01` 0.12, about the box
  width), yet the effect on risk is below 1 point. `E1o_rd2`, `E3o_rd2` to be checked; expectation: same.
* **G2c (`A = 0` inadmissible under misalignment).** `lambda_min(T^)` is strongly negative on the `MIS` cells
  (pilot -0.77 and -1.50) and near zero elsewhere; the estimated `alpha_12` box excludes zero.
* **G2d (reuse is identified).** For every cell and bin the measured exact-mean risk of reuse equals
  `tr C' - 2 tr K_s + tr M` computed from factual moments, within the bootstrap interval.
* **G2e (intervals).** For every bin, the exact-mean transport risk of each linear arm (HH lift, `pi_*`, reuse,
  blind, `L_sym`) lies in its identified interval computed over `S^_eta`; the pooled privileged kernel
  (regression of cross-world products, as in `v7.py`) lies in the box of `S^_eta` up to the estimation tolerance
  (pilot: inside on 5 of 7 cells, outside by less than 0.01 scaled units on `MIS_E2o_nooff` and `E2o_rd`).
* **G2f (where PI loses).** `pi_minimax` is expected to lose to HH by 1 to 2 points on `MIS_E2o`, and `L_sym`
  loses 6 to 15 points on cells with a strong identified skew part or informative skew transport (pilot: 74.0
  against 81.8 on `E1o_P`); `L_sym` should therefore be presented as the rule with a *certified* risk, not as a
  competitor.

Note: the privileged "pooled true BLUP" of the pilot is unstable when `M` is near-singular (it scored -118 on
`MIS_E2o_nooff` and 35 on `E2o_rd`); use `oracle_kernel*` of the pipeline as the oracle reference instead.

### 9.4 Experiment G3: the real pipeline (learned means, 8 bins)

Add to `cwk/pipeline.run_paper_arm` the arms `pi_minimax`, `pi_centre`, `pi_lsym` (same nugget selection as
`hh_binned_nug`), storing per bin `T^_b`, `tau_b`, `eta_b`, the box of `S^_b`, `rank(Gamma°_b)`, and the identified
interval of the integrated risk for `hh_binned_nug`, `rr_learned`, and the new arms. `HHModel` must keep the
per-bin moment dictionaries (it discards them now). Comparison of risks with intervals must use exact-mean
residuals (`cwk/posthoc._hh_nug_exact_mean` shows how) or subtract the mean-predictor term
`E||e(a') - L e(a)||^2` of Prop. ceiling, which the intervals do not contain.

Cells and seeds (3 seeds each): `E1o_P`, `E2o_P`, `E3o_P`, `E1o_rd2`, `E2o_rd2`, `E3o_rd2`, `MIS_E2o`,
`MIS_E2o_nooff`, `hand_affine100`, `E1_nu80_gain_iid50`, `UP_cup`. Data exist in `results/cwk/data`. Cost: the
mean predictor and the HH fit dominate (as in R2, a few minutes per seed-run with 2 threads); the SDPs add under a
minute per seed-run. Estimate: 33 seed-runs, about 2 to 3 hours on 4 cores.

Predictions: as G2a to G2f with wider sets (the tolerance `eta_b` is larger with 8 bins and learned means);
additionally

* **G3a (no harm).** On `UP_cup` and the other upstream cells all PI arms are within 1.5 points of `rr_learned`
  (the P5 criterion), and the identified `K_s` is within tolerance of `M` (the condition of Theorem 4(5) for reuse
  to be minimax holds approximately).
* **G3b (stability).** Across seeds the standard deviation of `pi_centre` is not larger than that of
  `hh_binned_nug` on any cell and is smaller on the `rd2` cells.
* **G3c (nonlinear arms).** `rc_eb_gmm` may fall below the lower end of the oracle-BLUP interval on the gated
  cells; this is not a violation (the interval is for linear rules).

### 9.5 Experiment G4: falsification of the basis (minutes)

On `hand_affine100` and `E1_nu50_gain_iid100`, for the bases `x`, `abs`, `x_x3`, `cubic` of
`pipeline.basis_features`: report `tau_b / eta_b` and the lack-of-fit F statistic against the union basis.
Prediction: the basis `(1, |x|)` is rejected on `hand_affine100` (its held-out factual likelihood is already
1.26 nats worse), `(1, x)` is not rejected on the hand cells and is marginally rejected on Ball-in-Cup. In the
synthetic `d = 1` worlds of R4 no basis is rejected (the ambiguity there preserves the factual moments).

### 9.6 Experiment G5 (recommended, new cells): gain plus rotate

The existing channel kinds compose a world in which the set is wide in a real simulator: per-axis `gain`
channels, one `rotate` channel, optionally the common `offset` (`r = 3` or `4`, `q = 3`, `d = 2`), on Ball-in-Cup
(`cells.info_channels` plus the `rotate` entry of `cells.misalign_cell`). Population predictions for the linear
analogue (`v6b.py`):

| world | box of `S` | oracle | reuse | minimax = `L_sym` | centre | worst lift |
|---|---|---|---|---|---|---|
| gains 1, rotate 1 | `alpha_12 ∈ [-0.5, 0.5]`, truth at 0.5 | 69.3 | -113.7 | 54.5 | 54.5 | 10.1 |
| gains 1, rotate 1, offset 0.5 (two axes) | all three coordinates open | 43.5 | -42.8 | 36.9 | 36.9 | -20.4 |
| gains 1, rotate 0.5, offset 0.5 | `alpha_12 ∈ [-0.375, 0.125]`, truth at 0.125 | 42.0 | -23.4 | 40.7 | 39.2 | -3.8 |

Prediction: single-restart lifts are spread between the oracle and the worst-lift value; `pi_minimax` is
seed-independent, above the mean single-restart lift, and below the oracle by the amount in the table. Cost per
new cell: about 20 minutes of simulation (as the other paper cells) plus the fits. Without these cells the paper
can claim an algorithm only on synthetic worlds; this should be decided before writing.

### 9.7 Experiment G6: coverage of the certified bound (minutes)

Re-run the simulation of `v8c.py` (Gaussian worlds, `q = d = 2`, ranks 2 to 4, `n ∈ {1000, 4000, 20000}`, 500
replications): coverage of the split-sample bound (target at least 95 %; pilot 93 to 95 % with 120 replications)
and its slack; the same on the R5 worlds with uniform drivers.

---

## 10. Numerical verification log

| claim | script | what was checked | outcome |
|---|---|---|---|
| Prop 1 (`K_s` symmetric, `D` skew) | `v1.py` | random worlds, 5 configurations | exact to 1e-15 |
| Thm 2 (symmetric rules identified; intervals) | `v1.py` | SDP inf = sup for symmetric `L` and reuse; non-degenerate interval containing the truth otherwise | holds |
| Thm 3 (duality) | `v1.py` | primal and dual optimal values | agree to 5 digits |
| Thm 4 (projection formula, saddle point) | `v1.py`, `v2.py` | SDP minimax value vs `R_+(L_sym) - dist^2`; worst-case risk of `L°`; perturbations of `L°`; brute-force min-max for `d = 2` | agree to 1e-5 |
| Thm 4(6) clip formula | `v2.py` | ranks 1 to 4, clipped and unclipped | agrees with SDP |
| Thm 1(4) contraction and eigenvalue forms | `v2.py` | endpoints from SDP | operator norm 1.0000 at both ends; eigenvalue formula equal |
| Thm 5 (`d = 2` midpoint; `d = 3` bounds) | `v2.py`, `v8.py` | regret equalised; `diam^2/4 <= r^2 <= 3 diam^2/8` | holds |
| Prop 3 certificate | `v9.py` | 100 random worlds | certificate holds iff set is a point (100/100) |
| Table 2 | `v3.py`, `v4.py` | 30 draws per configuration | no clean threshold |
| growth of the relaxed set | `v5.py` | widths for `eta` = 1e-6..1e-2 | linear, including pinned worlds |
| Prop 6 coverage | `v8c.py` | 120 replications x 4 settings | 93 to 95 % |
| Prop 7 inequality | `v8.py` | 3 random instances | holds |
| R5 worlds | `v6.py` | population values vs `results/paper/R5.md` | reproduces oracle, reuse, `hh_sym` within Monte Carlo error |
| real-cell pilot | `v7.py` | 7 cells, exact means, one bin | Section 9.3 |

Not verified numerically: Prop 2 (unknown `N`), Theorem 6(4) (asymptotic normality with clustered errors and
learned means), the Hölder rate in Theorem 6(3), Corollary 1 beyond the algebra, the fourth-cumulant remark.
Literature attributions marked [C] were written from memory and must be checked before citation (robust Wiener
filtering; minimax MSE and minimax regret under covariance uncertainty; Chebyshev-centre estimation; Pataki's rank
bound; Sturm's error bound; the Peres-Horodecki criterion; Jung's theorem; partial-identification inference).

---

## 11. H. Message and outline

**One sentence.** Factual data identify the symmetric part of the cross-action kernel and nothing else about it;
we characterise the remaining set exactly, show that the counterfactual risk of a linear transport rule depends on
it only through the skew part of the rule (so residual reuse and every symmetric rule have a risk computable from
factual data), and derive the minimax and minimax-regret rules, which replace the arbitrary factorisation of the
classical random-coefficient predictor by a convex program with certified risk bounds.

**Outline (about 28 pages main text).**

1. *Introduction* (2.5 pp). Problem; the three rules (reuse, BLUP, blind) and the fact that the BLUP needs a
   kernel the data do not determine; contributions as four numbered results (Theorems 1, 2, 4, 5 plus the
   algorithm); what is not claimed.
2. *Related work* (2 pp). Same-disturbance counterfactuals and cross-world correlation; random-coefficient
   prediction; partial identification and bounds on cross-world quantities; robust linear estimation and
   Chebyshev-centre estimators; matrix completion and partial transpose.
3. *Setting* (2 pp). Model, basis, linear rules, risk as a linear functional of `Gamma` (eq. 1.1), the
   identification lemma (current Prop. hh(a), (b)).
4. *The identified set* (4 pp). Theorem 1, Prop 1, Prop 3, the rotation and misalignment examples, Table 2,
   Prop 2 (unknown `N`).
5. *Risk bounds* (3 pp). Theorem 2, Theorem 3, the figure "identified interval against the skew part of `L`".
6. *Minimax and minimax-regret rules* (5 pp). Theorem 4', Theorem 4 with the `d = 2` closed form, Corollary 1
   (no basis), Corollary 2 (coherent lift), Theorem 5, the rotation example worked through.
7. *Estimation and inference* (3.5 pp). Algorithm 1, Theorem 6, Prop 6, computational cost.
8. *Robustness to the basis* (1.5 pp). Props 7 and 8.
9. *Experiments* (4.5 pp). G1 (synthetic, including gain-plus-rotate), G6 (coverage), G2/G3 (real cells: widths,
   intervals, comparison with HH and reuse), G4 (falsification), G5 if run. One table per question, not per run.
10. *Limitations* (1 p). Second moments and linear rules only; rank information unused; basis-level ambiguities
    (sign) invisible; Chebyshev centre approximate for `d >= 3`; narrow sets on the existing real cells.
11. *Conclusion* (0.5 p).

**Moves to supplementary material.** The registered protocol and its verdict table (P1 to P6); the EB family
(mixture, NPMLE, flow priors), Theorem headroom and the headroom experiments (R0, R2 ladder in `pi` and `r - d`);
Prop. sign and R4; Prop. ceiling and R6 (mean-predictor budget); the replication of the upstream study and the
dial `lambda`; the sealed cell; calibration and compute tables; all per-run tables. The main text keeps from the
current experiments only what tests the new theory.

**Risks for the submission.** (i) The abstract saddle point is classical; the novelty must be placed on Theorems
1, 2, 4 (structure specific to counterfactual transport) and on the certified bounds. (ii) On existing real cells
the new rule ties with HH; without the gain-plus-rotate cells the empirical section supports "explanation and
certification", not "a better predictor". (iii) No clean generic identification threshold exists; the paper should
present the certificate and the table, not a theorem that does not hold.
