# THEORY v2 (revision 2): counterfactual prediction under a partially identified cross-kernel

Design document for the rewrite of `paper_cf` (target: Machine Learning, Springer). It replaces Section 3 of the
current paper as the theoretical core. Tags: **[N]** new here, **[C]** classical (cite, do not claim), **[O]** open
or only observed numerically. Numerical checks are logged in Section 10 and belong in a reproducibility appendix,
not in the paper.

Scratch scripts (throwaway; re-implement cleanly, Section 9):
`/tmp/claude-0/-home-user-world-models/7a8731cc-5f08-5928-a11b-35b52e0811dc/scratchpad/` (`pi.py`, `v1`..`v9`,
`w1.py`, `w2.py`, `w3.py`, `g5_smoke.py`, `g5_hand.py`, `g5_pilot.py`; referee scripts in `review_v2/`).

---

## Changelog against revision 1 (referee review `internal/REVIEW_theory_v2.md`)

| must-fix | resolution |
|---|---|
| 1. "linear growth observed" was wrong | Replaced by **Prop 3(b) (stable point identification)**: `T ∩ V_- = {0}` iff (C1) and (C2'), with the linear bound `S_eta ⊂ Gamma_0 + (eta/c) Ball`. The referee's `sqrt(eta)` world is the case (C1), (C2) true and (C2') false (Prop 3(c)). Verified: slope 1.00 whenever (C2') holds, 0.50 in the counterexample (`w1.py`). **Thm 6** now has three regimes (Slater, stably pinned, general) and a rate for the rule; the stably pinned regime is the one of the real cells and is no longer vacuous. |
| 2. nugget in Algorithm 1 | Removed. The rule is the exact min-max over the relaxed set, computed by a joint SDP in `(L, Y)` that involves no matrix inverse (Section 7). `M(a)` is identified (`M = U T U^T`), so no lift-dependent regularisation is needed. Fresh noise: the paper's main version assumes `N` known (`N = 0` in the simulators, stated as assumption A2 on a par with the basis); the unknown-`N` set `Theta` (Prop 2, with its dual written out and verified) is implemented as the arm `pi_minimax_N` and reported as sensitivity. |
| 3. target under binning; scope of "certified" | New Section 1.2: the target is the **bin-averaged risk of the deployed predictor for bin-constant rules**. The theory is applied to residuals about a *fixed fitted mean*; the mean error is then a shared disturbance and, if it lies in the basis span, is covered exactly by every bound (augmented `Gamma~`). The part outside the span enters as a basis misspecification term (Prop 9). Certification uses a three-way split (mean / rule / certificate). The per-context oracle is stated to be a different object. |
| 4. Prop 6 text and G6 | Paragraph rewritten (the certificate is tight for symmetric rules; the slack reported before was sampling noise; `T^_2` notation fixed). G6 redesigned around rules with a non-identified risk (arbitrary lift, deliberately skew rule) in full-rank, boundary and `sqrt`-growth worlds, with identification and sampling slack reported separately. Pilot run (`w2.py`). |
| 5. Thm 1(2) | The "end of every interval" sentence and the extremality claim are deleted. |
| 6. classical results and Aronow-Green-Lee | Section 2 "Preliminaries" now holds the saddle-point lemma, the regret/Chebyshev lemma and conic duality, with named sources. New results come first in each later section. Section 2.3 states the relation to Aronow, Green and Lee (2014) and what differs. |
| 7. centre for `d >= 3` | The analytic centre is removed. `d = 2`: exact midpoint. `dim D <= 3`: Chebyshev centre by an inner/outer polyhedral sandwich with a certified bracket (verified, `w3.py`). The regret rule is restricted to these cases; all G5 cells have `d = 2`. |
| 8. basis (editor point 2) | New Section 6: the basis as a falsifiable assumption; **necessity** (Thm 7: with no cross-action restriction the blind rule is minimax for every `d`); identified set and minimax rule over a **union of candidate bases** (Prop 8; the sign ambiguity becomes part of the set); falsification (Prop 10); bounds as a function of misspecification size (Prop 9, with the gauge and factor-2 issues fixed). |
| 9. G5 decision and specification | G5 **will be run**. Four cells fixed in Section 9.6 (three Ball-in-Cup, one HandReach), expressed with existing channel kinds; simulator smoke tests passed; development-cohort pilot run; criteria with numbers stated before any evaluation run. |

Minor points of the review also addressed: Thm 5(4) phrased as `sup` over lift and world; Prop 2 `p = 0` uses the
PSD order interval; `M_theta > 0` or `M^+` stated; Table 2 labelled "observed"; the Pataki bound is no longer used
to argue that the rank cap is irrelevant.

---

## 0. What is new, what is classical, what turned out false

| item | status |
|---|---|
| Only the symmetric part of the cross-kernel `K(a',a)` is identified; the risk of a linear rule depends on the rest only through `<skew L, D>`; every symmetric rule (reuse, blind, `L_sym`) has a risk computable from factual data | **[N]**, the lead result (Prop 1, Thm 2) |
| Minimax rule = BLUP at `K_s + Proj_D(D*)`; minimax risk `R_+(L_sym) - dist_M(D*, D)^2`; dichotomy "symmetric equaliser / boundary BLUP"; exact conditions for reuse and blind | **[N]** (Thm 4); the abstract saddle point is **[C]** (Lemma P1) |
| Identified set = fibre of the partial transpose; gauge and contraction forms; stable point-identification certificate with a linear rate | **[N]** in this application, technically light (Thm 1, Prop 3) |
| Minimax regret = squared Chebyshev radius of `D(a',a)`; arbitrary lift costs up to 4 times more | instantiation **[N]** (Thm 5) of **[C]** (Lemma P2); used as a reading of Burer-Monteiro restarts |
| Dual certificates; plug-in oracle inequality in three regimes; split-sample upper confidence bound | **[N]** assembly of standard tools (Thm 3, Thm 6, Prop 6) |
| Basis: necessity theorem, union of bases, falsification, sensitivity | **[N]**, modest (Section 6) |
| "The minimax rule is a shrinkage of the BLUP towards a point determined by the symmetric parts" | true in the precise sense of Thm 4(2): support-function penalty on `skew L`, exactly zero once `D* ∈ D` |
| "`A = 0` is a natural default" | false: admissible iff `Gamma_S >= 0`; fails under misalignment |
| "Low rank pins the antisymmetric part below a threshold" | no clean threshold observed (Table 2) |
| "Point identification is stable" | true iff (C1) and (C2') (Prop 3(b)); otherwise the set can open like `sqrt(eta)` |
| "PI-BLUP beats HH on the existing real cells" | false: sets are narrow there and the rules tie. On the new gain-plus-rotate cells the development pilot shows equal mean accuracy and a large stability gain (Section 9.6); that, and certification, are the empirical claims |

---

## 1. Setting

### 1.1 Model and notation

`Y(a) = mu(a) + G(a) xi + nu`, `E xi = 0`, `Cov xi = I_r`, `Cov nu = N`, `xi ⟂ nu`; the action is independent of
`(xi, nu)` given the context `H`. Known basis `psi = (psi_0, ..., psi_p)`, `psi_0 = 1`, `G(a) = sum_q psi_q(a) B_q`.
`q = p + 1`, `n = q d`, `B = [B_0; ...; B_p]`, `Gamma = B B^T` with blocks `Gamma_jk = B_j B_k^T`.

* `u = psi(a)`, `v = psi(a')`, `U = u^T ⊗ I_d`, `V = v^T ⊗ I_d`; `C(a) = U Gamma U^T`, `K(a',a) = V Gamma U^T`,
  `M(a) = U Gamma U^T + N`.
* **(1.1)** `R(L; Gamma) = tr[(V - LU) Gamma (V - LU)^T] + tr[L N L^T] = <Q_L, Gamma> + tr L N L^T`,
  `Q_L = (V - LU)^T (V - LU)`: linear in `Gamma`, convex quadratic in `L`.
* Partial transpose `tau`: `(X^tau)_jk = (X_jk)^T`; `Pi_± = (id ± tau)/2`; `V_±` their ranges on symmetric
  matrices (orthogonal for the Frobenius product). `Gamma_S = Pi_+ Gamma`, `calA(A) = Pi_- Gamma`.
  `dim V_- = f = [q(q-1)/2][d(d-1)/2]`.
* `||X||_M^2 = tr(X M^{-1} X^T)`; `sym`, `skew` for `d x d` matrices; `J = [[0,-1],[1,0]]`.

Assumptions: **(A1)** products `psi_j psi_k` linearly independent on the action support; **(A2)** `N` known;
**(A3)** `M(a) > 0` (else use `M^+`; rules are determined on `range M` only); **(A4)** within a context bin the
executed and query actions are independent of `(H, xi, nu)`. Under A1 and A2 the factual second moments identify
exactly `Gamma_S` (current Prop. hh(a), (b)); `M(a) = U Gamma_T U^T` is identified even without A2, where
`Gamma_T` is `Gamma_S` with `N` added to the `(0,0)` block.

### 1.2 The target under context binning and with a fitted mean

`Gamma` depends on `H`. The rules of the paper are **bin-constant**: `L = L(b, a, a')` for a partition of the
contexts into bins `b`. Let `mu^` be a mean predictor fitted on an independent split and then held fixed, and
`e(H, a) = mu(H, a) - mu^(H, a)`. The deployed predictor is `mu^(H, a') + L rho~` with `rho~ = Y(a) - mu^(H, a)
= e(H, a) + G(H, a) xi + nu`, and its error against the target `mu(H, a') + G(H, a') xi` is
`[e(H, a') + G(H, a') xi] - L rho~`.

**Definition (target).** `R_b(L) := E[ || e(H,a') + G(H,a') xi - L rho~ ||^2 | H ∈ b, a, a' ]`, the bin-averaged
risk of the deployed predictor. All second moments are uncentred within the bin.

**Lemma 0 (exactness of the bin-level model) [N, elementary].** Assume A4 and that the mean error lies in the
basis span on the bin, `e(H, a) = sum_q psi_q(a) c_q(H)`. Then for every bin-constant `L`

`R_b(L) = R(L; Gamma~_b)`, `Gamma~_b := E[ B(H) B(H)^T + c(H) c(H)^T | H ∈ b ] >= 0`,

and the factual moments `E[rho~ rho~^T | a, b]` identify exactly `Pi_+ Gamma~_b` (plus `N`). So every statement
of Sections 3 to 7 holds for the deployed predictor with `Gamma~_b` in place of `Gamma`: the mean error is a
shared disturbance (the same `H` acts under `a` and `a'`) and is transported like any other.

*Proof.* `rho~ = U (B(H) xi + c(H)) + nu` and the target residual is `V (B(H) xi + c(H))`; `E[xi | H] = 0` kills
the cross term; A4 allows taking the expectation over `H` inside (1.1), which is linear in the coefficient
covariance. ∎

Consequences to state in the paper:

* *Scope of "certified".* A certified bound is a bound on `R_b(L)`, the risk of the deployed predictor, under
  (i) a single `mu^` independent of the data used for moments and certificates, (ii) A4, (iii) the basis
  assumption for the augmented loading. The component of `e` outside the basis span is a basis misspecification
  and enters through Prop 9 with `eps(a)^2 = E[ ||e_perp(H, a)||^2 | b ]`; it is not estimable from factual data
  without replicates (the simulator's 64 draws per parent give it, and that is privileged). No `o(n^{-1/4})`
  condition on the mean predictor is needed.
* *Protocol.* Three-way split of episodes for certified numbers: fold A fits `mu^`; fold B gives `T^`, the set
  and the rule; fold C gives the certificate. The existing pipeline (two-fold cross-fitted residuals for the
  moments, a model refitted on all data for deployment) does not satisfy (i); accuracy comparisons may keep it,
  certified numbers may not.
* *What the oracle is.* The per-context oracle `E_b[min_L R(L; Gamma(H))]` is at most the bin oracle
  `min_L R(L; Gamma~_b)` and is a different object; `oracle_kernel*` of the pipeline is the former. The
  identified set of `Gamma~_b` is wider than the per-context sets: pooling can open a set that is a single point
  in every context.

---

## 2. Preliminaries: classical results used (cite, do not claim)

### 2.1 Lemma P1 (robust linear prediction) [C]

Let a class of worlds share `c = tr C(a')` and `M > 0` and have cross-kernels in a bounded set `K`.

1. `min_L sup_{K ∈ K} R(L; K) = c - min_{K ∈ cl conv K} ||K||_M^2`, attained by the unique `L° = K° M^{-1}` with
   `K°` the minimum-norm element of `cl conv K`.
2. If the worlds are Gaussian, `L°` is minimax among all measurable functions of the factual outcome.
3. If `(c, K, M)` vary linearly over a compact convex `Theta` with `M_theta > 0` (or with `M^+` and the range
   condition), `min_L max_theta R = max_theta [c_theta - tr(K_theta M_theta^{-1} K_theta^T)]`, one SDP through
   the Schur complement.

*Proof sketch.* `R` is linear in `K` and strictly convex in `L`; Sion. For (2), write `K° = sum_i pi_i K_i`
(Carathéodory) and put the prior `pi` on those worlds: they share the law `N(0, M)` of `rho`, so the posterior is
the prior, the Bayes rule is `L° rho`, and its Bayes risk equals its maximum risk. ∎

Sources: robust Wiener filtering (Poor 1980; Verdú and Poor 1984; Kassam and Poor 1985); minimax MSE under
covariance uncertainty (Eldar, Ben-Tal and Nemirovski 2005); affine estimator / Gaussian least favourable prior
as a Nash equilibrium (Nguyen, Shafieezadeh-Abadeh, Kuhn and Mohajerin Esfahani 2023); Sion (1958). The
support-function-penalty reformulation used in Thm 4(2) is standard robust-optimisation duality (El Ghaoui and
Lebret 1997).

### 2.2 Lemma P2 (minimax regret and Chebyshev centre) [C]

With `Reg(L; K) = ||L M - K||_M^2`: `min_L max_{K ∈ K} Reg = r_M(conv K)^2`, attained at the Chebyshev centre,
which lies in `cl conv K` (projection onto a closed convex set does not increase any distance). In Gaussian
worlds every measurable rule has `sup Reg >= r_M^2 >= diam_M^2/4`, by the prior argument
`sup Reg >= E_pi ||K - K_pi||_M^2` and `max_pi E_pi ||K - K_pi||_M^2 = r_M^2`. Jung: `r^2 <= [k/(2(k+1))] diam^2`
in dimension `k`.

Sources: competitive minimax / regret under covariance uncertainty (Eldar and Merhav 2004); Chebyshev-centre
estimation and its SDP relaxation (Beck and Eldar 2007; Eldar, Beck and Teboulle 2008); the two-point bound is
Le Cam's; Jung (1901). Decision-theoretic precedent for minimax regret under partial identification: Manski
(2004, 2007), Stoye (2012).

### 2.3 Other tools and the closest prior work

Conic duality and uniqueness certificates in SDP (Alizadeh, Haeberly and Overton 1997); rank of extreme points
(Pataki 1998); Hölder error bounds with exponent `2^{-s}` (Sturm 2000; Sremac, Woerdeman and Wolkowicz 2021);
PSD completion (Grone et al. 1984; Laurent); positive partial transpose (Peres 1996; Horodecki et al. 1996);
partial identification and support-function inference (Manski 2003; Tamer 2010; Imbens and Manski 2004;
Chernozhukov, Hong and Tamer 2007; Beresteanu and Molinari 2008; Kaido, Molinari and Stoye 2019).

**Aronow, Green and Lee (2014)** is the closest analogue: in a randomised experiment the covariance of the two
potential outcomes is not identified, and they give sharp (Fréchet-Hoeffding) bounds on it from the two
marginal distributions, in order to bound the variance of the difference-in-means estimator (see also Heckman,
Smith and Clements 1997; Fan and Park 2010). What differs here:

1. *More is identified.* Their cross-world covariance is constrained only by the marginals. With a shared
   disturbance acting through a known basis over a continuum of actions, the **symmetric part of the cross-kernel
   is point-identified** and for scalar outcomes the whole kernel is; the unidentified object is a skew matrix
   that exists only for `d >= 2` (Prop 1).
2. *Kind of bound.* Theirs are distributional (coupling) bounds for a scalar binary-treatment covariance; ours
   are second-moment (PSD-completion) bounds for a matrix kernel indexed by pairs of actions. Without a basis our
   set degenerates to the Cauchy-Schwarz interval `[-kappa, kappa]` (current Prop. gauge), which is coarser than
   Fréchet-Hoeffding unless the marginals are Gaussian; this should be said.
3. *Use.* They produce a conservative variance for inference on an average effect. We use the set
   decision-theoretically for unit-level prediction: sharp risk intervals for every linear rule, the minimax
   rule, the minimax-regret rule and a lower bound for all rules.

A sentence connecting Thm 4(5) to the reuse-minimaxity result of Balestriero et al. (their separate-channel
family should satisfy `K_s = M`, `0 ∈ D`) is worth adding **after checking it against their definition**; not
checked here.

---

## 3. The identification structure

### Proposition 1 (what the factual laws identify in the cross-kernel) [N]

Assume A1, A2. For every world compatible with the factual second moments and every pair `(a, a')`:

**(3.1)** `K(a',a) = K_s(a',a) + D(a',a)`, `K_s := V Gamma_S U^T` symmetric and point-identified,
`D := V calA(A) U^T = sum_{j<k} w_jk A_jk` skew, `w_jk = psi_j(a') psi_k(a) - psi_k(a') psi_j(a)`.

So `sym K(a',a)`, `tr K(a',a)`, `M(a)` and `C(a')` are identified, and the skew part ranges over

**(3.2)** `D(a',a) = { sum_{j<k} w_jk A_jk : Gamma_S + calA(A) >= 0 } ⊂ Skew(d)`,

compact, convex, of dimension at most `d(d-1)/2`, and `{0}` if `a' = a` or `d = 1`. For `d = 2`,
`D(a',a) = [delta_-, delta_+] J`.

*Proof.* For `tau`-even symmetric `X`, `X_kj = X_jk = X_jk^T`, so `V X U^T = sum v_j u_k X_jk` is symmetric; for
`tau`-odd `X`, `X_jj = 0`, `X_kj = -X_jk`, which gives the skew sum; `U X U^T = 0`. ∎

### Theorem 1 (identified set) [N in this application]

Assume A1, A2; `Gamma_0` true, `Gamma_S = Pi_+ Gamma_0`.

1. A matrix is the coefficient covariance of a world with the same factual second-moment function iff it lies in
   `S = { Gamma >= 0 : Pi_+ Gamma = Gamma_S }`; with at most `r` drivers, in `S_r = S ∩ {rank <= r}`. For Gaussian
   worlds the factual laws coincide on `S`, so the set is sharp; otherwise it is sharp for second moments and an
   outer set for the laws.
2. `S` is a compact spectrahedron with `f` free parameters (`||Gamma||_F <= tr Gamma_S`).
3. *(Gauge.)* If `Gamma_c ∈ S` is positive definite,
   `S = { Gamma_c + X : X ∈ V_-, lambda_min(Gamma_c^{-1/2} X Gamma_c^{-1/2}) >= -1 }`.
4. *(`p = 1`.)* With `Gamma_00, Gamma_11 > 0`: `A ∈ S` iff `||Gamma_00^{-1/2}(S_01 + A)Gamma_11^{-1/2}||_op <= 1`.
   For `d = 2` an interval `[alpha_-, alpha_+]`, with `alpha_+ = -1/lambda_min(F~)`, `alpha_- = -1/lambda_max(F~)`,
   `F~ = Gamma_S^{-1/2}(E ⊗ J)Gamma_S^{-1/2}` when `Gamma_S > 0`.
5. *(Mirror world; zero completion.)* `Gamma_0^tau ∈ S` iff `Gamma_0^tau >= 0` (positive partial transpose).
   `A = 0` is admissible iff `Gamma_S >= 0`. Drivers with fixed directions (`b_i = c_i ⊗ g_i`) give
   `Gamma_0^tau = Gamma_0`. In general `Gamma_S` is not PSD: the one-driver misalignment world
   (`B_1 = e_2`, `B_2 = -e_1`) has `lambda_min(Gamma_S) = -1/2`.
6. *(Rank cap.)* Bounds over `S` are valid for `S_r` and sharp for it iff the extremiser found has rank `<= r`
   (reported by the algorithm). Pataki's bound `rho(rho+1)/2 <= m = n(n+1)/2 - f` is weak here (rank 3 for
   `n = 4`, 5 for `n = 6`) and is not used to dismiss the rank cap: with a known small number of drivers `S` can
   be strictly larger than `conv S_r`, and the paper says so.

*Proof.* (1) A1 and A2 make the moment map injective on `tau`-even parts; `Gamma >= 0` iff `Gamma = B'B'^T`.
(2) `Pi_+` preserves the trace. (3) congruence. (4) Schur complement. (5) `Pi_+(Gamma^tau) = Pi_+ Gamma`. ∎

### Proposition 2 (unknown fresh-noise covariance) [N]

Drop A2. The identified set of `(N, Gamma)` is
`Theta = { (N, Gamma_T - E_00 ⊗ N + X) : N >= 0, X ∈ V_-, Gamma_T - E_00 ⊗ N + X >= 0 }`, convex and compact, with
`N <= T_00 - Gamma_{0R} Gamma_{RR}^+ Gamma_{R0}`. The kernel is `K = K_T - N + D`, `M(a) = U Gamma_T U^T` stays
identified, and

`R(L; N, Gamma) = <Q_L, Gamma_T + X> + tr[ N (L + L^T - I) ]`.

*Dual (written out).* For fixed `L`,

**(3.3)** `max_Theta R(L; .) = inf { <Y, Gamma_T> : Y = Y^tau, Y >= Q_L, Y_00 >= L^T L }`,

where `Y_00` is the `(0,0)` block: the constraint `N >= 0` contributes the extra block inequality. Lemma P1(3)
applies (`M` fixed, `(c, K)` linear in `(N, X)`); Thm 4 does not (it needs `K_s` fixed). With unknown `N` the risk
of reuse varies by `tr N` over `Theta`, and for `p = 0` the kernel ranges over the order interval
`{0 <= K <= T_00}` and the blind rule is minimax: the classical "shared or fresh" indeterminacy.

*Proof.* Substitute in (1.1) with `(V - LU)(e_0 ⊗ I) = I - L`. For the dual, maximise
`<Q_L, Gamma> + <L^T L, N>` subject to `Gamma >= 0`, `N >= 0`, `Pi_+ Gamma + E_00 ⊗ N = Gamma_T`; the multiplier
`Y` of the equality is `tau`-even, and finiteness of the suprema over `Gamma` and `N` gives the two inequalities.
`Y = cI` is strictly feasible, so there is no gap. ∎

(3.3) checked numerically: primal and dual agree to 5 digits in three configurations (`w1.py`).

### Proposition 3 (point identification: certificate, stability, and its failure) [N]

Let `Gamma_0 = B B^T`, `Ker = ker Gamma_0 ≠ {0}`, `P` the projector on `Ker`, and
`T = { W symmetric : P W P >= 0 }` the tangent cone of the PSD cone at `Gamma_0`. Conditions:

* **(C1)** there is a `tau`-even `Omega >= 0` with `Omega Gamma_0 = 0`, positive definite on `Ker`;
* **(C2)** `{ X ∈ V_- : X Ker = 0 } = {0}` (equivalently `Z -> Pi_+(B Z B^T)` is injective);
* **(C2')** `{ X ∈ V_- : P X P = 0 } = {0}` (implies C2).

(a) *(Certificate.)* (C1) and (C2) imply `S = {Gamma_0}`.

(b) *(Stable point identification.)* `T ∩ V_- = {0}` **iff** (C1) and (C2') hold. In that case, with
`c := min{ ||Pi_+ W||_F : W ∈ T, ||W||_F = 1 } > 0`,

**(3.4)** `S_eta(Gamma_S) := { Gamma >= 0 : ||Pi_+ Gamma - Gamma_S||_F <= eta } ⊂ Gamma_0 + (eta / c) Ball_F` for all `eta >= 0`.

(c) *(Fragile point identification.)* If (C1) and (C2) hold and (C2') fails, `S` is a single point but the relaxed
set can have width of order `eta^{1/2}`; this occurs (`q = d = 2`, rank 2, `Ker` isotropic for the `tau`-odd
generator).

*Proof.* (a) For `Gamma = Gamma_0 + X ∈ S`: `<Omega, X> = 0`, so `<Omega, Gamma> = 0`, so `Gamma Omega = 0`,
so `Gamma` vanishes on `Ker`, so `X Ker = 0`, so `X = 0` by (C2). (b) "If": for `W ∈ T ∩ V_-`,
`0 = <Omega, W> = <Omega, P W P>` with `P W P >= 0` and `Omega > 0` on `Ker` gives `P W P = 0`, hence `W = 0` by
(C2'). "Only if": (C2') is immediate since `P X P = 0` puts `X` in `T`. The subspace
`{ P X P : X ∈ V_- }` of symmetric operators on `Ker` meets the PSD cone only at zero (if `P X P >= 0` then
`X ∈ T ∩ V_-`, so `X = 0`), hence its orthogonal complement contains a positive definite `Y` (theorem of the
alternative for the PSD cone); `Omega = P Y P` is orthogonal to `V_-`, i.e. `tau`-even, which is (C1). The bound:
`Gamma >= 0` implies `W = Gamma - Gamma_0 ∈ T` (`x^T W x = x^T Gamma x >= 0` on `Ker`); `||Pi_+ W|| <= eta`;
`T ∩ {||W|| = 1}` is compact and `Pi_+ W ≠ 0` on it, so `c > 0`, and `T` is a cone. (c) A `tau`-odd direction in
the tangent space of the rank-`r` face costs second order only. ∎

Numerical status: in 48 random worlds, the set was a point exactly when (C1) and (C2') held, and then the
log-slope of the width in `eta` was 1.00 (32 pinned worlds; 0.97 in two); in the misalignment world slope 1.00;
in the referee's construction (C1), (C2) hold, (C2') fails, slope 0.50 (`w1.py`, `review_v2/check2.py`). The
constant `c` is not computed by the algorithm (it is a non-convex minimum); the algorithm reports the widths of
`S_eta` directly.

Corollary: current Prop. hh(e) (rank-one diagonal blocks) is a case of (a). Per context, the gain(+offset) and
misalignment cells are point-identified.

**Table 2 [O, observed only].** Fraction of random Gaussian `B` (`n x r`) with `S` a single point (30 draws):
(2,2): `r = 1` always, `r = 2` about 0.8, `r >= 3` never; (3,2): `r <= 2` always, `r = 3` 17/30, `r >= 4` never;
(2,3): `r <= 2` always, `r = 3` 13/30; (3,3): `r <= 3` always, `r = 4` 12/30; (4,3): `r <= 4` always, `r = 5`
23/30. No rank threshold was found in the middle range; we give the certificate, not a threshold theorem.

*Remark (higher moments) [O].* With independent non-Gaussian drivers the fourth cumulant identifies the
projection of `sum_i kappa_i b_i^{⊗4}` onto `Sym^4(R^q) ⊗ Sym^4(R^d)`; we expect this to pin `A` generically but
do not prove it. Kept as a remark.

---

## 4. Risk bounds

### Theorem 2 (risk under partial identification) [N]

Assume A1 to A3. For all `L` and all `Gamma ∈ S`, with `D = D_Gamma(a',a)`:

**(4.1)** `R(L; Gamma) = R_+(L) - 2 <skew L, D>`, `R_+(L) = tr C(a') - 2 <sym L, K_s> + tr(L M L^T)`.

1. *(Point-identified risks.)* The risk of `T_L` is point-identified iff `skew L ⟂ span(D - D)`. **Every symmetric
   rule has a point-identified risk**: reuse, `tr C(a') - 2 tr K_s + tr M`; blind, `tr C(a')`; and the best
   symmetric rule `L_sym`, the unique symmetric solution of

   **(4.2)** `L M + M L = 2 K_s`, with `R_+(L_sym) = tr C(a') - <L_sym, K_s>`.

   If `D(a',a)` has nonempty interior in `Skew(d)`, no other rule has.
2. *(Sharp interval.)* The risks compatible with the factual second moments form the interval
   `[R_+(L) - 2 h_D(skew L), R_+(L) + 2 h_D(-skew L)]`, `h_D` the support function; every value is attained in `S`.
   Each end is one SDP, `max/min_{S} <Q_L, Gamma>`.
3. *(`d = 2`.)* With `skew L = l J`: `R_+(L) - 4 l [delta_-, delta_+]`.
4. *(Integrated risk.)* For a family `{L(a,a')}` and a query distribution `pi`, the identified interval of
   `E_pi R` is `[-h_S(-Qbar), h_S(Qbar)]` (+ noise term), `Qbar = E_pi Q_L`: one SDP per end for the whole family.

*Proof.* `<L, K> = <sym L, K_s> + <skew L, D>`; `M`, `C(a')` depend on `Gamma_S` only; linearity and connectedness
of `S`. For (4.2) minimise the strictly convex `R_+` over symmetric matrices;
`tr(L M L) = <L, sym(LM)> = <L, K_s>`. ∎

### Theorem 3 (dual form: bounds that are factual moments) [N assembly]

For symmetric `Q >= 0`:

**(4.3)** `max_{Gamma ∈ S} <Q, Gamma> = inf { <Y, Gamma_S> : Y >= Q, Y = Y^tau }`,

attained if `S` has a positive definite element. For **any** feasible `Y`, and whatever further restrictions the
true world satisfies (rank cap, non-Gaussian structure),

**(4.4)** `R(L; Gamma_0) <= <Y, Gamma_S> + tr L N L^T`.

Relaxed set `S_eta(T)`: dual `inf { <Y, T> + eta ||Y||_F : Y >= Q, Y = Y^tau }`. Unknown `N`: (3.3), and then
`R(L; N_0, Gamma_0) <= <Y, Gamma_T>` for every `Y` feasible in (3.3), a bound that does not involve `N`.

*Proof.* Conic duality; `Y = cI` is strictly dual feasible. (4.4): `<Q, Gamma_0> <= <Y, Gamma_0> = <Y, Pi_+ Gamma_0>`. ∎

---

## 5. Minimax and minimax-regret rules

### Theorem 4 (structure of the minimax rule) [N]

Assume A1 to A3, `L_sym` from (4.2), and define the **virtual skew kernel** `D* := L_sym M - K_s ∈ Skew(d)`.

1. *(Pythagoras.)* For all skew `D` and all `L`:
   `tr C(a') - ||K_s + D||_M^2 = R_+(L_sym) - ||D - D*||_M^2` and
   `R(L; D) = R_+(L_sym) - ||D - D*||_M^2 + ||L M - K_s - D||_M^2`.
2. *(Minimax rule.)* `L° = (K_s + D°) M^{-1}`, `D° = Proj^M_{D(a',a)}(D*)`, and

   **(5.1)** `min_L max_{S} R = R_+(L_sym) - dist_M(D*, D(a',a))^2`;

   equivalently `L° = argmin_L { R_+(L) + 2 h_D(-skew L) }`. By Lemma P1(2) `L°` is minimax among all measurable
   rules in Gaussian worlds, also for the rank-capped class with `conv` of its kernels.
3. *(Dichotomy.)* `L°` is symmetric iff `D* ∈ D(a',a)`, and then `L° = L_sym`, an equaliser whose risk is the same
   in every admissible world. Otherwise `L°` is the BLUP of a boundary world. If `S` is a point, `L°` is the
   oracle BLUP.
4. *(Oracle interval.)* The oracle BLUP risk ranges over
   `[R_+(L_sym) - max_{D ∈ D} ||D - D*||_M^2, R_+(L_sym) - dist_M(D*, D)^2]`.
5. *(Classical rules.)* A symmetric `L` is minimax iff `L = L_sym` and `D* ∈ D`. Reuse is minimax over `S` iff
   `K_s(a',a) = M(a)` and `0 ∈ D(a',a)` (iff `M ∈ K_s + D`); the blind rule iff `K_s = 0` and `0 ∈ D`. In general
   `R(reuse) - minimax risk = ||(I - L_sym) M^{1/2}||_F^2 + dist_M(D*, D)^2`.
6. *(`d = 2`.)* `delta* = (X_12 - X_21)/tr(M^{-1})`, `X = K_s M^{-1}`; `delta° = clip(delta*, delta_-, delta_+)`;
   `L° = (K_s + delta° J) M^{-1}`; minimax risk `R_+(L_sym) - (delta* - delta°)^2 tr M^{-1}`.

*Proof.* (1) `K_s + D = L_sym M + (D - D*)`; `sym(L_sym M) = K_s` makes `D*` skew; the cross term
`<L_sym, D - D*>` vanishes (symmetric against skew); `tr(L_sym M L_sym) = <L_sym, K_s>`. (2) Lemma P1 and (1);
the penalised form is the maximum of (4.1). (3) If `(K_s + D) M^{-1}` is symmetric it solves (4.2). (5) symmetric
rules have constant risk on `S` and the minimax rule is unique. (6) one-dimensional projection. ∎

Independent check by the referee: a joint SDP in `(L, Y)` not using this structure matches (5.1) to 1e-6 in nine
configurations.

### Corollary 2 (integrated risk: one coherent lift) [N]

`min_{L(.)} max_S E_pi R = max_{Gamma ∈ S} E_pi[tr C(a') - ||K_Gamma(a',a)||_{M(a)}^2]`, attained by the BLUPs of
one least favourable `Gamma°`: the Hildreth-Houck predictor with the Burer-Monteiro factorisation replaced by a
convex program. The integrated value is at most the average of the pointwise values (5.1).

### Theorem 5 (regret; instantiation of Lemma P2) [N as instantiation]

1. `min_L max_S Reg = r_M(D(a',a))^2`, attained by `L_c = (K_s + D_c) M^{-1}`, `D_c ∈ D` the Chebyshev centre.
2. In Gaussian worlds every measurable rule has `sup_S Reg >= r_M(D)^2 >= diam_M(D)^2/4`: no procedure and no
   amount of factual data removes this regret.
3. `d = 2`: `D_c` is the midpoint and `r_M^2 = (delta_+ - delta_-)^2 tr(M^{-1})/4`.
4. *(Arbitrary lift.)* `sup_{lift ∈ S} sup_{world ∈ S} Reg(BLUP of the lift; world) = diam_M(D)^2`, between
   `2(k+1)/k` and 4 times the minimax regret (`k = dim D`; exactly 4 for `d = 2`). This is the reading of
   Burer-Monteiro restarts: each restart is an arbitrary element of `S_r`.
5. *(Minimax-risk rule.)* `r_M^2 <= max_S Reg(L°) = max_{D ∈ D} ||D - D°||_M^2 <= diam_M^2`; if `D* ∈ D` the
   regret of `L_sym` in world `D` is `||D - D*||_M^2`.
6. *(Computing the centre.)* For `k = dim D <= 3` (all `d <= 3`): from support points `y_i` of `D` in `N_dir`
   directions (one SDP each) form the inner polytope `conv{y_i}` and the outer polytope of the supporting
   half-spaces. The minimum enclosing balls (SOCP; vertices of the outer polytope by half-space intersection)
   give a **certified bracket** `r_in^2 <= r_M(D)^2 <= r_out^2`, and the inner centre has worst-case regret at
   most its largest distance to the outer vertices. For `k > 3` no centre is offered.

Checked: `d = 3`, `q = 2`: the bracket closes to 5 digits with 100 directions (`r_in^2 = r_out^2 = 2.01875` and
`1.27974` in two worlds; with 30 directions `[2.019, 2.467]`), `w3.py`.

The rotation example of the current paper is the case `delta ∈ [-|a'-a|, |a'-a|]`, `tr M^{-1} = 2/(1+a^2)`:
`diam_M^2 = 8(a'-a)^2/(1+a^2)`, `r_M^2 = 2(a'-a)^2/(1+a^2)`.

---

## 6. The basis as an assumption (editor point 2)

The paper's position: some restriction linking the loadings across actions is **necessary** (Thm 7); the basis
is one such restriction, stated as a modelling assumption that is **falsifiable** from factual data (Prop 10);
uncertainty about which basis holds is handled by taking the **union** over candidates (Prop 8); and
misspecification of size `eps` degrades every bound by an explicit amount (Prop 9).

### Theorem 7 (necessity of a cross-action restriction) [N, small; extends current Prop. gauge to all `d`]

Let the loadings at two actions `a ≠ a'` be otherwise unrestricted and `r >= 2`. The worlds
`G~(.) = G(.) R(.)`, `R` a continuous `SO(r)`-valued field, have the same factual laws (Gaussian case) and
cross-kernels `{ G(a') Q G(a)^T : Q ∈ SO(r) }`, whose convex hull contains 0. Hence, for every outcome dimension
`d`, the blind rule is minimax among all measurable rules with risk `tr C(a')`, every rule that uses the factual
outcome has a strictly larger worst-case risk, and the minimax regret is the squared Chebyshev radius of
`conv{ G(a') Q G(a)^T }`, which no data reduce. Whatever makes the factual outcome useful is therefore an
assumption not obtained from the factual laws; the question is only which one and whether it can be refuted.

*Proof.* Signed diagonal matrices with an even number of `-1` average to 0, so `0 ∈ conv SO(r)`; Lemma P1(2).
Strictness: `L°` is unique. ∎

### Proposition 8 (union of candidate bases) [N]

Let `psi^1, ..., psi^m` be candidate bases, each satisfying A1, and `S^i`, `K_s^i`, `D^i` the corresponding
objects. `M(a)` and `tr C(a')` are the same for all candidates (they are factual moments). The set of worlds
compatible with the factual second moments and with *some* candidate has kernels
`K_union(a',a) = ∪_i ( K_s^i + D^i(a',a) )`, and:

1. the worst-case risk of `T_L` is `max_i Rbar^i(L)`; the best-case is `min_i` of the per-basis lower ends;
2. the minimax rule is `L° = K° M^{-1}` with `K°` the minimum-`||.||_M`-norm point of `conv K_union` (Lemma P1),
   computed by the convex program
   `min_{L, t, Y^1..Y^m} t` s.t. `<Y^i, Gamma_S^i> + tr L N L^T <= t`, `Y^i >= Q_L^i`, `Y^i = (Y^i)^tau`;
3. the minimax regret is `r_M(conv K_union)^2 >= max_{i,j} dist_M(K_s^i + D^i, K_s^j + D^j)^2 / 4`
   (distance between the two kernel sets; symmetric and skew parts are not `M`-orthogonal, so this is not
   simply the distance of the symmetric parts);
4. for nested candidates `psi ⊂ psi^+` (both with A1), `S^psi ⊂ S^{psi+}` and the union is the larger set.

So no basis has to be selected: candidates that the factual data do not refute are all kept, and the bounds
widen accordingly. The sign ambiguity of current Prop. sign is the case `{(1, x), (1, |x|)}`: the two candidates
have the same factual moments and different `K_s` on cross-zero pairs, and (3) is the price.

*Proof.* The risk is linear in the kernel and `(c, M)` are common, so Lemma P1 and P2 apply to the union; the
program is the epigraph form with one dual certificate (Thm 3) per candidate; (3) by the two-point bound. ∎

### Proposition 9 (bounds as a function of the misspecification size) [N]

Let the true residual be `rho = [G_psi(a) + E(a)] xi + nu` with `G_psi(a) = sum_q psi_q(a) B_q` **for the same
disturbance `xi`** (so no gauge freedom enters), `Gamma = B B^T`, `eps(a) = ||E(a)||_F`, and analogously at
`a'`. (With a fitted mean, `eps(a)^2` also contains `E ||e_perp(H, a)||^2`, Section 1.2.) Then for every `L`

**(6.1)** `| sqrt(R~_sig(L)) - sqrt(R_sig(L; Gamma)) | <= eps(a') + ||L||_op eps(a)`, `R_sig = R - tr L N L^T`.

Let `T~` be the population limit of the moment regression, `lambda = lambda_min(E[phi phi^T])` for the product
features, `eps_bar = sup_a eps(a)`, `g_bar = sup_a ||G_psi(a)||_F`. Then
`||Pi_+ Gamma - T~||_F <= eta_basis(eps_bar) := lambda^{-1/2}(2 g_bar eps_bar + eps_bar^2)` (the Frobenius norm of
the `tau`-even matrix is at most the norm of the regression coefficient vector, whose off-diagonal entries are
`2 sym Gamma_jk`, so the inequality holds without an extra factor), and

**(6.2)** `R~(L) <= B_eps(L) := ( sqrt( Rbar_{eta_basis(eps)}(L) - tr L N L^T ) + eps(a') + ||L||_op eps(a) )^2 + tr L N L^T`.

*Use.* `eps` is not known, so (6.2) is reported as a **sensitivity curve** `eps -> B_eps(L)`, with the breakdown
value `eps*` at which the bound for the PI rule reaches the (point-identified) risk of reuse or of the blind
rule: "the conclusion that transport beats reuse survives any misspecification below `eps*`".

*Proof.* `sqrt(R_sig) = ||G(a') - L G(a)||_F`; triangle inequality; least-squares coefficients satisfy
`||coef|| <= lambda^{-1/2} ||f||_{L^2}`. ∎

### Proposition 10 (falsification) [N]

Under the basis assumption (i) `a -> E[rho rho^T | a]` lies in the span of the products and (ii) `T` is
completable: `tau_stat(T) := min_{Gamma >= 0} ||Pi_+ Gamma - T||_F = 0`, which is strictly stronger than
`M(a) >= 0` on the support. Reject a candidate if the lack-of-fit statistic against the union of candidate
products is significant, or if `tau_stat(T^) > eta_n(delta)` (level at most `delta`). A candidate that changes no
factual second moment cannot be rejected; it stays in the union of Prop 8. Among non-rejected nested candidates
the smallest is chosen for the point estimate and the union for the bounds; held-out factual likelihood can rank
candidates but cannot separate moment-equivalent ones.

Pilot (privileged exact means, one bin): `tau_stat/scale` = 0.000 (`E1o_P`, `E1o_rd2`, `E2o_rd2`), 0.018
(`E2o_rd`), 0.031 (`E2o_P`), 0.025 (`MIS_E2o_nooff`), 0.062 (`MIS_E2o`); no sampling distribution computed.

---

## 7. Estimation, inference and the algorithm

Data in one bin: `n` transitions with residuals about the fixed `mu^` (Section 1.2). `T^`: least squares of
`rho~ rho~^T` on the products, minus `N` on the `(0,0)` block (known-`N` mode). Relaxed set
`S^_eta = { Gamma >= 0 : ||Pi_+ Gamma - T^||_F <= eta }`; `Rbar_n(L) = max_{S^_eta} R(L; .)`;
`L^ = argmin_L Rbar_n(L)`; `V^ = Rbar_n(L^)`. Population analogues over `S`: `Rbar`, `L°`, `V`.
`E_n = { ||T^ - Gamma_S||_F <= eta }`.

**The rule is computed without any inverse or nugget:** by Thm 3,

**(7.1)** `(L^, Y^) = argmin_{L, Y} <Y, T^> + eta ||Y||_F + tr L N L^T` s.t. `Y = Y^tau`, `[[Y, (V - LU)^T],[V - LU, I_d]] >= 0`,

one SDP per query pair (an `(n + d)`-dimensional LMI). This is exactly `min_L max_{S^_eta} R`. The nugget of the
current HH arm regularised the covariance implied by an arbitrary lift; here `M` is the identified factual
covariance and the relaxation `eta` plays the statistical role.

### Theorem 6 (plug-in guarantee) [N assembly]

1. *(Coverage, uniform.)* On `E_n`: `Gamma_0 ∈ S ⊂ S^_eta`, so for all `L` and all pairs
   `R(L; Gamma_0) <= Rbar(L) <= Rbar_n(L)`; the true risk of the plug-in rule is at most `V^`.
2. *(Regime I: `S` contains a positive definite matrix.)* With `Y*_L` an optimal certificate of (4.3):
   `0 <= Rbar_n(L) - Rbar(L) <= 2 eta ||Y*_L||_F`, `Rbar(L^) <= V^ <= V + 2 eta ||Y*_{L°}||_F`, and
   `||(L^ - L°) M^{1/2}||_F^2 <= Rbar(L^) - V <= 2 eta ||Y*_{L°}||_F`. This regime means a full-dimensional set; it
   does **not** cover the existing real cells.
3. *(Regime II: stably point-identified, (C1) and (C2').)* With `c` from Prop 3(b) and `L*` the oracle BLUP:
   `0 <= Rbar_n(L) - R(L; Gamma_0) <= 2 eta ||Q_L||_F / c`,
   `R(L^; Gamma_0) <= V^ <= R(L*; Gamma_0) + 2 eta ||Q_{L*}||_F / c`, and
   `||(L^ - L*) M^{1/2}||_F^2 <= 2 eta ||Q_{L*}||_F / c`. The plug-in rule converges to the **oracle** BLUP, at
   rate `eta` in risk and `eta^{1/2}` in the rule. This is the regime of the gain(+offset) and misalignment cells
   per context.
4. *(Regime III: general.)* `Rbar_n -> Rbar`, `V^ -> V` as `eta -> 0` on `E_n`, with the Hölder rate
   `O(eta^{2^{-s}})`, `s` the singularity degree; the exponent 1/2 is attained (Prop 3(c)).
5. *(Choice of `eta`.)* With iid episodes, finite fourth moments and `E[phi phi^T] > 0`,
   `sqrt(n)(T^ - T) -> N(0, Sigma)` (cluster-robust by episode), and
   `eta_n(delta) = sqrt(chi^2_{m,1-delta} lambda_max(Sigma^)/n)` gives `P(E_n) -> >= 1 - delta`. With the fixed
   `mu^` of Section 1.2 the target of `T^` is the moment matrix of the augmented model and no condition on the
   mean predictor is needed.

*Proof.* (1) inclusions. (2) By the relaxed dual,
`Rbar_n(L) <= <Y*_L, T^> + eta ||Y*_L|| + tr L N L^T <= Rbar(L) + 2 eta ||Y*_L||` on `E_n`; then
`V^ <= Rbar_n(L°)`. `Rbar(L) - tr(L M L^T)` is convex (a maximum of affine functions; `M` is constant on `S`), so
at the minimiser `Rbar(L) >= V + ||(L - L°) M^{1/2}||_F^2`. (3) On `E_n`,
`S^_eta ⊂ S_{2 eta}(Gamma_S) ⊂ Gamma_0 + (2 eta/c) Ball` by (3.4), and `Gamma -> <Q_L, Gamma>` is
`||Q_L||_F`-Lipschitz; `R(L^; Gamma_0) - R(L*; Gamma_0) = ||(L^ - L*) M^{1/2}||_F^2` and
`R(L^; Gamma_0) <= V^ <= Rbar_n(L*)`. (4) `eps`-optimal certificates and Sturm's bound. (5) delta method. ∎

### Proposition 6 (split-sample certificate) [N, simple]

On one part of the data fix a rule `L` and a `tau`-even `Y >= Q_L` (any; for instance from (7.1)). On an
independent part let `T^raw_2` be the moment regression **without** subtracting `N`, and
`theta^ = <Y, T^raw_2> - <Y_00, N> + tr L N L^T`, a linear functional of `T^raw_2`, with cluster-robust standard
error `se^`. Then `P( R(L; Gamma_0) <= theta^ + z_{1-delta} se^ ) -> >= 1 - delta`, with no condition on the rank
of `Gamma_0`, on the interior of `S`, or on a rank cap. In unknown-`N` mode take `Y` feasible for (3.3) and
`theta^ = <Y, T^raw_2>`; `N` is not needed.

It is a one-sided bound for one fixed rule; it is not a confidence set for the identified set, and it bounds the
risk of the deployed predictor only in the sense of Section 1.2.

*Proof.* (4.4) is deterministic for fixed `(L, Y)`; `theta^` is asymptotically normal around `<Y, Gamma_S> + tr L N L^T`. ∎

**What the first simulation did and did not show.** In revision 1 the rule was the plug-in minimax rule, which is
usually the symmetric equaliser `L_sym`; its risk is point-identified, so the certificate is tight in population
(identification slack 0.000) and the reported coverage only confirmed a CLT for a linear functional. The "slack"
quoted there was the sampling term relative to a small true risk. The redesigned pilot (`w2.py`, `q = d = 2`,
`n = 4000`, 100 replications, nominal 95 %) separates the two sources:

| world | rule | coverage | identification slack (median) | sampling slack (median) |
|---|---|---|---|---|
| full rank | plug-in minimax | 98/100 | 0.000 | 0.44 |
| | BLUP of an extreme lift | 100/100 | 0.32 | 0.57 |
| | minimax + 0.5 J (skew) | 100/100 | 0.19 | 0.57 |
| rank 3 (truth on the boundary) | plug-in minimax | 92/100 | 0.000 | 0.28 |
| | extreme lift | 97/100 | 0.20 | 0.49 |
| | skew | 92/100 | 0.02 | 0.36 |
| rank 2, (C2') fails (`sqrt` growth) | plug-in minimax | 95/100 | 0.000 | 8.8 |
| | extreme lift | 96/100 | 0.07 | 7.7 |
| | skew | 95/100 | 0.02 | 3.1 |

(slack relative to the true risk). Coverage is at or near nominal, including for rules whose risk is not
identified; 92/100 is within two binomial standard errors of 95 and must be re-examined with 500 replications
(G6). The bound is dominated by sampling error when the true risk is small.

### Algorithm 1 (PI-BLUP)

```
Input : episodes split into folds A (mean), B (moments and rule), C (certificate); candidate bases; N-mode in
        {known N (default N = 0), unknown N}; bins; query pairs; level delta; mode in {minimax, centre}
1  Fit mu^ on fold A and hold it fixed. Residuals rho~ = y - mu^(H, a) on folds B, C; standardise coordinates.
2  for each bin b and each candidate basis:
3      T^_b  <- least squares of rho~ rho~^T on the products (fold B); known N: subtract N from block (0,0).
4      tau_b <- min_{Gamma >= 0} || Pi_+ Gamma - T^_b ||_F ; eta_b <- max(1.05 tau_b, eta_n(delta));
       reject the basis if tau_b > eta_n(delta) or the lack-of-fit test rejects (Prop 10).
5      report: lambda_min(T^_b); box of S^_eta (support function along coordinates); (C1), (C2') at the
       nearest completable Gamma (Prop 3); rank of extremisers.
6  minimax mode, each query (a, a') in bin b:   (L^, Y^) <- SDP (7.1)   [unknown N: add Y_00 >= L^T L, drop N terms;
       several non-rejected bases: the program of Prop 8]                predict mu^(H, a') + L^ rho~.
7  centre mode (d = 2, or dim D <= 3): T_c <- Pi_+ of the nearest completable matrix; K_s, M from T_c;
       [delta_-, delta_+] <- range of the skew coordinate of V Gamma U^T over S^_eta (two SDPs);
       L_c = (K_s + (delta_- + delta_+)/2 J) M^{-1}       (d = 3: sandwich of Thm 5(6)).
8  Identified intervals: for any linear arm (HH lift, reuse, blind, L_sym) and any set of queries,
       [ -h(-Qbar), h(Qbar) ] over S^_eta, Qbar = sum of Q_L                       (Thm 2(4), two SDPs).
9  Certificate (fold C): theta^ + z se^ of Prop 6 with (L^, Y^) from line 6, aggregated over the bin's queries.
```

Remarks. (i) Line 6 is the rule of Thm 6; no nugget, no lift, no restarts; the output is a deterministic function
of `T^`. (ii) Line 7 is exact for the fibre at `T_c` when `eta -> 0` and is a defined rule otherwise; it is the
regret rule of Thm 5 for the set `{K_s(T_c) + delta J}`. A fast variant of line 6 for `d = 2` uses the same
`K_s, M, delta_±` with `delta° = clip(delta*)` (Thm 4(6)); it must be validated against (7.1) on a subsample
before use. (iii) Cost: one small SDP per query (about 10 ms), two per interval; no step scales with the number
of restarts. (iv) Clarabel occasionally failed on degenerate instances at `eta = 0`; never at `eta > 0`; SCS
fallback kept. (v) Not used: the rank cap (Thm 1(6)).

---

## 8. Where each current result goes

* Thm. nested: short preliminary (risk formula, excess-risk identity).
* Prop. hh: (a), (b) the identification lemma; (c), (d) subsumed by Thm 1; (e) a case of Prop 3(a).
* Example rotation: running example of Thms 4 and 5.
* Prop. gauge: Thm 7, all `d`, with the new role "an assumption is necessary".
* Prop. sign: Prop 8 (union of the two bases); the experiments R4 illustrate it in the supplement.
* Thm. headroom, Prop. ceiling: supplement; Section 1.2 replaces the mean-error decomposition in the main text.

---

## 9. Implementation specification and experiments

No experiment is "registered" in the format of the first submission. Each experiment answers one question and
has criteria fixed here; outcomes are reported whichever way they fall.

### 9.1 Module `cwk/pid.py` (numpy, scipy, cvxpy; Clarabel with SCS fallback)

`T_from_moments(S_dict, q, d)` (off-diagonal blocks `S_jk/2`); `completability(T)`; `support(Q, T, eta, sense)`;
`dual_certificate(Q, T, eta, unknown_N=False)`; `minimax_rule(T, eta, u, v, N, unknown_N=False)` (SDP (7.1));
`minimax_union(list of (T, U, V), eta, N)` (Prop 8); `risk_interval(Qbar, T, eta, N)`;
`pointwise_d2(T, eta, u, v, N)` -> `delta_-, delta_+, delta*, L°, L_c, L_sym`;
`chebyshev_sandwich(support_fn, k, n_dir)` (Thm 5(6)); `lsym(Ks, M)`;
`certificate_ucb(Y, L, psi2, rho2, episodes2, N)`; `pinned_certificate(Gamma)` -> (C1, C2);
`stable_pinned_certificate(Gamma)` -> (C1, C2') (linear algebra on `P X P`, plus one SDP for C1).

Unit tests (tolerance 1e-4 relative): symmetric `L` has a degenerate interval; primal = dual (4.3) and (3.3);
(7.1) = `R_+(L_sym) - dist^2` = `d = 2` clip formula at `eta = 0`; midpoint equalises regret; sandwich bracket
closes in a `d = 3` world; rotation world gives `alpha_01 ∈ [-1, 1]`; misalignment world gives the point
`alpha_12 = 0.5`, `lambda_min(Gamma_S) = -0.5`, (C1) and (C2') true, slope 1; the referee's world gives (C2')
false and slope 0.5.

### 9.2 G1: synthetic worlds of `experiments/paper_r5.py` (minutes)

Question: do the population formulas predict the measured risks, and are single restarts arbitrary? Add
`pi_minimax`, `pi_centre`, `pi_lsym`; report each of 20 single restarts. Population values (R^2 %):

| world | set | oracle | reuse | `A = 0` | `L_sym` | minimax = centre | worst lift | reported in R5 |
|---|---|---|---|---|---|---|---|---|
| channel_syn2 | point | 79.6 | 40.0 | 79.6 | 72.3 | 79.6 | 79.6 | 80.4 / 43.2 / 80.4 |
| rotation_plusJ | `alpha_01 ∈ [-1,1]` | 99.8 | 45.2 | 61.9 | 61.9 | 61.9 | -51.8 | 99.8 / 49.6 / 64.0; lifts 4.4 ± 67 |
| misalign_only | point, `A = 0` inadmissible | 98.7 | -99.2 | meaningless | 98.2 | 98.7 | 98.7 | 98.8 / -100.7 / -960 |
| misalign_offset | point, `A = 0` inadmissible | 65.5 | -14.7 | 43.1 | 61.7 | 65.5 | 65.5 | 65.7 / -14.7 / 42.7 |

Criteria: single restarts in the rotation worlds are bimodal (about 99.8 or about -52); PI rules 62 to 64 and
identical across seeds; measured reuse risk equals its identified value; in the misalignment worlds PI rules
within 0.3 of the oracle and `lambda_min(T^) ≈ -0.5` scale; every linear arm inside its interval.

### 9.3 G2: existing real cells, exact means (privileged; minutes per cell)

Question: how wide is the set on the existing cells, and do the intervals contain the measured risks?
Procedure as in scratch `v7.py` (per-parent Monte Carlo means, all four actions pooled as factual marginals, one
and eight bins). Pilot (one bin; score `100(1 - loss/blind loss)`; old pilot used a small ridge and an analytic
centre, to be redone with Algorithm 1):

| cell | `lambda_min(T^)/scale` | `tau/scale` | box (scaled `alpha_01, alpha_02, alpha_12`) | reuse | `L_sym` | minimax lift | rank-4 single lifts |
|---|---|---|---|---|---|---|---|
| E1o_P | 0.003 | 0.000 | ±0.02, ±0.02, [-0.04, 0.03] | 49.3 | 74.0 | 81.7 | 81.7 to 81.8 |
| E1o_rd2 | -0.006 | 0.000 | [0, 0.02], [-0.01, 0.03], [-0.03, 0] | 61.6 | 79.2 | 85.5 | 85.5 to 85.6 |
| E2o_P | -0.041 | 0.031 | ±0.025, [-0.02, 0], [0.01, 0.03] | 50.6 | 74.8 | 81.7 | 81.9 |
| E2o_rd | -0.020 | 0.018 | within ±0.015 | -100.4 | 94.0 | 93.5 | 94.3 |
| E2o_rd2 | -0.012 | 0.000 | [-0.11, 0.14], [-0.08, 0.03], [0.01, 0.03] | 63.9 | 73.6 | 74.6 | 74.2 to 74.4 |
| MIS_E2o | -0.769 | 0.062 | ±0.04, [-0.03, 0.01], [0.73, 0.76] | 51.0 | 80.0 | 93.3 | 94.9 to 95.0 |
| MIS_E2o_nooff | -1.502 | 0.025 | ±0.01, ±0.01, [1.48, 1.50] | -95.7 | 99.2 | 99.3 | 99.4 |

Expectations: narrow sets (relative width below 0.1) on gain(+offset) and misalignment cells, PI rules within
1 point of HH except `pi_minimax` 1 to 2 points below on `MIS_E2o`; `E2o_rd2` wider (0.25) with restart scatter
of the same size and under 1 point of risk effect; `lambda_min(T^)` strongly negative only on the `MIS` cells;
reuse risk equal to its identified value; every linear arm inside its interval; `L_sym` 6 to 15 points below (it
is the rule with a point-identified risk, not a competitor). The claim supported is explanatory: HH is close to
the oracle on these cells because the kernel is nearly point-identified, which the factual data certify.

### 9.4 G3: real pipeline (learned mean, 8 bins; about 3 hours on 4 cores)

Arms added to `pipeline.run_paper_arm`: `pi_minimax` (line 6), `pi_centre` (line 7), `pi_lsym`, `pi_minimax_N`
(unknown `N`), `hh_single[k]` (single-restart lifts, `k = 1..20`, same transport as `hh_binned_nug`).
`HHModel` must keep per-bin moment dictionaries. Two protocols: (P-acc) the existing cross-fitted pipeline, for
accuracy tables; (P-cert) the three-way split of Section 1.2 (episodes 50/30/20), for intervals and certificates.
Intervals are compared with risks measured about the same `mu^` (Lemma 0), not with exact-mean risks.
Cells, 3 seeds: `E1o_P`, `E2o_P`, `E3o_P`, `E1o_rd2`, `E2o_rd2`, `E3o_rd2`, `MIS_E2o`, `MIS_E2o_nooff`,
`hand_affine100`, `E1_nu80_gain_iid50`, `UP_cup`. For `E3o` (`d = 3`) only the minimax arms and intervals
(no centre; `dim V_-` is too large for the integrated sandwich).

Criteria: as G2 with wider sets; PI arms within 1.5 points of `rr_learned` on upstream cells; seed standard
deviation of `pi_*` not above that of `hh_binned_nug` on any cell; coverage of the fold-C certificate at least
90 % of (cell, seed, bin) triples at nominal 95 %; `pi_minimax_N` below `pi_minimax` on cells with an offset
driver independent of the gains (the unknown-`N` set lets the whole offset variance be fresh noise; this is the
price of dropping A2 and is reported as such). Nonlinear arms (EB) may fall below the oracle-BLUP interval; that
is not a violation.

### 9.5 G4: falsification and union of bases (minutes)

On `hand_affine100` and `E1_nu50_gain_iid100`, candidates `x`, `abs`, `x_x3`, `cubic` of
`pipeline.basis_features`: `tau_b/eta_b`, lack-of-fit against the union of products, and the Prop 8 rule and
bounds over the non-rejected set. Expectation: `(1, |x|)` rejected on `hand_affine100` (held-out factual
likelihood already 1.26 nats worse), so the union reduces to `(1, x)` there; in the synthetic `d = 1` worlds of
R4 neither is rejected and the union rule hedges on cross-zero queries, with regret bounded below by Prop 8(3).
Also report the sensitivity curve of Prop 9 and `eps*` for `pi_minimax` against reuse on two cells.

### 9.6 G5: gain-plus-rotate cells (decided: will be run; specification frozen here)

**Physical motivation.** Per-actuator gain faults together with a command-proportional cross-axis coupling
(an actuator frame rotated by a random small angle: thrust misalignment). Each mechanism exists separately in
the current design (`gain` in the `E*o` cells, `rotate` in the `MIS` cells); the new cells compose them.

**Feasibility (checked).** `cwk.sim.ChannelSimulator.command_perturbation` sums channels of kinds `gain` (with
`axis`), `rotate` and `offset` in one world; the no-clipping constraint holds because the per-axis budget is
`sigma (g + r + o) = sigma` and `action_gain = 0.98 (1 - sigma)/a_lim`. Smoke tests passed: `worlds.population`
on all four cells (256 x 32 parents x draws in 56 to 58 s for Ball-in-Cup; 192 x 32 in 71 s for HandReach) and
`worlds.collect` on HandReach. No simulator code changes.

**Cells** (add a dict `GROT` to `cwk/cells.py`, include it in `ALL_PAPER`; do not add to `is_new`, no
finite-difference Jacobians):

```
def grot_cell(env, shares, tag, sigma=0.62, law="tanh", seed_offset=None):
    e = INFO_ENV[env]; g, r, o = shares                      # shares of the per-axis command budget
    ch = [dict(kind="gain", axis=0, scale=sigma*g), dict(kind="gain", axis=1, scale=sigma*g),
          dict(kind="rotate", scale=sigma*r)] + ([dict(kind="offset", scale=sigma*o)] if o > 0 else [])
    return World(tag, e["base"], channels=ch, iid_fraction=1.0,
                 overrides=dict(action_gain=0.98*(1 - sigma)/e["alim"]),
                 seed_offset=e["off"] + 700_000 + (0 if seed_offset is None else seed_offset), laws=law_spec(law))
```

| cell | environment | shares (gain, rotate, offset) | drivers |
|---|---|---|---|
| `GROT_E2o` | Ball-in-Cup (`cup`, `a_lim` 0.35, `d = 2`) | (1/2, 1/2, 0) | 3 |
| `GROT_E2o_off` | Ball-in-Cup | (1/3, 1/3, 1/3) | 4 |
| `GROT_E2o_weak` | Ball-in-Cup | (1/2, 1/4, 1/4) | 4 |
| `GROT_E1o` | HandReach (`hand_affine100`, declared axes 0, 1, `a_lim` 0.45, wrist `d = 2`) | (1/2, 1/2, 0) | 3 |

`sigma = 0.62` for all (the rounded calibrated amplitude of the two tanh misalignment cells); **no calibration
on these cells**. Law tanh, iid fraction 1, `psi = (1, x_1, x_2)`.

**Data.** As the other paper cells through `paper_common.ensure_data`: collection 16384 x 5, evaluation
population 512 x 64 (seed offset as above), development population 64 x 32 (offset + 5,000,000). The pilot
below used the development seeds only (256 or 192 parents x 32 draws at offset + 5,000,000); the evaluation
population has not been generated.

**Seeds and arms.** 5 fit seeds. Arms: `trained`, `rr_learned`, `hh_global`, `hh_binned_nug` (as shipped),
`hh_single[1..20]` (rank 4, one restart each, per seed), `pi_minimax`, `pi_centre`, `pi_lsym`, `pi_minimax_N`,
and the privileged `oracle*`, `rr_exact*`, `oracle_kernel*`, `oracle_kernel_lm*`. Protocols P-acc and P-cert as
in G3. Metric: the paper's counterfactual R^2 and the transport share `100(R^2 - R^2_O)/(100 - R^2_O)`; the
criteria below are in the transport share.

**Development pilot** (exact means, one bin, pointwise `d = 2` rules, 20 single restarts; score
`100(1 - loss/blind loss)`, `g5_pilot.py`):

| cell | box of scaled `alpha_12` | privileged pooled `alpha_12` | restarts: range of `alpha_12` | reuse | `pi_minimax` | `pi_centre` | restarts: mean / min / max / sd |
|---|---|---|---|---|---|---|---|
| GROT_E2o | [-0.78, 0.78] | 0.74 | [-0.75, 0.77] | -102.8 | 52.9 | 52.9 | 51.8 / 7.7 / 68.5 / 20.4 |
| GROT_E2o_off | [-0.46, 0.54] | 0.50 | [-0.46, 0.54] | 18.8 | 58.5 | 58.8 | 56.7 / 48.5 / 62.2 / 6.7 |
| GROT_E2o_weak | [-0.73, 0.30] | 0.25 | [-0.73, 0.30] | -27.4 | 48.4 | 48.8 | 47.9 / 37.1 / 52.5 / 7.1 |
| GROT_E1o | [-0.71, 0.74] | 0.76 | [-0.68, 0.74] | -111.6 | 53.7 | 54.1 | 55.2 / 16.6 / 68.1 / 22.3 |

The other two coordinates have boxes within ±0.08. The restarts fill the identified interval end to end; the
truth sits near one end; `lambda_min(T^)` is about 0, so `A = 0` is admissible and `L_sym` coincides with the
minimax rule (`D* ∈ D`).

**Criteria fixed before the evaluation runs** (transport share, P-acc, 8 bins, learned mean; numbers in brackets
are the pilot values, which used exact means and one bin and are expected to shrink somewhat):

* **S1 (restart arbitrariness).** Standard deviation of `hh_single` over seeds and restarts at least 10 points on
  `GROT_E2o` and `GROT_E1o` [20.4, 22.3] and at least 3 points on the two offset cells [6.7, 7.1].
* **S2 (determinism).** Standard deviation of `pi_minimax` and `pi_centre` over the 5 fit seeds at most 1.5 points
  on every cell.
* **S3 (worst case).** `pi_minimax` exceeds the worst `hh_single` by at least 20 points on `GROT_E2o` and
  `GROT_E1o` [45, 37] and by at least 5 points on the offset cells [10, 11].
* **S4 (no loss on average).** `pi_centre` minus the mean of `hh_single` lies in [-3, +4] on every cell
  [+1.1, +2.1, +0.9, -1.1].
* **S5 (not the oracle).** The best `hh_single` and `oracle_kernel*` exceed `pi_minimax` by at least 8 points on
  `GROT_E2o` and `GROT_E1o` [15.6, 14.4]: the minimax rule gives up the skew kernel, as Thm 4(3) says.
* **S6 (set).** The estimated box of scaled `alpha_12` (pooled over bins) contains 0 and has width at least 1.0
  on `GROT_E2o`, `GROT_E1o` and at least 0.6 on the offset cells [1.56, 1.45, 1.00, 1.03]; the privileged pooled
  value lies within the box up to 0.05.
* **S7 (identified reuse risk).** Measured risk of reuse equals its factual-moment value within the bootstrap
  interval; reuse is far below the blind rule on the no-offset cells [-103, -112].
* **S8 (shipped HH).** `hh_binned_nug` as shipped (best of 4 restarts by fit loss, which does not discriminate
  within `S`) has a seed standard deviation of at least 5 points on `GROT_E2o` and `GROT_E1o`.
* **S9 (certificate).** Fold-C upper bounds cover the measured risk of `pi_minimax` in at least 90 % of
  (cell, seed, bin) triples.

What would falsify the stability claim: if single restarts concentrate (an implicit bias of the Burer-Monteiro
iteration under 8 bins and learned means), S1, S3 and S8 fail and the paper reports that HH is stable in practice
and the contribution is the certification. What the paper may claim if S1 to S4 hold: equal accuracy on average,
no dependence on restarts, a worst case better by tens of points; not "a better predictor on average".

**Cost.** Per cell: collection about 7 min, populations about 5 min, 5 seed-runs of about 6 min (mean
predictor and heads) plus about 2 min of SDPs each. About 1 hour per cell with 2 threads; four cells in about
2 hours on 4 cores.

### 9.7 G6: certificate coverage, redesigned (about 30 minutes)

Question: is the split-sample bound valid for rules whose risk is *not* identified, and what does it cost?
Design: Gaussian worlds `q = d = 2` (and one `q = 3, d = 2`): full rank; rank 3 with the truth on the boundary;
rank 2 with (C2') failing (`sqrt` growth); `n ∈ {1000, 4000, 20000}`; 500 replications. Rules fixed on the first
half: plug-in minimax; BLUP of an extreme lift of `S^_eta`; BLUP of a random Burer-Monteiro lift; minimax plus
`0.5 J`. Report per (world, rule, `n`): coverage; identification slack `(<Y, Gamma_S> + tr L N L^T - R)/R`;
sampling slack `(UCB - <Y, Gamma_S> - tr L N L^T)/R`; and the same in unknown-`N` mode. Pilot in Section 7.
Criterion: coverage at least 93 % in every cell of the design at nominal 95 %.

---

## 10. Numerical verification log (for a reproducibility appendix)

| claim | script | outcome |
|---|---|---|
| Prop 1; Thm 2 (symmetric rules identified; intervals) | `v1.py` | exact; SDP inf = sup for symmetric `L` |
| Thm 3 duality (4.3) | `v1.py` | 5 digits |
| Prop 2 dual (3.3) | `w1.py` | 5 digits, 3 configurations |
| Thm 4 (projection formula; clip formula; saddle) | `v1.py`, `v2.py`; referee `check1.py` | 1e-5 to 1e-6, including an independent joint SDP |
| Thm 1(4) contraction and eigenvalue forms | `v2.py` | agree with SDP endpoints |
| Thm 5 (`d = 2` midpoint; `d = 3` bounds; sandwich) | `v2.py`, `v8.py`, `w3.py` | regret equalised; bracket closes with 100 directions |
| Prop 3(a) certificate | `v9.py` | holds iff the set is a point, 100/100 random worlds |
| Prop 3(b), (c) stability | `w1.py`; referee `check2.py` | slope 1.00 iff (C2'); slope 0.50 in the counterexample |
| Table 2 | `v3.py`, `v4.py` | observed, no threshold |
| Prop 6 coverage, non-identified rules | `w2.py` | 92 to 100 of 100 (Section 7) |
| Prop 9 inequality (6.1) | `v8.py` | holds |
| R5 worlds | `v6.py` | reproduces `results/paper/R5.md` within Monte Carlo error |
| existing real cells, pilot | `v7.py` | Section 9.3 |
| G5 cells: simulator smoke tests and development pilot | `g5_smoke.py`, `g5_hand.py`, `g5_pilot.py` | Section 9.6 |

Not verified numerically: Lemma 0 on simulator data; Thm 6(5); the constant `c` of Prop 3(b); Prop 8 (union
program); Thm 7 beyond the algebra; the Balestriero connection; the fourth-cumulant remark. Citations in Section
2 were web-verified by the referee except Pataki, Peres, Horodecki, Jung, Sion, Poor, Kassam-Poor, Verdú-Poor,
El Ghaoui-Lebret, Grone et al., Alizadeh et al., which are standard but need page numbers checked.

---

## 11. Message and outline

**Title (working).** What factual data identify about counterfactual transport: identified sets, certified risk
bounds and minimax rules for linear counterfactual prediction.

**One sentence.** Factual data identify the symmetric part of the cross-action kernel and nothing else about it;
consequently the counterfactual risk of residual reuse and of every symmetric rule can be computed from factual
data, every other linear rule has a sharp risk interval, and the minimax rule is an explicit projection that
replaces the arbitrary factorisation of the classical random-coefficient predictor by a convex program with
certified bounds.

**Outline (about 28 pages).**

1. *Introduction* (2.5 pp). The problem; reuse, BLUP, blind; the BLUP needs a kernel the data do not determine;
   contributions in order: identification split and identified risks (Prop 1, Thm 2), minimax structure (Thm 4),
   limit for all rules (Thm 5), necessity and handling of the basis (Thm 7, Prop 8), certified algorithm; what is
   classical; what is not claimed (no accuracy gain on average).
2. *Related work* (2 pp). Cross-world covariance and its bounds (Aronow-Green-Lee and the differences of 2.3);
   same-disturbance counterfactuals; random-coefficient prediction; robust linear estimation; partial
   identification and minimax-regret decisions.
3. *Setting and target* (2.5 pp). Model, basis, linear rules, (1.1); bin-level target and fitted mean (Lemma 0);
   scope of certification.
4. *Preliminaries* (1 p). Lemmas P1, P2 with sources.
5. *What is identified* (4 pp). Prop 1, Thm 1, Prop 3 with the stable/fragile distinction, rotation and
   misalignment examples, Prop 2.
6. *Risk bounds* (2.5 pp). Thm 2, Thm 3; figure: identified interval against `||skew L||`, with the bimodal
   restarts overlaid.
7. *Minimax and minimax-regret rules* (4 pp). Thm 4 with the `d = 2` closed form, Cor 2, Thm 5.
8. *The basis* (2.5 pp). Thm 7, Prop 8, Prop 10, Prop 9 with a sensitivity curve.
9. *Estimation and inference* (3 pp). Algorithm 1, Thm 6 (three regimes), Prop 6.
10. *Experiments* (4.5 pp). G1 and G6 (theory and certificate); G5 (stability and worst case on four simulator
    cells); G2/G3 (existing cells: narrow sets, identified reuse risk, intervals); G4 (falsification, union).
11. *Limitations and conclusion* (1.5 pp). Second moments and linear rules; rank information unused; `A2`;
    centre only for `dim D <= 3`; mean error outside the basis span; narrow sets on the earlier cells.

**Supplement.** The first submission's protocol and verdict table; the EB family, Thm. headroom and its
experiments; Prop. sign experiments (R4); Prop. ceiling and R6; the upstream replication and the dial; the sealed
cell; calibration and compute tables; per-run tables; the verification log of Section 10.

**Risks.** (i) Novelty rests on Prop 1, Thm 2 and Thm 4; the saddle point and regret forms are cited. (ii) The
empirical gain is stability and worst case on constructed (but physically motivated and pre-specified) cells,
plus certification; a referee may still ask for another environment family. (iii) "Certified" holds under
Lemma 0's conditions; the non-representable mean error is quantified only with privileged replicates.
(iv) `A2` (known `N`) is a second structural assumption; `pi_minimax_N` shows its price.
