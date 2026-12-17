# PREREG v4: the strengthened counterfactual-transport paper (target: Statistics and Computing)

Written 2026-12-17, **before any v4 run**. This file fixes the theory to be proved, the code to be written, the
experiments, the criteria, the multiplicity handling and the decision. The decision is computed by
`strengthen/scripts/decide_v4.py`; its unit test, `strengthen/scripts/test_decide_v4.py`, enumerates all 2^16 outcomes.
The thresholds are constants in that file and are not changed after the first v4 run. Any change is a deviation and is
reported in the paper as such (section 9).

## 0. What has already been seen (so it is clear which parts are confirmatory)

- W1 go/no-go (`out/w1_results.md`): worlds NL1, NL2, NL3, NL3b, **seeds 0-2**, all bases. Includes the narrow N1 failure
  (NL3b identified-risk error 3.8 % vs 3 %; per seed 0.1 %, 4.0 %, 7.2 %).
- W2 go/no-go (`out/w2_results.md`): G2F, (yield, grain moisture), known noise from replicates, **random splits with seeds
  0-4**, basis (1, maturity, tester).
- W3 (`out/w3_results.md`, `out/w3s_results.txt`): GROT cells, **fit seeds 0-4** (280 bounds), and the synthetic check with
  its RNG streams.
- G2F schema counts (no outcome statistic): environments per year
  2014:24, 2015:27, 2016:27, 2017:30, 2018:29, 2019:28, 2020:25, 2021:27; tester counts (LH195 30 334 plots, PHZ51 19 528,
  ...); 118 450 plots with yield, moisture and plant height all present. File checksum
  `sha256 5fd2bfc48434555081401bbf2b2a9a0417d1b16e75560763d634df5e9c5637fd` (`ext/g2f/trait.csv`).
- **New finding from code reading while writing this file (no new run).** The G2F go/no-go basis (1, m, s) has a binary
  tester code s ∈ {−1, +1}, so s·s = 1 = ψ0·ψ0. **A1 fails.** The factual map therefore has the τ-even null direction
  E_00 − E_ss (Γ_00 and Γ_ss enter the moments only through their sum). For pairs with different testers,
  K(a', a) contains Γ_00 − Γ_ss, which is not identified. `pid.moment_regression` uses a 1e-9 ridge, so it picked the
  minimum-norm split. **The go/no-go numbers for skew width, "oracle inside" (R4) and L_sym on cross-tester pairs were
  therefore computed under a violated assumption.** The v4 G2F study must use the general (ker D) machinery of section 2.
  G2F becomes a real-data instance of the A1 failure.

Everything below uses **new seeds, new folds and a new simulator family**. Worlds NL1-NL3b and cells GROT are replications
on fresh randomness, not discovery. NL4, the dm_control family and the 5×5 G2F cross-fitting with unknown noise and the
general code have never been run.

## 1. Positioning

A computational-statistics methods paper on **partial identification of cross-action (counterfactual) transport in
random-coefficient models**.

- Object: the **factual map** D from (coefficient covariance Γ, fresh-noise covariance N) to the factual second-moment
  function a ↦ E[ρρᵀ | a]. Contributions:
  1. Identification is governed by ker D. A1 and A2 are not required. The paper's skew result is the special case
     ker D = τ-odd.
  2. Sharp risk intervals, range(D*) dual certificates, the subspace of identified-risk rules and its best element L_id,
     and the minimax rule. Each is an SDP or a closed form.
  3. An **exchangeable finite-sample certificate** (betting) with a stated validity theorem and honest tightness.
- Evidence:
  - one real benchmark with real counterfactual truth (G2F; unknown-noise rule primary);
  - one natural-disturbance simulator family (dm_control, per-episode physics parameters);
  - the earlier simulator cells as replications.
- **Not claimed** in any outcome: beating the zero-skew completion; a rank-aware rule; support for rich or universal
  feature spaces; minimaxity among all measurable rules without Gaussianity.

## 2. W1: theory (to be proved in full in the paper; sketches fixed here)

Notation. Actions a ∈ 𝒜 with law P_A in a context bin. Features φ(a) ∈ R^q, φ_0 ≡ 1. U(a) = φ(a)ᵀ ⊗ I_d, n̄ = qd.
- Disturbance field g(a) = Σ_s φ_s(a) b_s with **b = b(ξ, H) any square-integrable random vector**, E[b | H] = 0.
- Γ = E[bbᵀ] ⪰ 0. Fresh noise ν with covariance N, independent of b.
- ρ = y(a) − μ(a) = U(a) b + ν. Target ς(a') = μ(a') + U(a') b.
- Factual map D(Γ, N)(a) = U(a) Γ U(a)ᵀ + N on supp P_A.
- Noise model 𝒩: {N_0} (A2), or {N ⪰ N_lb} (unknown noise with a known lower bound; N_lb = 0 or replicate-based).
- Products: let h_1..h_m be a basis of span{φ_jφ_k} on supp P_A, with φ_jφ_k = Σ_l c^l_jk h_l, and h_1 ≡ 1.

**Theorem G1 (what factual second moments identify).**
1. The second-moment-compatible set is 𝒮 = {(Γ, N) : Γ ⪰ 0, N ∈ 𝒩, D(Γ, N) = m}, a spectrahedron. With Gaussian
   (b, ν) it is sharp for the laws; otherwise it is sharp for second moments and an outer set for the laws.
2. ker D = {(X, Z) : Σ_jk c^l_jk sym(X_jk) + [l = 1] Z = 0 for all l}.
   - It always contains V_− × {0} (τ-odd).
   - It equals V_− × {0} iff A1 holds (the c are trivial) and 𝒩 is a single point.
   - Under unknown noise it contains (−E_00 ⊗ Z, Z) for every symmetric Z.
3. A linear functional (Γ, N) ↦ ⟨Q, Γ⟩ + ⟨P, N⟩ is constant on 𝒮 if (Q, P) ∈ (ker D)^⊥ = range D*. Conversely, if it is
   constant on 𝒮 and 𝒮 has a relative-interior point whose cone directions span ker D ∩ (𝒮 − 𝒮), then it is orthogonal to
   that span.
4. Examples where A1 fails:
   - a scalar action with (1, a, a²): null direction X_11 = 2E, sym X_02 = −E;
   - a binary code s ∈ {±1}: null direction E_00 − E_ss (G2F).

*Sketch.* (1) and (2): expand UΓUᵀ in the product basis and match coefficients. (3): linear algebra on the affine hull.
Sharpness for Gaussian laws: the law of (ρ | a) is determined by m(a). Outer for general laws: the higher moments may
separate worlds.

**Theorem G2 (risk of linear rules).** For T_L = μ(a') + Lρ, R(L; Γ, N) = ⟨Q_L, Γ⟩ + tr(L N Lᵀ) with
Q_L = (V − LU)ᵀ(V − LU). Assume a' ∈ supp P_A. Then:
1. For (X, Z) ∈ ker D, the change in risk along (X, Z) is −tr Z − 2⟨L, V X Uᵀ⟩. It is **affine in L**: the quadratic
   terms cancel because UXUᵀ + Z = 0 and VXVᵀ + Z = 0 on the support.
2. Hence the rules whose risk is identified form the affine subspace
   𝓛_id = {L : 2⟨L, V X Uᵀ⟩ = −tr Z for all (X, Z) ∈ ker D}. It is linear when 𝒩 is a point.
3. Best identified-risk rule: L_id = argmin over 𝓛_id of R(L; Γ_c, N_c) at any (Γ_c, N_c) ∈ 𝒮. This is an
   equality-constrained convex QP in closed form. Under A1 and A2 (and generic pairs, d = 2), L_id = L_sym.
   Under unknown noise with N_lb = 0 and q = 1, 𝓛_id = {sym L = I/2}.
4. Sharp interval: [min, max] of ⟨Q_L, Γ⟩ + tr(LNLᵀ) over 𝒮, one SDP each.
5. (Dual certificate.) With 𝒩 = {N ⪰ N_lb} and the substitution N = N_lb + N':
   max over 𝒮 of R(L) = tr(L N_lb Lᵀ) + inf{⟨λ, m − D(0, N_lb)⟩ : D_Γ*(λ) ⪰ Q_L, D_N*(λ) ⪰ LᵀL}.
   Here λ is the multiplier of the moment equality, and D_Γ*, D_N* are the adjoint blocks. Under A2 the second LMI is
   dropped and N = N_0. Under A1 and A2, D_Γ*(λ) ranges over the τ-even matrices: the paper's Theorem (dual).
   - Weak duality gives R ≤ ⟨λ, m⟩ + const for every feasible λ, whatever further structure the true world has.
   - Strong duality holds under Slater (Y = cI).
   - The value is a linear functional of factual moments.
6. (Minimax.) min_L max_𝒮 R is attained. It equals the SDP
   min_{L,λ} ⟨λ, m − D(0, N_lb)⟩ + tr(L N_lb Lᵀ) s.t. [[D_Γ*(λ), (V − LU)ᵀ], [V − LU, I]] ⪰ 0 and
   [[D_N*(λ), Lᵀ], [L, I]] ⪰ 0. Under the statistical relaxation ‖D(Γ, N) − m̂‖ ≤ η, add η‖λ‖.

*Sketch.* (1) expand Q_L. (2)-(3) follow from (1). (5) Lagrangian of the conic program with equality multiplier λ.
Finiteness of the inner suprema gives the two LMIs. (6) Combine (5) with Schur complements; compactness of 𝒮 (N ⪯ m(a))
gives a saddle point.

**Corollary G3 (nonlinear in the disturbance).** Every statement of G1-G2 depends on (b, ν) only through Γ = E[bbᵀ] and N.
So all hold verbatim for b nonlinear in ξ. Lost: Gaussian sharpness of the laws, and minimaxity among all measurable rules
(Lemma P1(2)).

**Proposition G4 (limits).**
- (i) If span{φ_jφ_k} grows with q, dim ker D grows like q²d²/4 and the support functions are non-decreasing in q.
- (ii) For a universal kernel feature space, symmetric functions vanishing on the diagonal are dense, and the necessity
  theorem applies: the blind rule is minimax.
- (iii) Nonlinear rules depend on the cross-action coupling of the laws, so only moment-relaxation outer bounds exist.

**Theorem G5 (exchangeable finite-sample certificate; W3).** Assume:
- certification points (H_i, a_i, ρ_i), i ≤ n, i.i.d. from the target's context law;
- actions from a known design π independent of (H, b, ν) (A4), with A = E_π[Φ Φᵀ] ≻ 0 for the product features Φ;
- (L, λ) fixed on independent data;
- g_i = Φ(a_i)ᵀ A⁻¹ t_λ(ρ_iρ_iᵀ) ≤ hi almost surely.

Then E g = ⟨λ, m⟩ ≥ R(L) (known-noise form; add the N terms of G2(5) otherwise), and the hedged-capital betting bound U_n satisfies P(R(L) > U_n) ≤ δ for every n.

*Sketch.* Unbiasedness by the known design. Weak duality (G2(5)). The capital process Π(1 − λ_i(g_i − θ)) is a
nonnegative supermartingale for θ ≥ E g when g ≤ hi. Ville's inequality finishes. Upper-boundedness is necessary
(Bahadur-Savage). The slack is O(σ√(log(1/δ)/n) + hi·log(1/δ)/n), and this bound is reported.

**Theory gate (not numerical).** All proofs written in full and checked by one internal review pass before the paper is
written. A proof that fails is dropped from the paper. Its numerical check below is then reported as exploratory.

### 2.1 New code (W1; written before any v4 run, file `strengthen/scripts/genkd.py`)

1. Product reduction: evaluate φ_jφ_k on a 10⁴-point support sample, SVD, relative tolerance 1e-8 → (h_l, c^l_jk).
2. Moment regression on the independent product columns. Environment- or episode-clustered covariance. η as now:
   η_n(δ = 0.05) in the Frobenius geometry of the coefficients.
3. A basis of ker D (null space of the linear map, including the N block under unknown noise).
4. Feasible centre (Γ_c, N_c): a max-min-eigenvalue SDP on the relaxed set.
5. Closed-form L_id (equality-constrained QP via the KKT system).
6. Interval SDPs, range(D*) certificates, and the minimax SDP of G2(6). Solver CLARABEL, fallback SCS. A pair where both
   fail gets the blind rule and is counted as a failure.
7. HH lifts and the zero-skew completion zc (K computed from Γ_c with the ker D part set to its min-norm value), as before.

**Software tests (gate T0, must pass before any confirmatory run; they test code, not hypotheses):**
- (a) Under A1 and A2, genkd reproduces pid.lsym, the d = 2 interval and the certificates to 1e-6 on 50 random instances.
- (b) Poly2 scalar (A1 fails): on 50 random instances, the risk of L_id is constant to 1e-6 relative across 200 elements
  of 𝒮. These elements are extremisers of random linear objectives.
- (c) The interval endpoints are attained by feasible points.
- (d) Unknown noise, q = 1, N_lb = 0: sym L_id = I/2 and the minimax rule equals the blind rule to 1e-5.
- (e) The minimax SDP value equals max_𝒮 R(L*) to 1e-5. This is checked by the interval SDP at the returned L*.
- (f) Exact-moment check: with m computed from a known Γ, Γ ∈ 𝒮 and R(L_id; Γ) = identified value to 1e-8.

## 3. W1: numerical checks (pre-registered)

Common settings (as in prereg_w1): d = 2, factual n = 20 000, 300 query pairs, truth by 2·10⁵ MC draws per pair, known N.
- **Seeds 10-14 (fresh).**
- Bases: lin, poly2, poly3, poly4, rff6. All are now run with the general code; poly bases are no longer excluded.
- CV choice: by 2-fold factual CV of the moment regression among all bases.
- Arms: blind, reuse, L_id, minimax, zc, hh_single (rank 4, 20 restarts: mean), oracle.

Worlds:
- NL1, NL2, NL3, NL3b: definitions in prereg_w1 and its amendment, unchanged.
- **NL4 (new, unseen).** x ~ U[−1, 1]², g(x, ξ) = softplus-saturated gain with heteroscedastic non-Gaussian drivers:
  g = diag(1 + 0.6 tanh(2x₁), 1 − 0.4 tanh(2x₂)) R(0.8 x₁x₂) (ξ_1, ξ_2)ᵀ + 0.5 x₂ (ξ_3² − 1) e_1,
  with ξ ~ N(0, I_3) and R the 2-D rotation. The loading is smooth, nonlinear and not in any candidate basis.

**Bias-vs-noise diagnosis of the 3.8 % failure (decided now; the threshold is not moved).**
- NL3b, basis lin2 (A1 holds).
- For each seed, compute the **population identified risk** R_id,pop from Γ_s by MC with 2·10⁶ draws (no regression
  noise), and the plug-in identified risk at n ∈ {20 000, 80 000, 320 000}.
- Metric unchanged: mean over pairs and seeds of |R_true − R_id| / R_true.
- N1_pop (bias gate): ≤ 0.01.
- N1_n (original criterion, fresh seeds): ≤ 0.03 at n = 20 000.
- Slope b of log error on log n:
  - "noise, not bias" iff N1_pop holds and −0.75 ≤ b ≤ −0.25;
  - if N1_pop fails, the theory or the code is wrong → HOLD (section 6).

Criteria (exact constants in decide_v4.py):
- **N1_pop** ≤ 0.01; **N1_n** ≤ 0.03; **N1_acc**: L_id share ≥ zc − 1 and ≥ hh_single mean − 1 (NL3b).
- **N4 (general code, A1 fails)**, NL3 with poly2:
  - population error ≤ 0.01 (gate, part of `theory_exact`);
  - n = 20 000 error ≤ 0.05;
  - L_id share ≥ zc − 1.
- **N2 (usefulness of features)**, worlds NL1, NL2, NL4, CV-selected basis vs lin:
  - L_id share ≥ lin + 5 in at least one world;
  - L_id share ≥ max(reuse, 0) + 5 in all three.
- Reported (no gate): median skew/ker-D width / tr M per basis (width explosion); rank-restricted bounds (𝒮_r) as a
  diagnostic; the 0.1/4.0/7.2 % seed spread compared with the 5 fresh seeds.

## 4. W2: evidence breadth

### 4.1 W2-a: G2F, primary real-data study

Data: `1_Training_Trait_Data_2014_2021.csv`, sha256 above. Licence PDDL (DATA_LICENCE.md). Untrusted; read with
`python3 -I`.
- Primary trait pair: (yield, grain moisture), standardised on the training folds.
- Second pair: (yield, plant height).

Mapping (as prereg_w2, except where stated):
- unit = environment; action = hybrid;
- basis φ = (1, m, s): m = standardised training-fold maturity (mean Silk_DAP); s = +1 for tester LH195, −1 otherwise.
  **A1 fails (s² = 1); the general code is used.**
- μ(a) = hybrid main effect, leave-one-environment-out on the training folds; hybrids in fewer than 3 training
  environments, or without silking data, are dropped;
- one context bin.

Primary rule **PI-UN** = the minimax rule of G2(6) under unknown noise with replicate lower bound:
- 𝒩 = {N ⪰ N_rep}, N_rep = pooled within-(environment, hybrid) replicate covariance on the training folds;
- relaxation η as in section 2.1 (environment-clustered).

Rationale: the effective unshared variance (plot noise plus hybrid-specific GxE outside the basis) is at least N_rep and
is otherwise unknown. Expectation stated now: PI-UN may be conservative (close to blind). That risk is accepted, and the
criteria are not adjusted for it.

Arms:
- PI-UN (primary);
- L_id under unknown noise (reported);
- L_id with known N = N_rep (secondary, "KN");
- minimax with known N_rep;
- zc;
- reuse;
- blind = pooled regression on the hybrid main effect;
- HH: rank 4, 20 single restarts (mean, min, max), best-of-4 by fit loss (5 groups), best-of-20 by loss;
- `ec_ridge`: context-only baseline. Ridge on the 765 environmental covariates (file 6_), predicting the environment mean
  residual per trait. α by 5-fold environment CV on the training fold. Secondary; dropped and reported if the file cannot
  be downloaded.
- `pi_un_ec`: PI-UN on the residuals after `ec_ridge`. Secondary.
- **Privileged oracle**: BLUP from cross-hybrid products within training environments. **Reported in a separate table,
  never as a competitor.**

Target and truth (as prereg_w2):
- In a test environment, given one plot of hybrid a, predict the plot mean of hybrid a' ≠ a.
- 200 random (a, a') pairs per test environment; environments with fewer than 3 hybrids are skipped.
- Floor R_floor = tr N_rep / (number of plots of a').
- Metrics:
  - risk;
  - transport share 100 (R_blind − R)/(R_blind − R_floor);
  - oracle-normalised share (reported);
  - per-pair losses saved for inference.

Splits:
- **Primary: 5 repetitions × 5-fold environment-level cross-fitting = 25 folds** (80/20). RNG seeds 100-104, one per
  repetition, for the fold assignment; pair-sampling seeds 1000 + fold. Within a repetition, each environment is tested
  exactly once.
- **Robustness: leave-one-year-out, 8 folds** (2014-2021).
- Second trait pair: the same 25 folds.

Confirmatory family for pair 1 (one-sided, Holm at α = 0.05 over three hypotheses):
- H_G1: R(PI-UN) < R(reuse).
- H_G2: R(PI-UN) < R(blind).
- H_G3 (non-inferiority): R(PI-UN) < mean_k R(HH single k) + 0.01 (R_blind − R_floor), that is, within 1 share point.

Inference:
- Per repetition r, pool the 5 folds' test pairs (every environment once). Δ = mean per-pair loss difference.
- Environment-cluster bootstrap: 2000 resamples of test environments, seed 7.
- For each hypothesis, Δ is "rule minus comparator", with the margin added for H_G3, so H0 is Δ_true ≥ 0.
- p_r = (1 + #{b : Δ*_b − Δ ≤ Δ}) / 2001. This is the recentred (null-shifted) bootstrap.
- **Reported p = max over the 5 repetitions** (conservative; each p_r is valid).

Count criteria (pair 1, 25 folds):
- G_R1: oracle share ≥ 10 in ≥ 20 folds.
- G_P1: R(PI-UN) < R(reuse) in ≥ 20 folds AND mean (share_UN − share_reuse) ≥ 2.
- G_P2: share_UN ≥ 5 in ≥ 20 folds.
- **G_primary** = G_R1 ∧ G_P1 ∧ G_P2 ∧ H_G1 ∧ H_G2 (after Holm).
- H_G3 decides the HH claim only.

Secondary (claims only, never the label):
- G_LOYO: share_UN > share_reuse in ≥ 6 of 8 years.
- G2_primary: the same G_primary on pair 2, with its own Holm family.
- G_KN: KN L_id beats reuse in ≥ 20 of 25 folds.

Reported:
- the general-code identified-set width;
- whether the oracle lies inside 𝒮 (fraction of folds);
- the τ-even null-direction contribution for cross-tester pairs;
- the symmetric-part mismatch;
- asymptotic certificates (environment-cluster CLT) for PI-UN and KN with coverage against the fold risk. No finite-sample
  certificate is claimed on G2F, because its action design is unknown.

Multiplicity:
- The label depends on one Holm family (H_G1-H_G3).
- Pair 2 has its own family and only adds a claim.
- Every other number is descriptive and labelled as such.
- No arm, basis, trait pair or split scheme is added after results are seen. Any addition is labelled exploratory.

### 4.2 W2-b: natural-disturbance simulator family (dm_control 1.0 / MuJoCo; never run before)

- Episode:
  - draw physics parameters ξ (below) and a context state H from the suite's reset distribution (task seed = episode
    seed);
  - apply a constant command x ∈ [−1, 1]² for k = 10 control steps;
  - outcome y(x) ∈ R² = fingertip position in the plane: the reacher `finger` body, or the finger `tip` site (if absent,
    the `distal` body). The choice is fixed in code before any run.
  - The counterfactual truth y(x') is exact: deterministic replay from the same state and the same parameters.
- Cells: tasks reacher-hard and finger-turn_hard × 2 disturbance sets. Independent per-episode factors:
  - **MD**: body masses of the two links × exp(U[−0.5, 0.5]); dof damping × exp(U[−1, 1]).
  - **GO**: actuator gear per joint × exp(U[−0.4, 0.4]); constant actuator bias U[−0.2, 0.2] per joint (in control units).
  - Cell names: R-MD, R-GO, F-MD, F-GO.
- Data per seed:
  - fold A: 8000 factual episodes (one action each, x ~ U[−1, 1]²); μ(H, x) is an MLP (2×128, sklearn, early
    stopping);
  - fold B: 8000 episodes for moments, the basis choice and the rules;
  - fold C: 4000 episodes for certification (exchangeable with evaluation: same context law and design);
  - evaluation: 2000 episodes × 3 query actions.
  - Privileged oracle: Γ from 4000 extra episodes with two actions each (replay).
- Noise: N = 0 known (deterministic simulator); unknown-noise rules reported.
- Bases: lin (1, x₁, x₂); linx (+x₁x₂); quad (1, x₁, x₂, x₁², x₂²) (A1 fails; general code). Chosen by 2-fold CV on
  fold B; all bases reported.
- Arms: blind, reuse, L_id (primary), minimax, zc, HH (20 single restarts, best-of-4), oracle.
- Seeds 0-4. One bin.
- Smoke test before the confirmatory run: 200 episodes, seed 99, for timing and crashes only. The script prints no outcome
  numbers.
- Criteria:
  - D1: oracle share ≥ 10 in ≥ 3 of 4 cells (seed means).
  - D2: L_id share ≥ max(reuse, 0) + 5 in ≥ 3 of 4 cells.
  - D3: mean over cells of (L_id − hh_single mean) ≥ −2; seed sd of L_id ≤ seed sd of HH best-of-4 in ≥ 3 of 4 cells.
  - sim_ok = D1 ∧ D2 (claims only).

## 5. W3: certificate reliability

- **Primary certificate: EX-BET** (Theorem G5): exchangeable certification points (one per certification episode, design
  matched), known design, hi = B² max_a λ_max(M(a)) with B = 1.2 max‖ρ‖ on fold B, hedged-capital betting, δ = 0.05.
- Secondary: EX-CLT, EX-BOOT, EX-EB.
- Pre-specified improvement attempt, the only one: **I3 range-penalised certificate.** Choose λ on fold B by
  min ⟨λ, m̂_B⟩ + κ·log(1/δ)/n_C · r(λ), with κ = 1 and r(λ) = max over the 41×41 action grid of
  B²·λ_max(D_Γ*(λ)-quadratic form at a). This is convex (a max of convex functions) and solved as one SDP with grid
  constraints. Adopted as the recommended variant only if it meets C1 and cuts the median ratio of L_id by ≥ 20 %.
  Otherwise it is reported as tried.
- Units (all new):
  - GROT cells (8) × fit seeds 5-9 = 40 units;
  - dm_control cells (4) × seeds 0-4 = 20 units.
  - Rules: L_id, centre/minimax (as defined per family), reuse, blind, hh_lift, zc → 7 per unit, 420 bounds.
  - Synthetic exact-truth check: worlds gauss, uniform, t3clip × n ∈ {200, 1000, 5000} × rules {L_id, lift}, 1000
    replications, base RNG seed 2000 (fresh).
- Coverage event (strict): UCB ≥ measured population risk.
  - Also reported: the Monte Carlo se of the measured risk, and the expected strict coverage of a perfectly calibrated
    95 % bound given that noise.
- Criteria:
  - **C1 (validity, gate)**: EX-BET strict coverage pooled ≥ 0.95 AND every rule ≥ 0.90 AND every cell (all seeds × rules)
    ≥ 0.90 AND synthetic coverage ≥ 0.94 in every (world, n, rule) cell.
  - C2 (tightness claim): median UCB/measured ≤ 2.0 for L_id.
  - C3: EX-CLT pooled strict coverage ≥ 0.93.
- Tightness is reported per rule (median and 90th percentile ratio), with the slack split into its variance part
  (σ√(log/n)) and its range part (hi·log/n).

## 6. Decision table (implemented in `decide_v4.decide`)

Gates:
- **theory_exact** = T0 ∧ N1_pop ∧ N4_pop.
- **G_primary**: section 4.1.
- **C1**: section 5.

| theory_exact | G_primary | C1 | Label | Paper |
|---|---|---|---|---|
| no | any | any | **HOLD** | No writing. Diagnose the code or theory error (population mismatch = bias). Resubmission waits. |
| yes | yes | yes | **FULL** | Statistics and Computing. General identification theorem, nonlinear-in-ξ corollary, real-data gain of PI-UN over reuse and blind (Holm), valid finite-sample certificate with measured tightness. Simulator family reported either way. |
| yes | yes | no | **FULL_NO_FS_CERT** | Statistics and Computing. As FULL, but the finite-sample certificate is reported as failing C1 (cells named, bias vs spread analysed). Only the asymptotic certificate is offered, with its coverage. |
| yes | no | yes | **NARROW** (fallback ii) | Theory + exchangeable certificate + simulators. G2F is reported as a negative case (if G_R1 fails) or as a conditional illustration under A2 (if only KN passes), with the failed primary disclosed. Venue: Statistics and Computing as a shorter methods paper, or EJS. |
| yes | no | no | **THEORY_NOTE** | A short identification note (theorem + examples + limits). Empirical claims are dropped. Venue decided by the user. |

Claims added or excluded within a label:
- W1:
  - N1_n pass → "identified risk accurate at n = 20 000".
  - N1_n fail but noise-not-bias → state the finite-n error and its n^(−1/2) decay.
  - Otherwise exclude finite-n accuracy.
  - N2 → features extend to smooth nonlinear loadings, else exclude.
- G2F:
  - H_G3 → parity with HH;
  - LOYO → temporal robustness;
  - G2_primary → second trait pair.
- Simulators:
  - sim_ok → transport beats reuse, else reported as negative or neutral;
  - D3_determinism → seed determinism.
- Certificate: C2 → "within a factor 2"; C3 → "asymptotic certificate approximately calibrated"; I3_adopt → variant
  recommended.
- **Always excluded**: beating zc; a rank-aware rule; rich or universal feature spaces.

The unit test checks the following:
- all 2^16 boolean outcomes map to exactly one label;
- the label is monotone in each gate;
- no claim appears without its criterion;
- the threshold edges behave as written: 20/25 passes and 19/25 fails, the Holm step-down, the slope window, the per-cell
  floor of 0.90.

## 7. Analysis pipeline and summary schema

Each part writes per-unit JSON to `strengthen/out_v4/<part>/`. Scripts print only status and timing, never outcome
numbers. An analysis script per part writes `out_v4/summary_<part>.json`. `merge_v4.py` assembles `out_v4/summary.json` with
the keys read by `decide_v4.criteria` (see `example_summary()`):
- `software_tests_pass`;
- `w1.{nl3b_pop_relerr, nl3b_relerr_n20k, nl3b_relerr_by_n, nl3b_lid_share, nl3b_zc_share, nl3b_hh_share, nl3_gen_*, n2.{NL1,NL2,NL4}}`;
- `g2f.pair1.{folds[25], p_reuse, p_blind, p_hh_noninf, kn_lid_beats_reuse_folds, loyo[8]}`, `g2f.pair2`;
- `sim.cells.{R-MD,R-GO,F-MD,F-GO}`;
- `w3.{bet_pooled, bet_per_rule, bet_per_cell, synthetic_min_cover, clt_pooled, median_ratio, i3}`.

Results are read only after the whole part has finished. The verdict file `out_v4/verdict.json` is written by
`decide_v4.py` before the paper is drafted.

## 8. Compute budget (4 CPUs, no GPU, single-thread processes: `OMP/MKL/OPENBLAS_NUM_THREADS=1`, `torch.set_num_threads(1)`)

Basis for the estimates: the go/no-go logs (G2F about 90 s per split with known noise; W1 36-103 s per world-seed; GROT
unit about 300 s), dm_control at 60-100 µs per control step (measured), and about 25 ms per small SDP.

| Part | Units | Est. CPU-s / unit | Est. CPU-h | Budget ×2 |
|---|---|---|---|---|
| T0 software tests (genkd) | 1 | — | 0.5 | 1 |
| W1 NL1-NL4, seeds 10-14, all bases | 20 | 400 | 2.2 | 4.4 |
| W1 NL3b n-sweep (3 n × 5 seeds) + population risk | 15 | 600 | 2.5 | 5 |
| W3 synthetic (18 cells × 1000 reps × 2 rules) | — | — | 1 | 2 |
| W3 GROT seeds 5-9 (incl. I3) | 40 | 450 | 5 | 10 |
| W2-b dm_control smoke + 4 cells × 5 seeds (incl. certificates) | 21 | 900 | 5.3 | 10.5 |
| W2-a G2F pair 1, 25 folds (3 SDPs/pair, 20 lifts) | 25 | 1800 | 12.5 | 25 |
| W2-a G2F LOYO, 8 folds | 8 | 2000 | 4.4 | 8.9 |
| W2-a G2F pair 2, 25 folds | 25 | 1800 | 12.5 | 25 |
| EC download + ridge, bootstrap, analysis | — | — | 0.5 | 1 |
| **Total** | | | **≈ 46 CPU-h** | **≈ 93 CPU-h ≈ 23 h wall on 4 CPUs** |

Cost-only rule, fixed now: if the first G2F fold takes more than 2× its estimate, the pairs per test environment drop from
200 to 100 for all G2F folds. Only the timing log may be read for this decision.

Run order:
0. Download the EC file and COMPETITION_DATA_README.docx (licence re-check); record checksums.
1. genkd.py + T0 tests. Stop if T0 fails.
2. W1 (cheap; validates the general code end to end).
3. W3 synthetic, then GROT seeds 5-9.
4. dm_control smoke test, then 20 units.
5. G2F pair 1 (25 folds) → LOYO → pair 2.
6. Per-part analysis → merge → decide_v4.py → verdict.json → paper.

Wall time with 4 parallel single-thread workers: about 12 h nominal, 23 h with margin. Writing and code time is
separate: about 3 days of code, then the paper rewrite.

## 9. Deviations

Allowed without changing a criterion:
- a crash fix that does not change the estimand, noted in `out_v4/DEVIATIONS.md` with time and reason;
- the cost-only rule of section 8.

Anything else is a deviation:
- a changed threshold, arm, basis, split, trait pair or rule;
- re-running with other seeds after seeing results.

A deviation is reported in the paper with the pre-registered result shown first.
