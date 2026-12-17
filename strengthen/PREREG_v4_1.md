# PREREG v4.1: the strengthened counterfactual-transport paper

Written 2026-12-17, **before any confirmatory v4/v4.1 run**. It replaces `PREREG_v4.md` (kept unchanged for history) and
answers every item of `REVIEW_prereg_v4.md` (changelog, section 12). The decision is computed by
`strengthen/scripts/decide_v4_1.py`. Its unit test, `strengthen/scripts/test_decide_v4_1.py`, enumerates every outcome.
The thresholds are constants in that file and are not changed after the first confirmatory run. Any later change is a
deviation and is reported in the paper as such (section 11). The target venue is still open, so the text is venue-neutral.
Section 10 holds every venue-dependent item.

Status at the end of this file: **ready to freeze** (section 13).

---

## 0. What has been seen before the freeze

### 0.1 Seen before v4 (unchanged from PREREG_v4 section 0)

- W1 go/no-go: worlds NL1, NL2, NL3, NL3b, seeds 0-2. This includes the narrow N1 failure: identified-risk error 3.8 % vs
  3 %, per seed 0.1 / 4.0 / 7.2 %.
- W2 go/no-go: G2F, random 70/30 splits, seeds 0-4, basis (1, m, s), known noise. **Void as evidence.** It used basis
  (1, m, s), which violates A1, with a min-norm pin of the unidentified Γ_00/Γ_ss split. Shares seen: reuse 19.8-49.0,
  L_sym 29.1-51.0, oracle 42.4-61.3.
- W3 go/no-go: GROT cells, fit seeds 0-4 (280 bounds). BET covered 280/280, CLT 0.939, median ratio for L_sym 1.74.
  Synthetic check with its RNG streams.
- G2F schema counts and the file checksum `sha256 5fd2bfc4…37fd` (`ext/g2f/trait.csv`).
- The A1 violation of (1, m, s), found by reading code.

### 0.2 Seen while writing v4.1 (all quantities below were computed **after** v4 and **before** this freeze)

Everything listed here is a code test, a timing, a schema count, or a model-based functional of **training** second moments.
No held-out outcome was read, and no rule was scored against an observed outcome.

**(a) Software tests T0 for the new general code** (`scripts/genkd.py`, `scripts/test_genkd.py`; full run of 50 instances,
200 extremisers; log in `out_v41_prefreeze/T0_full.log`; 87.5 s). All 9 tests pass.

| test | what | worst value seen | tolerance |
|---|---|---|---|
| T0(a) | A1 + A2: genkd = pid (L_sym, interval, certificate) | 1.4e-8 / 3.0e-8 / 2.3e-8 | 1e-6 |
| T0(b) | poly2 (A1 fails): R(L_id) constant over 200 extremisers of 𝒮 | relative spread 4.5e-8 (reuse: 0.72) | 1e-4 |
| T0(c) | interval endpoints attained by feasible points | pass | 1e-4 |
| T0(d) | q = 1, unknown noise, N_lb = 0: sym L_id = I/2, minimax rule = I/2 | pass | 1e-6 / 1e-5 |
| T0(e) | minimax SDP value = max_𝒮 R(L*) | 6.9e-8 | 1e-5 |
| T0(f) | exact moments: R(L_id; Γ_true) = identified value | 7.1e-9 | 1e-6 |
| T0(g) | dim ker D as predicted (A1/A2; unknown noise; poly2; binary code; (1, m)) | exact | exact |
| T0(h) | binary code (1, m, s) + unknown noise: R(L_id) constant | 4.4e-8 | 1e-4 |
| T0(i) | 𝓛_id empty where the theory says so | exact | exact |

Two findings came out of writing the tests. Both are theory corrections, not data results:
- **T0(d) in v4 was wrong.** For q = 1 under unknown noise, the minimax rule is **I/2**, not the blind rule. The worst
  case puts all variance either in the shared part or in the noise, so L = I/2 equalises the two. T0(d) is corrected.
- **Unknown noise empties or trivialises 𝓛_id** (new item G2(3b) in section 2):
  - under A1 (d = 2, generic pairs), 𝓛_id = {I/2}, so the identified-risk rule ignores the features;
  - for the binary code (1, m, s), 𝓛_id is empty for cross-tester pairs;
  - for poly2, 𝓛_id is empty for every pair with a ≠ a'.

  This is why the unknown-noise primary is the minimax rule PI-UN, not L_id.

**(b) G2F model-based power check** (`scripts/g2f_prefreeze.py`, output `out_v41_prefreeze/g2f_prefreeze.json`).
- Data: repetition 0 of the primary cross-fitting (fold seed 5100), fold 0, **training environments only**: 173
  environments, 100 521 plots, 4 372 hybrids; the test environments are dropped first. This set covers 80 % of the
  environments, and each of them is a test environment in another fold. Only second moments and N_rep were computed from
  their outcomes. That disclosure is part of the record.
- Pair sample: 10 training environments × 100 pairs = 1 000 pairs.
- Every number is a model-based worst/best case over the identified set 𝒮 of a model, aggregated over the 1 000 pairs.
  Exact Charnes-Cooper SDPs are used for the ratio "share". Nothing was evaluated against observed outcomes.
- The decision rule for this check was written to `out_v41_prefreeze/POWER_RULE_written_before_reading.txt` while the
  script was running and before its output was read. In summary: the primary is UNWINNABLE iff
  max_𝒮 share(PI-UN) < 5, or max_𝒮 gain over shrunk reuse < 2, or max_𝒮 gain over blind ≤ 0. If it is unwinnable, the
  primary is redesigned in a pre-declared order; thresholds are never lowered.

Training-only quantities seen:
- N_rep = [[0.320, −0.008], [−0.008, 0.113]] (standardised traits).
- Primary model (1, m), unknown noise N ⪰ N_rep: η_n = 0.516, τ = 0.026, dim ker D = 4.
- Secondary (1, m, s): η_n = 0.928, dim ker D = 9 (unknown noise) / 6 (known).
- q = 1: η_n = 0.317.
- Shrunk-reuse matrix L_sr = [[0.730, 0.012], [0.008, 0.888]].
- q = 1 PI-UN = I/2.
- 18 % of hybrids have tester LH195.
- 66 of 1 000 pairs are cross-tester; for these, 𝓛_id under unknown noise is empty.

Model-based shares (100 = noise floor, 0 = blind). Range over 𝒮, with the value at the max-min-eigenvalue centre:

| quantity | over 𝒮, unknown noise (primary set) | over 𝒮, A2 (N = N_rep) |
|---|---|---|
| share PI-UN | [−58.7, 70.2], centre 31.5 | [56.8, 70.2], centre 60.9 |
| gain PI-UN − shrunk reuse | [−14.1, 95.9], centre 17.1 | [−14.1, 3.4], centre −3.8 |
| gain PI-UN − blind | [−58.7, 70.2], centre 31.5 | [56.8, 70.2], centre 60.9 |
| gain PI-UN − reuse | [−9.7, 170.3], centre 40.8 | [−9.7, 22.7], centre 5.8 |
| gain KN L_id − shrunk reuse | [−4.6, 22.2], centre 10.0 | [−4.6, 8.8], centre 5.7 |
| gain shrunk reuse − reuse | [3.9, 82.5], centre 23.7 | [3.9, 21.2], centre 9.6 |
| secondary (1, m, s): gain PI-UN − shrunk reuse | [−18.6, 195.9], centre 12.4 | n/a |

**Verdict of the pre-declared rule: winnable (not UNWINNABLE, not WEAK).** PI-UN with basis (1, m) stays the primary.
The thresholds stay as they are.

**Honest expectation, stated now.** The outcome depends on how much of the unshared variance exceeds the replicate noise:
- If A2 nearly holds (N ≈ N_rep), the model puts PI-UN's gain over shrunk reuse in [−14.1, 3.4], centre −3.8, so H_G1 is
  expected to fail.
- If the unshared variance is well above N_rep, PI-UN is expected to win.

The void go/no-go reuse shares (20-49) do not decide between the two regimes. **We therefore predict, before any run,
that G_primary may well fail on H_G1.** The criteria are not adjusted for this. The known-noise rule (KN L_id) is kept as a
pre-registered secondary with a conditional claim (section 4.1).

**(c) Timing** (same run; single thread, CLARABEL through DPP-compiled cvxpy; 1 000 pairs; no SCS fallback, no failure):

| SDP per query pair | mean ms | p90 ms | max ms |
|---|---|---|---|
| PI-UN minimax, (1, m), unknown noise | 3.6 | 4.8 | 75 |
| KN minimax, (1, m) | 2.9 | 4.0 | 23 |
| PI-UN minimax, (1, m, s) | 4.4 | 5.9 | 31 |
| KN minimax, (1, m, s) | 3.8 | 5.1 | 39 |
| dual certificate at a rule | 3.8 | 4.3 | 17 |
| sharp interval (2 SDPs) | 6.8 | 7.9 | 18 |
| closed-form L_id (KKT) | 0.46 | 0.6 | 22 |

The v4 assumption of "25 ms per small SDP" was 5-8× too pessimistic for these sizes. Section 9 re-derives the budget from
these numbers.

**(d) dm_control model structure and timing** (no episode outcome was recorded):
- reacher-hard: control step 0.02 s = 1 physics step; ctrlrange [−1, 1]; gear 0.05; bodies arm, hand, finger; shoulder
  unlimited, wrist limited ±2.79 rad. 56 µs per `env.step`; reset + 10 steps 0.68 ms.
- finger-turn_hard: control step 0.02 s = 2 physics steps; gear (30, 15); site `tip` is on the **spinner**, and the
  fingertip is geom `fingertip` on body `distal`. 97 µs per `env.step`; reset + 10 steps 1.2 ms.

The v4 figure of 60-100 µs per control step is therefore a real `env.step` time (the review's concern does not apply). The
v4 text "finger `tip` site" would have tracked the spinner; it is corrected in section 4.2.

**(e) G2F schema** (no outcome): 217 environments, 45 locations (5 with one environment), 8 years; hybrids per environment
22-1 192 (median 392).

**(f) Decision code**: `test_decide_v4_1.py` passes (24 tests). The full enumeration of all 2^26 = 67 108 864 boolean
outcomes passes as well (`out_v41_prefreeze/decide_full_enum.log`, 294 s on 4 CPUs).

### 0.3 What is confirmatory

- Everything below uses new seeds, new folds and new evaluation sets.
- NL1-NL3b and the GROT cells are replications on fresh randomness. NL4, the misspecified certificate world, the
  dm_control cells (including R-NL), and every G2F analysis with the general code have never been run.
- The power-check fold (repetition 0, fold 0) is part of the confirmatory design. Its test outcomes are unread.

---

## 1. Positioning

A computational-statistics methods paper: **a computational framework for partial identification of cross-action
(counterfactual) transport in random-coefficient models, with software and a real-data benchmark.**

What is classical, and is cited as such:
- Lagrangian duality and robust minimax-MSE / Wiener SDPs: Ben-Tal and Nemirovski 1998; Eldar, Ben-Tal and Nemirovski 2005.
- Minimax linear estimation by convex programming: Donoho 1994; Juditsky and Nemirovski 2009.
- Partial identification: Manski 2003; Tamer 2010; Molinari 2020.
- Non-identification of joint counterfactual laws: Heckman, Smith and Clements 1997; Fan and Park 2010.
- Random-coefficient covariances: Hildreth and Houck 1968; Swamy 1970.
- PSD completion: Grone et al. 1984; Bakonyi and Woerdeman 2011.
- Betting confidence sequences: Waudby-Smith and Ramdas 2024 (JRSSB 86(1), 1-27); Ville 1939; Bahadur and Savage 1956.
- GxE models: Finlay and Wilkinson 1963; Smith, Cullis and Thompson 2001; Jarquín et al. 2014.
- Multiway-cluster bootstrap: Owen 2007; Cameron, Gelbach and Miller 2011.

What is claimed as new (and nothing else):
1. The kernel of the factual map D for an arbitrary finite feature basis, including A1 failure, together with the
   unknown-noise null space (−E_00 ⊗ Z, Z) and its consequence for 𝓛_id (G2(3b)).
2. The identified-risk rule subspace 𝓛_id and the identification ⇒ SDP bound ⇒ certificate chain for transport. Each step
   is computed by one SDP or a closed form.
3. An exchangeable betting certificate with a stated validity theorem, deterministic or stated range assumptions, and
   tightness measured as a function of n.
4. Software (genkd) and a benchmark protocol on G2F with real counterfactual truth.

G3 (nonlinear in ξ) is presented as a remark, not a contribution.

**The factual-only restriction on G2F is a benchmark device and is stated in the abstract.** G2F contains cross-hybrid
data. The benchmark measures how much cross-action coupling factual second moments recover. The privileged FA/BLUP-type
oracle that uses the cross-hybrid data appears in the **same** table as the primary result.

**Headline rule per claim type (fixed now; S-9):**
- real data: PI-UN;
- simulators: L_id (A1/A2 hold there);
- certificate: L_id.

One table in the paper shows every arm in every study.

**Not claimed in any outcome:** beating the zero-skew completion; a rank-aware rule; support for rich or universal feature
spaces; minimaxity among all measurable rules without Gaussianity.

## 2. Theory (proved in full in the paper; sketches fixed here)

Notation is as in PREREG_v4 section 2, with one change. The factual map in coefficient space is
D(Γ, N)_l = Σ over **ordered** (j, k) of c^l_jk Γ_jk + [l = 0] N. Here φ_jφ_k = Σ_l c^l_jk h_l with c^l_jk = c^l_kj, and
no "sym" appears (A-1). The scalar example then reads X_11 = 2E, X_02 = X_20 = −E. Its a²-coefficient is 2E − E − E = 0.

**G1** is as in v4, with the converse in (3) restated (review §1):
- If 𝒮 contains a point with Γ ≻ 0 and N ≻ N_lb (strict feasibility), then a linear functional is constant on 𝒮 iff it
  lies in range(D*).
- If Γ is low-rank and 𝒮 has empty interior (typical of GROT and dm_control), the PSD constraints may identify more.
  𝓛_id, computed from ker D, is then sufficient but not necessary.

All "iff" statements carry this condition.

**G2** is as in v4, with these changes:
- (2) 𝓛_id = {L : 2⟨L, V X Uᵀ⟩ = −tr Z for all (X, Z) ∈ ker D} may be empty. It is empty iff this linear system is
  inconsistent.
- (3) L_id = argmin over 𝓛_id of R(L; Γ_c, N_c). L_id is the best rule **among rules whose risk is identified**. Its
  worst-case risk can exceed the minimax rule's, so the paper never calls it "the optimal rule".
- (3b, new) Under unknown noise with any N_lb, every element of 𝓛_id has sym L = I/2, because φ_0 ≡ 1.
  - Under A1 with d = 2 and pairs whose τ-odd constraints span the skew matrices, 𝓛_id = {I/2}.
  - If ker D has a τ-even direction X with ⟨·, V X Uᵀ⟩ forcing sym L = 0 (cross-code pairs of a binary code; poly2 with
    a ≠ a'), then 𝓛_id = ∅.
  - Consequently, under unknown noise, only the minimax rule uses the features. This is checked by T0(d) and T0(i).
- (6) The minimax rule is a **per-pair** minimax: each pair has its own worst-case (Γ, N). A rule that is minimax over a
  family of pairs, with one common Γ, is less conservative. This is stated, because it is one reason PI-UN may sit near
  I/2.

**G3** is a remark (see section 1).

**G4**:
- (i) "Support functions are non-decreasing in q" holds for **nested** bases. "dim ker D ~ q²d²/4" holds under A1.
- (ii) Stated for the unrestricted class of PSD kernels with a prescribed diagonal. For smoothness-restricted classes
  (RKHS balls, Lipschitz), nearby actions are informative. This case is stated as open.
- (iii) Unchanged.

**G5 (certificate)**. The assumptions now include **model correctness**: the loading lies in span(φ) and (Γ, N) ∈ 𝒮, so
that weak duality applies. g ≤ hi almost surely is required.
- In dm_control, hi is **deterministic**. The target μ is clipped to the workspace disc of radius R_ws, computed from the
  model geometry by kinematics only. Hence ‖ρ‖ ≤ 2 R_ws, and B = 2 R_ws.
- In GROT and the synthetic worlds no deterministic bound exists. B = 1.2 max‖ρ‖ is fixed on fold B, and the claim is
  **"valid conditional on ‖ρ‖ ≤ B"**. The fold-C exceedance count is reported. Exceeding points are not dropped; an
  exceedance is counted as a failure of the conditional claim for that unit.

The slack O(σ√(log(1/δ)/n) + hi·log(1/δ)/n) is reported, split into its two parts.

**Theory gate (not numerical).** All proofs are written in full and checked by one internal review pass before the paper is
written. A proof that fails is dropped, and its numerical check is reported as exploratory.

### 2.1 Code (written: `scripts/genkd.py`)

1. Product reduction: greedy Gram-Schmidt on the products φ_jφ_k evaluated on the support sample, constant first,
   relative tolerance 1e-6 on normalised columns. This yields (h_l, c^l_jk) with exactness checked to 1e-6.
   - Weights w_l = 1 for a selected square product, 1/2 otherwise. This is the Frobenius geometry of pid's T under A1.
2. Moment regression on h, with a cluster-robust covariance (environment / episode clusters), and
   η_n(δ = 0.05) = √(χ²_{dim, 0.95} λ_max(W^{1/2} Σ̂ W^{1/2})).
   - Under unknown noise, N enters coefficient l = 0 with weight 1. The N block is not rescaled (A-12).
3. ker D: SVD null space of D on symmetric (Γ, N'), orthonormal in the joint Frobenius product.
4. η = max(1.05 τ, η_n, 1e-8), where τ is the completability distance. The centre is the max-min-eigenvalue SDP.
5. L_id: equality-constrained QP by its KKT system. Emptiness is reported when the system is inconsistent (residual
   > 1e-8(1 + ‖b‖)).
6. Interval, dual certificate and minimax SDPs: DPP-parameterised, CLARABEL with SCS fallback. A pair where both solvers
   fail gets the blind rule and is counted as a failure; the failure counts are reported.
7. zc (A-2): L = K M⁻¹ at the minimum-norm representative of the centre's class modulo ker D. The norm is the joint
   Frobenius norm on (Γ, N − N_lb) with unit weights; under A1/A2 this is the old Π_+ completion.
8. HH lifts as before (`cwk.kernels.bm_lift`).

**T0 (gate; tests code, not hypotheses):** the 9 tests of `test_genkd.py` with the tolerances of section 0.2(a). The
review's change is adopted: 1e-4 for the extremiser tests (b), (c), (h), tight tolerances for the exact-algebra tests. (f)
is 1e-6 because the centre is an SDP solution. T0 is re-run on the frozen commit as step 1 of the run order. It passed
before the freeze.

## 3. W1: numerical checks

The settings are as in v4 (d = 2, factual n = 20 000, 300 query pairs, known N), with these changes:
- Seeds 10-14.
- Bases lin, poly2, poly3, poly4, rff6, all run with genkd.
- CV (A-5): 2-fold factual CV. Loss = held-out mean squared error of the vech(ρρᵀ) entries, unweighted, each off-diagonal
  entry counted once. Ties go to the smaller q.
- Arms: blind, reuse, L_id, minimax, zc, hh_single (rank 4, 20 restarts: mean), oracle.
- Worlds NL1-NL3b unchanged. NL4 as in v4.

**Truth.** K(a', a), C(a') and M(a) by Monte Carlo with 2·10⁵ draws per pair (as before), for the shares.

**Population (identification) check: the HOLD gate (B-2).** For world W ∈ {NL3b with lin2 (A1 holds), NL3 with poly2
(A1 fails)} and each seed:
1. Draw 2·10⁶ (a, ξ, ν) from the world (stream `20 000 + seed`). Compute **m_pop**: the moment-regression coefficients
   t_pop on h(a) from these draws. At this size the regression error is negligible next to the tolerance; its η is reported.
2. Run genkd on t_pop with η = max(1.05 τ, 1e-8) (population mode: no statistical η). This returns the centre, L_id and
   the identified risk R_id(pair) = R(L_id; Γ_c, N_c).
3. Truth of R(L_id) per pair, with **common random numbers**: the **same** 2·10⁶ ξ draws, evaluated at the pair's actions,
   give K, M, C and hence R_true(L_id).
4. Metric: relerr = mean over pairs and seeds of |R_true − R_id| / R_true. Also reported signed (M-4).
5. se: batch means. Split the 2·10⁶ draws into 20 batches of 10⁵, recompute the whole chain per batch, and take
   se = sd(batch relerr) / √20.
6. Gate: relerr ≤ **max(0.01, 3·se)**. The se is reported.

Constants `W1_POP_TOL`, `W1_POP_SE_MULT`. N1_pop is NL3b; N4_pop is NL3-poly2.

**What a failure means (stated now):**
- T0 failing means a code error.
- T0 passing and N_pop failing means either a theory error or a code path used only at population scale (product
  reduction on the MC support, conditioning). It is diagnosed before any writing.

T0 remains a separate gate on exact moments.

**Finite-n (N1).**
- n ∈ {20 000, 80 000, 320 000} are **nested** prefixes of one stream per seed. They share the pairs and the truth (A-8).
- N1_n: error at 20 000 ≤ 0.03 (unchanged).
- **N1_noise_not_bias (S-13), one-sided.** All three conditions are required:
  - N1_pop holds;
  - the upper limit of a seed-bootstrap 95 % interval for the log-log slope of the mean absolute relative error over the
    three n is ≤ −0.25 (2 000 resamples of the 5 seeds, seed 31);
  - the error at n = 320 000 is ≤ max(0.01, 3·se_320k).

  A fast (1/n) decay therefore passes. A 1 % bias does not pass unless it is within the population tolerance.
- Reported, not a criterion: a regression of squared error on 1/n across seeds (its intercept estimates bias²).

**Other criteria (constants in decide_v4_1.py), each with a claim or exclusion (S-12):**
- N1_acc (NL3b): L_id ≥ zc − 1 and ≥ hh_single mean − 1.
- N4_n (NL3-poly2): error at 20 000 ≤ 0.05.
- N4_acc: L_id ≥ zc − 1. A failure produces the **claim** "worse than zc under A1 failure (limitation)".
- N2: unchanged.

**Reported, no gate:**
- width/tr M per basis;
- the rank-restricted diagnostic;
- the seed spread of signed errors.

## 4. W2: evidence breadth

### 4.1 G2F, primary real-data study

Data, licence and untrusted reading are as in v4.
- Pair 1: (yield, grain moisture). Pair 2: (yield, plant height).
- M-10: each pair uses the plots with both of its traits present. The pair-2 set is defined independently of pair 1.

**Mapping** (A-3, A-10):
- unit = environment; action = hybrid;
- m = standardised per-hybrid mean Silk_DAP over **training** environments;
- s = +1 if `Hybrid_Parent2 == "LH195"`, else −1. A missing parent is coded −1 and its count is reported;
- filters, applied per fold: ≥ 3 training environments and silking present;
- μ(a) = hybrid main effect, leave-one-environment-out within training;
- one context bin.

**Bases (B-1):**
- **Primary: (1, m).** Its products 1, m, m² are independent, so A1 holds (T0(g)).
- **Secondary: (1, m, s)**, the real-data instance of A1 failure.

**Arms** (every arm with its tuning budget; S-2):

| arm | role | basis | noise | tuned parameters / budget |
|---|---|---|---|---|
| **PI-UN** | **primary** | (1, m) | N ⪰ N_rep (unknown) | η = η_n (deterministic) |
| KN L_id | secondary (G_KN) | (1, m) | N = N_rep (A2) | η_n |
| KN minimax | reported | (1, m) | N = N_rep | η_n |
| L_id-UN | reported (= I/2 by G2(3b)) | (1, m) | unknown | none |
| PI-UN q = 1 | reported (= I/2) | (1) | unknown | none |
| **shrunk reuse** | **H_G1 comparator** | (1) | N = N_rep | none: L_sr = Γ̂_00(Γ̂_00 + N_rep)⁻¹, Γ̂_00 = PSD-clip(m̂_0 − N_rep), i.e. the BLUP of the common environment effect |
| reuse | reported | | | none |
| blind | H_G2 comparator | | | pooled hybrid main effect |
| zc | reported | (1, m) | A2 | none |
| HH | H_G3 comparator | (1, m) | N_rep | rank 4; 20 single restarts (mean, min, max); best-of-4 by fit loss; best-of-20 |
| sec-PI-UN, sec-KN L_id | secondary (G_SEC) | (1, m, s) | unknown / A2 | η_n. L_id-UN empty on cross-tester pairs (minimax used and counted) |
| ec_ridge | **mandatory reported** | — | — | ridge on the 765 environmental covariates (file 6_), predicting the environment-mean residual; α by 5-fold environment CV over a 30-point log grid in [1e-3, 1e4] |
| ec × hybrid factorial | **mandatory reported** | covariates × (1, m) | — | ridge on covariate × basis interactions, the same α grid; a Jarquín-type reaction norm restricted to factual data |
| pi_un_ec | reported | (1, m) | unknown | PI-UN on the ec_ridge residuals |
| **FA/BLUP-type oracle** | **in the main table; privileged** | (1, m) | N_rep | free-Γ least squares on 300 random cross-hybrid plot pairs per training environment, **PSD-projected** (eigenvalue clip), then BLUP. Cited as the FA/BLUP family (Smith et al. 2001). It also measures basis adequacy (A-4) |

If the EC file cannot be downloaded, the two EC arms are reported as "not run", and the paper does not say that
environmental covariates were considered.

Matrix completion and AMMI/GGE need cross-hybrid data. They belong to the oracle's family and are out of scope; the paper
says this in one sentence.

**Target and truth:**
- In a test environment, given one plot of hybrid a, predict the plot mean of hybrid a' ≠ a.
- **500 pairs per test environment** (capped at the number of ordered distinct-hybrid pairs). This number is re-derived
  from the measured timing (section 9); the cost rule in section 9 may lower it.
- Metrics:
  - risk; the transport share 100 (R_blind − R)/(R_blind − R_floor), with R_floor = tr N_rep / n_plots(a');
  - **absolute risks next to every share** (M-8: the fold-level denominator is reported);
  - the oracle-normalised share.
- Stated limitation: R_floor ignores a''s outside-basis GxE, so shares are compressed.

**Splits:**
- **Primary**: 5 repetitions × 5-fold environment-level cross-fitting = 25 folds. Fold seeds **5100-5104** (new namespace,
  M-6); pair seeds 5200 + fold index.
- Robustness (secondary):
  - **leave-one-year-out** (8 folds);
  - **leave-one-location-out** (45 folds; 5 locations have one environment, and all are kept).
- Pair 2: the same 25 folds.
- **Cold-start variant (secondary; S-4)**, on the 25 primary folds of pair 1:
  - Per fold, 20 % of eligible hybrids are drawn as "cold" (seed 5300 + fold). All their plots in training environments
    are removed before μ, the moments, HH and the oracle are fitted.
  - Only their silking dates are kept, to define m. Maturity is a pre-season hybrid attribute; this is a stated proxy.
  - μ(a') for a cold hybrid = linear regression of warm main effects on (1, m). All arms share it.
  - Pairs: a warm, a' cold, 200 per test environment.

**Confirmatory family, pair 1 (S-6, gatekeeping):**
- H_G1: R(PI-UN) < R(**shrunk reuse**).
- H_G2: R(PI-UN) < R(blind).
- These two are tested by Holm at α = 0.05 (one-sided).
- **H_G3** (non-inferiority, R(PI-UN) < mean_k R(HH single k) + 0.01 (R_blind − R_floor)) is tested at α = 0.05 **only if
  H_G1 and H_G2 are both rejected** (serial gatekeeping, FWER ≤ 0.05).
- A-11: the comparator's per-pair loss is the mean over the 20 restarts, taken before the bootstrap.

**Inference (S-3):**
- Per repetition r, pool the 5 folds' test pairs, so every environment appears once.
- Δ = mean per-pair loss difference.
- **Primary bootstrap: two-way (location × year) pigeonhole bootstrap** (Owen 2007): resample the 45 locations and the 8
  years independently with replacement. Each sampled environment enters with multiplicity (location count) × (year
  count). 2 000 resamples, seed 7.
- p_r = (1 + #{b : Δ*_b − Δ ≤ Δ}) / 2001, with the recentred null.
- **Reported p = max over the 5 repetitions.**
- Sensitivity, reported: an environment-cluster bootstrap.
- Stated: p conditions on the fitted rules and ignores training-set variability. The 25 fold counts are not 25 independent
  trials: "≥ 20 of 25" is a stability statement.

**Count criteria (pair 1, 25 folds):**
- G_R1: oracle share ≥ 10 in ≥ 20 folds. This is a **sanity condition** that the basis carries shared disturbance. It is
  not evidence for the method (M-2).
- G_P1: R(PI-UN) < R(shrunk reuse) in ≥ 20 folds **and** mean (share_UN − share_SR) ≥ 2.
- G_P2: share_UN ≥ 5 in ≥ 20 folds.

**G_primary = G_R1 ∧ G_P1 ∧ G_P2 ∧ H_G1 ∧ H_G2.**

**Secondary criteria** (each only adds a claim; one-sided, unadjusted, and labelled secondary in the paper):
- G_LOYO: share_UN > share_SR in ≥ 75 % of years (6 of 8).
- G_LOLO: the same in ≥ 75 % of locations (34 of 45).
- G2_primary: G_primary on pair 2, with its own gatekept family.
- G_KN: KN L_id beats shrunk reuse in ≥ 20 of 25 folds.
- G_COLD: cold-start PI-UN vs shrunk reuse, p ≤ 0.05 (two-way bootstrap).
- G_SEC: sec-PI-UN beats shrunk reuse in ≥ 20 folds with p ≤ 0.05.

**Reported** (descriptive, and labelled so):
- the identified-set width;
- the **set width instead of "oracle inside"** (M-3; containment is also given but called uninformative under unknown
  noise);
- the τ-even null-direction contribution and the count of empty-𝓛_id pairs in (1, m, s);
- the symmetric-part mismatch;
- asymptotic two-way-cluster certificates for PI-UN and KN, aggregated per fold (one dual SDP per fold and rule), with
  coverage against the fold risk;
- **an A4 diagnostic**: the distribution of (m, s) by region × year bin, plus a region × year-stratified moment-regression
  sensitivity fit of PI-UN.

No finite-sample certificate is claimed on G2F (the action design is unknown).

**Misspecification is stated**: GxE is not rank-q in the basis.

### 4.2 W2-b: simulated parameter-shift cells (dm_control 1.0 / MuJoCo; never run). Renamed from "natural disturbance" (S-8)

- Episode:
  - draw physics parameters ξ and the context state H from the suite's reset distribution (task seed = episode seed);
  - apply a constant command x ∈ [−1, 1]² for k control steps.
- Outcome y(x) ∈ R² (A-6):
  - reacher: world (x, y) of body `finger`;
  - finger: world (x, z) of geom `fingertip` on body `distal`. The spinner's `tip` site is **not** used.
- The counterfactual truth comes from deterministic replay from the saved physics state with the same parameters.
- Timing (A-7): the control step is 0.02 s for both tasks (reacher 1 physics substep, finger 2), so k = 10 is 0.2 s.
- Disturbances (A-6):
  - **MD**: masses × exp(U[−0.5, 0.5]), one factor per link, with body inertia scaled by the same factor. Reacher: link 1 =
    arm, link 2 = hand and finger. Finger: proximal, distal. Damping of the two actuated dofs × exp(U[−1, 1]) each.
  - **GO**: actuator gear × exp(U[−0.4, 0.4]) per actuator. The bias U[−0.2, 0.2] per actuator is added in command space
    **before** the clip to ctrlrange [−1, 1].
- Cells:
  - R-MD, R-GO, F-MD, F-GO;
  - **R-NL (new; S-8): reacher-hard, MD, k = 50 (1 s).** The arm swings through large angles, so y(x) is strongly
    nonlinear in x.
- Data per seed:
  - fold A: 8 000 episodes, for μ(H, x) (an MLP, 2×128, sklearn early stopping), with μ clipped to the workspace disc
    (section 2, G5);
  - fold B: 8 000 episodes;
  - fold C: 4 000 episodes;
  - **evaluation: 10 000 episodes × 3 queries**, enlarged from 2 000 so that the MC se of the measured risk is ≤ 1 % of
    the risk; this se is reported per unit;
  - privileged oracle: 4 000 two-action episodes.
- μ error: the fold-B MLP residual level is reported. Because μ error is a deterministic function of (H, x), it violates
  E[b | H] = 0. The unknown-noise rules are reported as a sensitivity.
- Pooling over H in one bin rests on the independence of x and H and on the linearity of R in Γ. This is stated.
- Bases lin, linx, quad, chosen by 2-fold CV (A-5) on fold B. Arms: blind, reuse, shrunk reuse, L_id (headline), minimax,
  zc, HH, oracle. Seeds 0-4.
- Smoke test: 200 episodes, seed 99. It prints seconds per episode, per SDP and per HH restart, and no outcomes. The budget
  is re-estimated from it under the cost rule (section 9).

**Criteria (claims only; D_CELLS = the 4 original cells):**
- D1: oracle share ≥ 10 in ≥ 3 of 4 cells.
- D2: L_id ≥ max(reuse, 0) + 5 in ≥ 3 of 4 cells.
- **D_NL**: L_id ≥ max(reuse, 0) + 5 in R-NL.
- D3_vs_hh: mean over cells of (L_id − hh_single mean) ≥ −2.
- D3_determinism: L_id seed sd ≤ HH best-of-4 seed sd in ≥ 3 of 4 cells. This is **descriptive** (M-9).

## 5. W3: certificate reliability

- Primary certificate: EX-BET (G5), δ = 0.05, hedged-capital betting.
- hi as in section 2 (G5): deterministic in dm_control, conditional on B elsewhere.
- Secondary certificates: EX-CLT, EX-BOOT, EX-EB.
- **I3** is the only pre-specified improvement attempt, as in v4. Its compute is measured on the first GROT unit; the cost
  rule in section 9 applies.

**Units (A-9):**
- GROT cells (8) × fit seeds 5-9. Their basis is (1, x_1, …, x_{q−1}), linear in the action coordinates, so A1 holds.
- dm_control cells (5) × seeds 0-4. These are **the same runs as W2-b**, counted once in the budget.
- Rules: L_id, minimax, reuse, shrunk reuse, blind, hh_lift, zc (8 with centre).

**Synthetic exact-truth check:**
- worlds gauss, uniform, t3clip, all in-model, plus **misspec (new; B-3)**: the loading has an a²·B_2 term outside the
  fitted lin basis, with ‖B_2‖ equal to ‖B_1‖;
- n ∈ {200, 1 000, 5 000, 20 000}; rules L_id and lift; 1 000 replications; base seed 2000.

**Coverage event**: strict, UCB ≥ measured population risk. The MC se and the expected strict coverage of a calibrated
bound given that se are also reported.

**Coverage and tightness vs n, per family (B-3), reported as headline figures:**
- synthetic at its 4 n;
- dm_control at nested fold-C subsamples n_C ∈ {500, 1 000, 2 000, 4 000};
- GROT at 25 / 50 / 100 % of fold C.

For each: coverage, median and 90th-percentile UCB/measured per rule, and the slack split into its variance part and its
range part.

**Criteria:**
- **C1 (validity, gate)** for the in-model scope: EX-BET pooled ≥ 0.95, every rule ≥ 0.90, every cell (all seeds ×
  rules) ≥ 0.90, and synthetic in-model coverage ≥ 0.94 in every (world, n, rule).
- **C2 (tightness, gate for FULL vs FULL_LOOSE_CERT; B-3)**: median UCB/measured for L_id ≤ 2.0 on the **dm_control cells
  at n_C = 4 000**. This is the real-sized family where the finite-sample certificate applies; G2F has none.
- C1_misspec (claim only): coverage ≥ 0.94 in every misspec (n, rule) cell.
  - A pass is reported as a finding outside the theorem's assumptions.
  - A failure produces the claim "validity is conditional on the model".
  - It does not gate: the theorem assumes a correct model, so a gate there would test the assumption, not the code.
- C3: EX-CLT pooled ≥ 0.93.
- I3_adopt as in v4.

## 6. Thresholds adjacent to go/no-go values (disclosed, not moved; S-10/S-13 of the review)

| constant | value | seen value | consequence | reason it stays |
|---|---|---|---|---|
| W1_N2_GAIN | +5 | NL2 rff6 +5.2 (old CV set) | claim only | set in prereg_w1 before that run; the CV set now includes poly bases, so the old margin is moot |
| G_MEAN_GAIN | 2.0 | split values 1.5 / 2.0 (void run, different rule and comparator) | part of G_primary | set before the void run; now applied vs shrunk reuse. The power check (0.2b) shows it is reachable in-model. No principled reason to move it |
| C_CLT | 0.93 | 0.939 | claim only | a nominal-95 % bound at 0.93 is a standard "approximately calibrated" tolerance |
| C_TIGHT | 2.0 | 1.74 (GROT, L_sym) | **now gates FULL** | the gate is evaluated on dm_control, a family never run; GROT's 1.74 is not what is tested |
| W1_GEN_N_TOL | 0.05 | 3.8 % (NL3b, a different world) | claim only | disclosed; the N4 world is NL3-poly2 |
| W1_N_TOL | 0.03 | 3.8 % | claim | unchanged since prereg_w1; expected to fail with probability ≈ 0.6 |
| W1_POP_TOL | max(0.01, 3·se) | n/a | HOLD | **moved, for a principled reason the review gives**: a fixed 0.01 sat inside the MC noise |
| D_HH_MARGIN | −2 | NL3b gap −0.3 | claim only | disclosed |

No threshold was set or moved using any number from section 0.2.

## 7. Decision table (`decide_v4_1.label_of`, `decide_v4_1.decide`)

**Gates:**
- theory_exact = T0 ∧ N1_pop ∧ N4_pop;
- G_primary (section 4.1);
- C1 (section 5);
- C2 (section 5).

| theory_exact | G_primary | C1 | C2 | Label | Venue (section 10) | Paper |
|---|---|---|---|---|---|---|
| no | any | any | any | **HOLD** | none | No writing. Diagnose (section 3). |
| yes | yes | yes | yes | **FULL** | primary target | Framework + real-data gain (gatekept) + valid certificate within 2× at n_C = 4 000 |
| yes | yes | yes | no | **FULL_LOOSE_CERT** | primary target | As FULL. The certificate is "valid but loose" in title-level wording; the tightness curve is shown |
| yes | yes | no | any | **FULL_NO_FS_CERT** | primary target | As FULL. The finite-sample certificate fails C1 (cells named). Only the asymptotic certificate is offered |
| yes | no | yes | any | **NARROW** | **narrower venue ≠ primary target** | Theory + certificate + simulators. G2F failed primary disclosed in the abstract |
| yes | no | no | any | **THEORY_NOTE** | **short-note venue ≠ primary target** | Identification note; empirical claims dropped |

**Venue commitment (S-10), fixed now:** the NARROW and THEORY_NOTE outcomes are **never** sent to the primary target venue,
whichever venue section 10.1 ends up naming. The two editors declined papers with the same evidence. The commitment is
mechanical (`decide_v4_1.VENUE`).

**Claims and exclusions** (blocks in `decide_v4_1.BLOCKS`; every computed criterion has a consequence in at least one
outcome, which the unit test checks):

| block | criterion → claim / exclusion |
|---|---|
| core | always: the framework claim (with "duality/minimax steps are classical") and the population-check claim. Always excluded: beating zc; a rank-aware rule; rich/universal spaces |
| W1 finite-n | N1_n → accurate at 20k; else N1_noise_not_bias → "decreases with n and within the population tolerance at 320k"; else exclusion |
| W1 accuracy | N1_acc, N4_n → claim / exclusion. N4_acc → claim either way (pass: "not worse than zc"; fail: "worse than zc, limitation") |
| W1 N2 | claim / exclusion |
| G2F | G_primary → main claim, plus H_G3, LOYO, LOLO, pair 2 and KN, each claim / exclusion. Not G_primary → **mandatory disclosure "G2F pre-registered primary criterion FAILED"**, plus the negative case (¬R1) or the A2 conditional illustration (KN). Either way: COLD claim / exclusion; SEC claim either way |
| simulators | ¬D1 → negative case; D1 ∧ D2 → beats reuse; D1 ∧ ¬D2 → negative/neutral. D_NL, D3_vs_hh → claim / exclusion. D3_determinism → descriptive claim |
| certificate | C1 → validity claim **with its assumption list**; then C2 → "within 2×" / exclusion, and I3 → claim / exclusion. ¬C1 → exclusion. C1_misspec → claim either way. C3 → claim / exclusion |

**Unit test** (`test_decide_v4_1.py`, passes):
- every block × all 16 gate combinations × all values of its own criteria;
- decide = label + concatenation of blocks, on 10⁵ random outcomes; each block reads only its own keys;
- **the full 2^26 enumeration** (DECIDE_FULL=1, run before the freeze: passes);
- monotonicity of the label in each gate;
- every criterion consequential;
- no claim without its criterion; the failed primary is always disclosed;
- the threshold edges:
  - 20 vs 19 folds; mean gain exactly 2; share 5;
  - gatekeeping, including H_G3 at the full 0.05 only after both rejections;
  - pop tolerance max(0.01, 3·se);
  - slope upper limit −0.25 inclusive and −0.2499 failing;
  - the 320k tolerance;
  - N1_acc / N4_n / N4_acc edges; the cell floor 0.90; synthetic 0.939; C2 at 2.0 / 2.01;
  - LOLO 34/45 vs 33/45; LOYO 6/8 vs 5/8;
  - the 24-fold error; missing keys; NaN p-values.

## 8. Pipeline and summary schema

- Per-unit JSON goes to `strengthen/out_v41/<part>/`. Scripts print only status and timing.
- An analysis script per part writes `out_v41/summary_<part>.json`.
- `merge_v4_1.py` assembles `out_v41/summary.json`, **calls `decide_v4_1.validate_summary` first** (fails loudly on any
  missing key), then runs decide and writes `out_v41/verdict.json` before the paper is drafted. The schema is
  `decide_v4_1.SCHEMA` / `example_summary()`.
- Results of a part are read only after the whole part has finished.

## 9. Compute budget (re-derived from the section 0.2 measurements)

4 CPUs, no GPU, single-thread processes.

**G2F per query pair (p90 timings):**

| item | ms |
|---|---|
| PI-UN (1, m) | 4.8 |
| KN minimax (1, m) | 4.0 |
| sec-PI-UN | 5.9 |
| sec-KN minimax | 5.1 |
| about 6 closed forms (L_id ×4, zc ×2, at 0.46) | ≈ 3 |
| 20 HH and oracle BLUPs (numpy) | ≈ 2 |
| intervals for the width on a 10 % subsample (2 bases × 7.9 ms × 0.1) | ≈ 1.6 |
| **total** | **≈ 26** |

Certificates are aggregated per fold (two SDPs per fold), which is negligible.

**G2F per fold:**
- ≈ 43 test environments × 500 pairs ≈ 21 700 pairs → 21 700 × 26 ms ≈ 565 s;
- plus ≈ 90 s fixed (data and μ 10 s, models 5 s, 20 HH lifts ≈ 60 s as measured in the go/no-go, oracle 10 s);
- **≈ 650 s per fold**.

| part | units | est. CPU-s / unit | est. CPU-h | ×2 | ×4 (review's overrun) |
|---|---|---|---|---|---|
| T0 (genkd), re-run on the frozen commit | 1 | 90 (measured) | 0.03 | 0.05 | 0.1 |
| W1 NL1-NL4, seeds 10-14, all bases | 20 | 400 | 2.2 | 4.4 | 8.9 |
| W1 n-sweep + population check (2·10⁶ MC, 20 batches) | 10 | 900 | 2.5 | 5 | 10 |
| W3 synthetic (4 worlds × 4 n × 2 rules × 1 000 reps) | — | — | 2 | 4 | 8 |
| W3 GROT seeds 5-9 (incl. I3) | 40 | 450 | 5 | 10 | 20 |
| dm_control: smoke + 5 cells × 5 seeds (incl. certificates, eval 10k) | 26 | 900 | 6.5 | 13 | 26 |
| G2F pair 1, 25 folds | 25 | 650 | 4.5 | 9 | 18 |
| G2F pair 2, 25 folds | 25 | 650 | 4.5 | 9 | 18 |
| G2F LOYO (8 folds, 108 500 pairs in total) | 8 | 440 | 1.0 | 2 | 4 |
| G2F LOLO (45 folds, 108 500 pairs in total) | 45 | 155 | 1.9 | 3.9 | 7.7 |
| G2F cold-start (25 refits, 200 pairs/env) | 25 | 315 | 2.2 | 4.4 | 8.8 |
| EC download + 2 ridge arms, bootstraps, analysis | — | — | 1 | 2 | 4 |
| **total** | | | **≈ 33 CPU-h** | **≈ 67** | **≈ 134** |

Wall time on 4 parallel workers: about 8.5 h nominal, 17 h with ×2, **34 h with ×4. Plan for 2 days of wall time.** Code
time is separate: genkd is written and tested; the per-part scripts take about 3 days.

**Why 500 pairs per environment.** The v4 rule of 200 pairs assumed 25 ms per SDP. At the measured 26 ms per pair (all
arms), 500 pairs keep a pair-1 fold near 11 min. 500 pairs reduce the within-environment pair-sampling variance 2.5×
relative to 200. This matters because the expected margins vs shrunk reuse are small (section 0.2b). Inference is
clustered by location and year, so more pairs cannot inflate significance.

**Cost-only rule, extended to all parts (S-11).** The rule is fixed now, and only timing logs may be read for it. If the
first unit of a part takes more than 2× its estimate:
- G2F: 500 → 200 pairs per environment for all folds of all G2F analyses, then 100 if still > 2× at 200;
- dm_control: evaluation episodes 10 000 → 4 000 (the MC se is still reported);
- GROT: I3 grid 41×41 → 21×21;
- W3 synthetic: replications 1 000 → 500;
- W1: truth pairs 300 → 150. The population check is never reduced.

Each reduction is logged in `out_v41/DEVIATIONS.md` as an allowed cost-rule action.

**Run order:**
0. Download the EC file and `COMPETITION_DATA_README.docx`; record checksums. The README licence check **blocks
   publication, not running** (M-7).
1. T0 on the frozen commit (stop if it fails).
2. W1 (population check first).
3. W3 synthetic, then GROT.
4. dm_control smoke test, then 25 units.
5. G2F pair 1 → LOYO → LOLO → cold-start → pair 2.
6. Analysis → merge (validate) → decide_v4_1 → verdict.json → paper.

## 10. Venue-dependent items (the only venue-specific section)

The venue does not affect any analysis, criterion or label. Only this section changes when it is chosen.

**10.1 Primary target (to be chosen by the author before submission; not before running).** Candidates under
consideration:
- **Statistics and Computing** (Springer). The checked requirements are in `JOURNAL_REQUIREMENTS.md`:
  - APC US$2,990 / £2,090 / €2,390 for submissions from 1 July 2026 if accepted. There is no waiver for Viet Nam. The
    conflicting fee-page wording must be asked about.
  - Template sn-jnl, option `[iicol]`; references `sn-mathphys-ay` (author-year).
  - Abstract 150-250 words; 4-6 keywords.
  - "Statements and Declarations" section; data availability statement with the G2F DOI 10.25739/tq5e-ak26; LLM use
    documented in Methods.
  - No CIS form found on the public page. The submission form must be read screen by screen.
- **Electronic Journal of Statistics** (IMS; fee-free). Its requirements have **not** yet been checked from the live page.
  Before submission, check from the current author instructions:
  - the template (IMS `imsart` class with the EJS option is expected);
  - the reference style;
  - the abstract limit and keyword/MSC-code rules;
  - mandatory forms or statements;
  - any page limit.

  Record them in `JOURNAL_REQUIREMENTS.md` the way the Statistics and Computing ones were recorded.

**10.2 Formatting kept venue-neutral until then:**
- write in plain LaTeX with natbib author-year citations;
- abstract ≤ 250 words, 4-6 keywords;
- a declarations section that contains every item of `JOURNAL_REQUIREMENTS.md` M2-M7 (it can be renamed per venue);
- vector figures with embedded fonts, colour-blind-safe, lettering contrast ≥ 4.5:1.

Every reference in section 1 is verified against the publisher record (DOI, year, pages) before `refs.bib` is written. In
particular, Waudby-Smith and Ramdas is **JRSSB 2024** (M-1).

**10.3 The narrower venue (NARROW) and the short-note venue (THEORY_NOTE)** are named by the author at the time of the
verdict. The rule fixed now: each must differ from the primary target named in 10.1, and must not be a full-length
methods journal of the same tier. A pre-submission checklist like `JOURNAL_REQUIREMENTS.md` is written for whichever venue
is used.

**10.4 Pre-submission checklist (every venue):**
- re-read the live author guidelines;
- read every screen of the submission form for journal-specific questionnaires (the Machine Learning desk rejection was a
  missing form);
- cover letter: contribution in three sentences, the earlier desk rejections, and what changed.

## 11. Deviations

Allowed without changing a criterion:
- a crash fix that does not change the estimand, noted in `out_v41/DEVIATIONS.md` with the time and the reason;
- the cost rule of section 9.

Anything else is a deviation:
- a changed threshold, arm, basis, split, trait pair or rule;
- re-running with other seeds after seeing results;
- choosing a different primary after seeing confirmatory output.

A deviation is reported in the paper with the pre-registered result shown first.

## 12. Changelog v4 → v4.1 (every review item)

| ID | Review item | Resolution in v4.1 |
|---|---|---|
| B-1 | Primary G2F test near-unwinnable, unknown power, no shrunk reuse | Primary basis (1, m) (A1 holds); (1, m, s) is the secondary A1-failure instance. `shrunk_reuse` arm added and made the H_G1 comparator. **Power check on training data only (0.2b): winnable by the pre-declared rule.** The A2-regime risk (expected loss to shrunk reuse) is disclosed with a prediction. genkd written; T0 passes (0.2a). SDP timing measured (0.2c); budget and pairs/env re-derived (section 9) |
| B-2 | HOLD gate tests the risk algebra and sits inside MC noise | Rebuilt (section 3): population moments (2·10⁶ draws) → genkd → L_id at the returned centre vs MC truth with common random numbers; tol = max(0.01, 3·se), batch-means se; what a failure means is stated; T0 kept separate |
| B-3 | C1 passes by construction; tightness and misspecification inconsequential | C2 (L_id median ratio ≤ 2 on dm_control at n_C = 4 000) gates FULL vs the new label FULL_LOOSE_CERT; coverage and tightness vs n reported per family; misspecified-loading world added with its own consequential claim (C1_misspec). It does not gate: the theorem assumes a correct model (reasoned partial rejection of "add to C1's scope") |
| S-1 | Novelty framing; missing precedents; software | Section 1: framework framing, classical parts named, precedents listed (Waudby-Smith and Ramdas 2024, Donoho, Juditsky-Nemirovski, Tamer, Molinari, Fan-Park, Heckman-Smith-Clements, PSD completion, Ben-Tal-Nemirovski, Eldar et al., Owen, Cameron-Gelbach-Miller); software is a listed contribution |
| S-2 | Missing / unfair G2F baselines | Shrunk reuse (H_G1 comparator), q = 1 PI-UN, EC arms mandatory-reported (+ factorial EC × basis), oracle in the main table, tuning budget of every arm tabulated |
| S-3 | Leakage, clustering, non-independent assignment | Two-way location × year pigeonhole bootstrap primary; environment bootstrap as sensitivity; leave-one-location-out added; A4 diagnostic + stratified sensitivity fit |
| S-4 | Real-data wording; cold start | Factual-only restriction in the abstract (section 1); cold-start secondary (held-out hybrids); misspecification and no-certificate stated |
| S-5 | G5 a.s. bound data-estimated | Deterministic hi in dm_control (workspace geometry, μ clipped); elsewhere the claim is "valid conditional on ‖ρ‖ ≤ B", with exceedances counted as failures; claim strings carry the assumptions |
| S-6 | Holm family wastes α on H_G3 | Gatekeeping: Holm over {H_G1, H_G2}; H_G3 at 0.05 only after both reject (tested) |
| S-7 | Pop tolerance vs MC noise | max(0.01, 3·se) (with B-2) |
| S-8 | dm_control framing; favourable design | Renamed "simulated parameter-shift cells"; R-NL cell (k = 50) with criterion D_NL; MLP residual level and μ-error treatment pre-declared |
| S-9 | Arm switching | One headline rule per claim type fixed (section 1); one all-arms table |
| S-10 | Venue commitments | NARROW/THEORY_NOTE never go to the primary target, coded in `VENUE` and tested; pre-submission checklist cites `JOURNAL_REQUIREMENTS.md` (section 10) |
| S-11 | Compute | SDP timing measured; budget re-derived; cost rule extended to all parts |
| S-12 | Criteria with no consequence | Every criterion wired to a claim or exclusion; the unit test proves every criterion is consequential |
| S-13 | Slope window | One-sided: seed-bootstrap upper limit ≤ −0.25 AND error at 320k ≤ population tolerance; squared-error-on-1/n regression reported |
| M-1 | WSR year | JRSSB 2024; references verified before `refs.bib` |
| M-2 | G_R1 uninformative | Kept as a sanity condition inside G_primary, described as such, not as evidence |
| M-3 | "Oracle inside" vacuous | Width reported; containment labelled uninformative |
| M-4 | Signed errors | Reported signed and absolute |
| M-5 | Test edges | Added (section 7) |
| M-6 | Seed namespace clash | Fold seeds 5100-5104, pair seeds 5200+, cold seeds 5300+, power-check pairs 5900 |
| M-7 | README docx | Step 0; blocks publication, not running |
| M-8 | Unstable share denominators | Pooled at fold level; denominator and absolute risks reported |
| M-9 | D3_determinism | Labelled descriptive |
| M-10 | Pair-2 plot set | Each pair uses plots with both its traits present |
| A-1 | sym notation | Ordered-pair sum; example rewritten (section 2) |
| A-2 | zc min-norm | Joint Frobenius on (Γ, N − N_lb), unit weights (section 2.1 item 7) |
| A-3 | m and s definitions | Per-hybrid training mean silking; `Hybrid_Parent2 == "LH195"`; missing parent → −1, counted |
| A-4 | Oracle definition | Free-Γ LS on 300 cross-hybrid pairs per training environment, PSD-projected, BLUP; FA/BLUP family |
| A-5 | CV loss | Held-out MSE of vech(ρρᵀ), unweighted; ties → smaller q |
| A-6 | dm_control details | Bias before the clip; inertia scaled with mass; y = reacher `finger` body (x, y) / finger `fingertip` geom (x, z), not the spinner `tip` |
| A-7 | Substeps | 0.02 s control step for both tasks; reacher 1, finger 2 physics steps; k = 10 is 0.2 s; R-NL k = 50 |
| A-8 | n-sweep nesting | Nested prefixes, shared pairs and truth |
| A-9 | GROT bases; W2-b vs W3 units | GROT basis linear in the action coordinates (A1 holds); dm units are the same runs, counted once |
| A-10 | Pair pool | Per-fold filters (≥ 3 training environments, silking present) |
| A-11 | H_G3 comparator | Per-pair mean over 20 restarts before the bootstrap |
| A-12 | η under unknown noise | Same weighted geometry; N in coefficient l = 0 with weight 1; no rescaling |
| Review §1 | G1.3 converse, G2.3 wording, G2.6 per-pair, G4(i)(ii), G3 as a remark, T0 tolerances | All adopted (section 2) |
| Review §6 | dm_control µs figure suspected to be physics-only | Measured: 56 / 97 µs per `env.step` (0.2d). Rejected with evidence; the smoke test still reports per-episode timing |
| (new) | T0(d) in v4 wrong (minimax ≠ blind for q = 1 unknown noise) | Corrected to I/2 (0.2a) |
| (new) | Unknown noise trivialises or empties 𝓛_id | G2(3b); explains PI-UN (minimax) as the primary over L_id-UN |

## 13. Freeze status

Ready to freeze:
- T0 passes;
- the power check says the primary is winnable by the pre-declared rule;
- the budget is re-derived from measured timings;
- decide_v4_1 and its tests pass, including the full enumeration;
- every review item is resolved or rejected with a reason.

Open items do not block the freeze because they affect no analysis:
- the choice of the primary venue (10.1);
- the EJS requirements check (10.1);
- reference verification (10.2);
- the README licence check, which blocks publication only.

Freezing means committing this file, `genkd.py`, `test_genkd.py`, `decide_v4_1.py`, `test_decide_v4_1.py`,
`g2f_prefreeze.py` and `out_v41_prefreeze/`, and recording the commit hash at the top of `out_v41/DEVIATIONS.md` before
step 1 of the run order.
