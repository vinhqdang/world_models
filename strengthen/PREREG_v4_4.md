# PREREG v4.4: a computational / identification paper on counterfactual transport, with G2F as a negative case study

Written 2026-12-17, **before any confirmatory v4/v4.1/v4.2/v4.3/v4.4 run**. It replaces `PREREG_v4_3.md` (never frozen; kept
as the record) and answers every item of the round-4 report `REVIEW_prereg_v4_3.md` and every code / statement finding of
the proof review `PROOF_REVIEW.md` (commit 220557c, verdict PROOFS-FIXED) (changelog, section 12), and the round-5 report
`REVIEW_prereg_v4_4.md` (S-1, S-2 and the minor items; section 12.1). This file is
**self-contained**: every design choice, criterion and threshold of the confirmatory run is written here. Mechanical details
(world formulas, random streams) are also in the hashed runners named in each section, which are authoritative for code.

The decision is computed by `strengthen/scripts/decide_v4_4.py`; its unit test `strengthen/scripts/test_decide_v4_4.py`
enumerates every outcome and checks the label → claim mapping for every label (section 7). Thresholds are constants in that
file and are not changed after the first confirmatory run; a later change is a deviation (section 11). Every input of the
confirmatory run is hashed in `strengthen/FREEZE_MANIFEST_v4_4.txt`; `w44_run_all.sh` refuses to start on a mismatch, a dirty
tree, non-empty output folders, a proof-review verdict other than OK / FIXED, a moved upstream repository, different packages
or BLAS build, an unhashed EC file, or a commit not contained in the current remote main (section 8).

**Author decisions (taken before this file, not reopened here).** Target venue **Statistics and Computing**. The paper is a
computational / identification paper: general ker-D identification theory, the minimax SDP rule and SDP risk bounds, the
split-sample betting certificate, the genkd software and its scalability, failable simulation checks; **G2F is a negative /
descriptive real-data case study (pre-specified design, post hoc interpretation; section 4.1)**. The v4.1 venue commitment S-10
is revoked as a disclosed post hoc deviation (section 11).

**Rule files committed and pushed alone, before their scripts existed:** `out_v43_prefreeze/KNCOV_RULE_v43.txt` (commit
b4e3e71) and `out_v44_prefreeze/TRU_RULE_v44.txt` (commit 7986111, SHA-256 eea39e49…6c243). Git proves that the rule *commit*
precedes the script's *commit*; "pushed alone" rests on commit order (the remote push log is not available). That is the
best available anchor.

---

## 0. What has been seen before the freeze

### 0.1 Seen before v4

- W1 go/no-go (worlds NL1, NL2, NL3, NL3b, seeds 0-2): N1 failed narrowly, identified-risk error 3.8 % against 3 % (per seed
  0.1 / 4.0 / 7.2 %).
- W2 go/no-go on G2F (void as evidence of the method: basis (1, m, s) violates A1): **scored reuse, L_sym and the oracle
  against test-split outcomes** of random 70/30 environment splits (shares reuse 19.8-49.0, L_sym 29.1-51.0, oracle
  42.4-61.3).
- W3 go/no-go (GROT cells, fit seeds 0-4, 280 bounds): betting certificate covered 280/280, CLT 0.939; median UCB / measured
  1.74 (L_sym), 1.93 (centre), 1.17 (minimax), 1.05 (blind), 1.21 (reuse), 2.07 (HH lift); the empirical-Bernstein variant
  (valid, looser) had 3.46 / 3.92 / 1.45 / 1.11 / 1.60 / 3.60.
- G2F schema counts (217 environments, 45 locations, 8 years) and the trait.csv hash.

### 0.2 Seen while writing v4.1-v4.3 (after v4, before this freeze)

(a) **T0** software tests (13 tests of `test_genkd.py`; all pass). (b) **v4.2 power check** (`g2f_prefreeze_v42.py`): rule
file written before the script (anchored by file times only: the first commit containing the rule also contains its
result); model-based, the 173 training environments of repetition 0 fold 0; verdict **UNWINNABLE** (0/20 pseudo-studies pass
G_primary; 0/20 the pre-declared redesign; "UNWINNABLE" means P < 0.15 at one-sided 95 %). Training-only quantities:
N_rep = [[0.320, −0.008], [−0.008, 0.113]]; oracle Γ_00 = [[0.554, 0.167], [0.167, 0.651]], Γ_11 = [[0.006, 0.002], [0.002,
0.035]]; tr(N_or − N_rep) = 0.23 against tr N_rep = 0.43; the G_HOMOSK quantity 0.58 (> 0.25). Resampled pseudo-studies copied
a resampled environment as separate environments, which favours PI-UN; the unresampled study already fails (7/25 folds,
p = 0.73), so the verdict cannot flip. The round-3 reviewer re-ran the frozen code: identical numbers. (c) Timing of every
part (section 9). (d) dm_control structure (step costs, workspace radii). (e) G2F schema. (f) Decision code v4.2 (full 2^30
enumeration passed). (g) Label-permuted dry run of the G2F bootstrap: two-way location × year bootstrap holds its size
**under the simulated additive null** (one-sided 0.030 at 0.025, 0.053 at 0.05), environment-cluster bootstrap over-rejects
about 5×; per-fold paired differences are heterogeneous and there are 8 year clusters. (h) Smoke tests of every runner on
non-confirmatory settings.

(i) **v5 go/no-go** (genomic basis B5; rule file before scripts, file times only): **scored rules on observed outcomes** of
the 173 fold-0 training environments (about 80 % of all 217; each a test environment of other folds): PI-UN (1, m) − SR median
+0.10 share points over 20 resampled studies (unresampled −0.3); PI-UN (B5) − SR −1.8 (unresampled −3.0); oracle (B5) − SR
+0.8; verdict UNWINNABLE. Genotype-only structure was read before its rule. **Post hoc diagnostic:** min tr Γ_00 over the
identified set is 0 in (1, m) and B5. (j) **Round-3 reviewer's own look** (realised losses, 173 training environments, own
split): blind 0, reuse 41.3, SR 55.5, I/2 53.0, PI-UN (1, m) 53.3, privileged oracle 56.8 (+1.33 over SR, se 1.4). (k) **v4.3
work** (no G2F outcome read): KNCOV rule committed alone (b4e3e71); its synthetic check NOT ADOPTED (section 4.3); the
round-4 reviewer re-ran one synthetic study with the final script: identical numbers.

### 0.3 v4.4 pre-freeze work (no G2F outcome read)

- **Proof review** (`PROOF_REVIEW.md`, commit 220557c, written by a separate reviewer): verdict PROOFS-FIXED; its code fixes
  are applied (section 2.2, section 12).
- **TRU rule** committed and pushed alone (7986111) before `w44_tru.py` existed; then the script, a smoke run on synthetic
  seed 99 (plumbing only, values not inspected) and the synthetic failability check on NEW seeds (section 4.4). Its design
  used two facts from the SEEN v4.3 synthetic studies, disclosed in the rule: the scenario-A bias 0.018 of the centre-based
  implied tr U (explained by main-effect estimation error, hence the κ correction) and the choice of the margin Δ = 0.03.
- **Population check with an independent Monte Carlo truth** (`w44_w1_pop.py`): pilots at seeds 960-962 (NL3b) and 960 (NL3),
  never confirmatory seeds. The first NL3b pilot showed that the v4.2 absolute-error metric fails on Monte Carlo noise once
  the truth is independent; the gate was changed to the signed error before any confirmatory seed ran (section 3, 6).
- **SDP scalability timing** (`w44_scale.py --timing`, seeds offset 100 000, 2 pairs per unit; 5 units), used to set the
  study's size and SC_TIME_MAX (section 4.5).
- Decision code and tests, runners, manifest, freeze script, environment records (`ENV_VERSIONS.txt` pip freeze,
  `ENV_BUILD.txt` numpy / scipy BLAS build and interpreter hash, `ENV_CPU.txt`).

### 0.4 What is confirmatory, and what the data have already been used for

- Simulation parts (W1, W3 synthetic, GROT, dm_control, SC) use new seeds, folds and evaluation sets. Exception: a GROT cell's
  evaluation population is fixed per cell and is the one the W3 go/no-go used; only the fit seed (5-9) is new. The GROT
  arrays are hashed.
- **G2F is not virgin data, and rules have been scored on its observed outcomes** (0.1 W2, 0.2(b) model-based, 0.2(i) v5 REAL
  mode, 0.2(j)). Consequently every G2F superiority / non-inferiority criterion is computed exactly as pre-registered, reported
  as a **pre-known fail** where applicable (section 6), and gates nothing. KN L_id in basis (1, m) was never scored on realised
  loss; no realised loss was ever compared with an A2 interval or with an A2 prediction (KNCOV, TRU).

---

## 1. Positioning

A computational-statistics methods paper: **identification, computation and certification of cross-action (counterfactual)
transport in random-coefficient models from factual second moments, with software, a scalability study, failable simulation
checks and a negative real-data case study.** Classical parts are cited as such (Ben-Tal and Nemirovski 1998; Eldar, Ben-Tal
and Nemirovski 2005; Donoho 1994; Juditsky and Nemirovski 2009; Manski 2003; Tamer 2010; Molinari 2020; Heckman, Smith and
Clements 1997; Fan and Park 2010; Hildreth and Houck 1968; Swamy 1970; Grone et al. 1984; Bakonyi and Woerdeman 2011;
Waudby-Smith and Ramdas 2024; Ville 1939; Sion 1958; Cameron, Gelbach and Miller 2011).

Claimed as new (and nothing else), each **subject to the label of section 7**:
1. The kernel of the factual map D for an arbitrary finite feature basis, including A1 failure, and the unknown-noise null
   space (−E_00 ⊗ Z, Z) under the equal-noise-across-actions assumption (G2(3b)), with its consequence for 𝓛_id.
2. Under known noise (A2): the identified-risk rule subspace 𝓛_id, the rule L_id and the identification ⇒ SDP bound ⇒
   certificate chain. Under unknown noise: 𝓛_id is {I/2} (A1, φ(a) ≠ φ(a′)), {I/2 + skew} (φ(a) = φ(a′)) or empty; the
   minimax rule's risk is bounded by an SDP over the identified set, not identified. **Theorems enter the paper only if the
   proof review passes (gate theory_proof_ok).**
3. An exchangeable betting certificate with a validity theorem under an almost-sure range assumption; its measured coverage
   (gate C1_strict, with a vacuity guard); its tightness is a **claim-level** criterion (C2), not a gate.
4. Software (genkd) with exact-arithmetic tests (T0), population and finite-n checks, and a pre-registered synthetic SDP
   scalability study (section 4.5).
5. **A negative real-data case study (G2F): pre-specified design, post hoc interpretation.** The design (folds, pairs, arms,
   criteria) was fixed before any confirmatory run. The interpretation ("factual second moments carry almost no transportable
   cross-hybrid structure beyond a common environment effect; shrunk reuse is near the privileged-oracle ceiling; the
   identified set contains 'no shared disturbance'") comes from **pre-freeze looks** (0.2(b), (i), (j)) and the post hoc v5
   diagnostic, and is labelled so. The confirmatory run's own tests of it are descriptive (R1_oracle, the arms, KNCOV, TRU).
   It is presented as a **pre-transport ceiling / identifiability diagnostic** (section 4.1).

**Headline rule per claim type:** simulators L_id (A1/A2 hold there); certificate L_id; real data PI-UN (bounded, not
identified), with every arm. The abstract states the factual-only restriction, that G2F is a negative case study, and that
every G2F environment was used in pre-freeze looks.

**Not claimed in any outcome:** beating the zero-skew completion; a rank-aware rule; rich or universal feature spaces;
minimaxity among all measurable rules without Gaussianity; "the features help on real data" unless G_FEAT passes; any
real-data superiority or non-inferiority as a confirmed result.

## 2. Theory, code and the proof gate

### 2.1 Theory (statements as corrected by PROOF_REVIEW.md)

Notation: features φ(a) ∈ R^q (φ_0 = 1), outcome dimension d, U(a) = φ(a)ᵀ ⊗ I_d, residual ρ(a) = U(a)ξ + ε with second moment
Γ of ξ and noise N; factual map D(Γ, N)(a) = U(a) Γ U(a)ᵀ + N, written in the coefficients of a basis h_1..h_r (h_1 = 1) of
span{φ_jφ_k} on the support. Risk of T_L = μ(a′) + Lρ: R(L; Γ, N) = ⟨Q_L, Γ⟩ + tr(L N Lᵀ), Q_L = (V − LU)ᵀ(V − LU).

- **G1** (identified set): S_η = {Γ ⪰ 0, N in the noise model: ‖D(Γ, N) − t̂‖_W ≤ η}; the risk interval is two SDPs; "iff"
  statements carry the strict-feasibility condition.
- **G2 (1)-(2)** 𝓛_id = {L : 2⟨L, V X Uᵀ⟩ = tr(V X Vᵀ) for all (X, Z) ∈ ker D} (**general form**, PROOF_REVIEW 3.10; it reduces
  to the registered 2⟨L, VXUᵀ⟩ = −tr Z when a′ is in the support, or when the product relations used by D hold at a′). 𝓛_id is
  affine for every a′ and may be empty; L_id is the best rule among rules with identified risk, never "the optimal rule".
- **G2 (3b)** Unknown noise, under the stated assumption that N = Var(ε | a) is the same for every action: (−E_00 ⊗ Z, Z) ∈
  ker D, so every L ∈ 𝓛_id has sym L = I/2. Under A1, for any d: **𝓛_id = {I/2} when φ(a) ≠ φ(a′)**; when φ(a) = φ(a′)
  (including q = 1) 𝓛_id = {I/2 + S : S skew} and L_id = I/2 (PROOF_REVIEW 3.10). If ker D has a τ-even direction forcing
  sym L = 0 (cross-code pairs of a binary code; poly2 with a ≠ a′), 𝓛_id = ∅. If N varies with a, these statements do not
  apply; on G2F this is checked by G_HOMOSK (a pre-known fail, section 6).
- **G2 (3c)** q = 1, unknown noise, exact set (η = 0), 𝒢 = {0 ⪯ G ⪯ M − N_lb}: the minimax rule is unique and equals G°M⁻¹,
  G° the unique maximiser of the strictly concave tr G − tr(G M⁻¹ G) on 𝒢; it equals I/2 **iff N_lb ⪯ M/2**, with risk tr M/4
  in every admissible world; for d = 1 it is min{1/2, 1 − n_lb/m}. **Proof via Sion's minimax theorem** (PROOF_REVIEW 3.11).
  The v4.2 intermediate step "the risk is maximised at a vertex G ∈ {0, M − N_lb}" is **false for d ≥ 2** (counterexample
  L = diag(0.2, 0.8), A = I: maximum 0.6 at diag(1, 0), 0 at both vertices) and is withdrawn. Under the relaxation (η > 0) M
  also varies, and the condition is checked on the computed rule. On G2F the condition holds in the power check (M̂_00
  diagonal (0.937, 0.941) against 2 N_rep diagonal (0.640, 0.227)) and the computed rule is I/2 to 4 decimals.
- **G2 (6)** per-pair minimax rule (one SDP).
- **G3** (nonlinear in ξ) a remark. **G4** as in the paper (plug-in and stability).
- **G5 (betting certificate)**: for i.i.d. data with a known action design A = E_π[h hᵀ] ≻ 0, a correct model, (L, λ) fixed
  independently of the certification data with **exact** dual feasibility D*_Γ(λ) ⪰ Q_L, g_i = ρ_iᵀ W(a_i) ρ_i,
  W(a) = Σ_l (A⁻¹h(a))_l λ_l, s = −⟨λ_0, N⟩ + tr(L N Lᵀ), and **g_i ≤ hi almost surely**, the one-sided predictable-plug-in
  betting bound U_n satisfies P{R(L) > U_n + s} ≤ δ for every n (Ville). Wording fixed by the review: *in GROT and the
  synthetic worlds no deterministic bound exists; the certificate is valid under the assumption ‖ρ‖ ≤ B almost surely, with B
  fixed on fold B. Exceedances on fold C are reported as evidence against this assumption; they do not turn the bound into a
  guarantee.* (In dm_control ‖ρ‖ ≤ B = 2 holds deterministically.) C1 counts a certificate with an exceedance as not covered,
  as a convention (section 5); the paper does not call that validity.
- **A2 excess** (used by KNCOV and TRU): with unshared variance U = N − N_rep, the true risk of L exceeds the A2 prediction by
  exactly 2 tr(L U) (symmetrised); 0 for the blind rule, 2 tr U for reuse (checked in the proof review).
- **η_n is not a calibrated 95 % radius**: genkd turns a cluster-robust covariance into the radius of a ball circumscribing a
  95 % Wald ellipsoid (λ_max); on G2F it is called a heuristic radius.

### 2.2 Code (`genkd.py`; certificate code `bounds.py`, `w3_unit.py`, `w42_cert.py`)

1. Product reduction (greedy Gram-Schmidt on φ_jφ_k on a support sample, constant first; weights 1 for a selected square
   product, 1/2 otherwise; not canonical when A1 fails). 2. Moment regression with cluster-robust covariance;
   η_n(0.05) = √(χ²_{dim,0.95} λ_max(W^{1/2} Σ̂ W^{1/2})). 3. ker D by SVD (joint Frobenius on (Γ, N′)). 4. Radii: η =
   max(1.05 τ, η_n, 1e-8) for the minimax rule, intervals and certificates; η_c = max(1.05 τ, τ + 1e-7 (1 + ‖t̂‖_W), 1e-8) for
   the τ-centre (the minimum joint-Frobenius-norm point of S_{η_c}; doubled up to 5 times if numerically empty, counted).
   5. **L_id by KKT with the general constraint right-hand side tr(V X Vᵀ)** (v4.4 fix; identical to −tr Z for every
   confirmatory design, where all queried a′ satisfy the product relations; new test T0(m)). 6. Solver policy: CLARABEL, then
   SCS (eps 1e-8, ≤ 20 000 iterations); CLARABEL "optimal_inaccurate" accepted only if no constraint is violated by more than
   1e-5 (1 + |value|); SCS inaccurate never accepted; completability fallback is an upper bound on τ (counted); a failed
   minimax pair gets the blind rule (counted); all counters written to every unit. 7. zc at the minimum-norm representative
   modulo ker D. 8. HH lifts.
9. **Exact dual feasibility** (v4.4 fix, PROOF_REVIEW 3.8): `w42_cert.dual_at` (dm_control) and the I3 dual of dm_control now
   replace λ_l by λ_l + s E_π[h_l] I_d with s = max{0, −λ_min(P^{-1/2}(D*λ − Q)P^{-1/2}), [unknown noise] −λ_min(λ_0 − W)},
   P = E_π[φφᵀ] ⊗ I_d (GROT and synthetic already used `pid.feasible_Y`).
10. **Grid-based hi** (PROOF_REVIEW 3.12): `g_range` takes the maximum over a 41 × 41 action grid, which can be below the
   supremum over the box. **v4.4 choice: count g_i > hi as an exceedance** (no Lipschitz margin): every GROT, synthetic and
   dm_control certificate records `g_exceed` (and I3 its own), and C1 / C1_dm / C1_misspec / I3 count a certificate with an
   exceedance as not covered (section 5).
11. `bounds.ucb_bet` is a **one-sided-capital** betting bound (renamed from "hedged"; computation unchanged, validity
   unaffected).

**T0 (gate):** the 14 tests of `test_genkd.py` (13 of v4.2 and T0(m): off-support identified-risk constraint, support {0, 1},
a′ = 2), re-run on the frozen commit as run step 1.

### 2.3 Proof gate (review N-4)

`strengthen/PROOF_REVIEW.md` exists (commit 220557c) with verdict line `VERDICT: PROOFS-FIXED`. `decide_v4_4.parse_proof_review`
reads the distinct `PROOFS-OK / PROOFS-FIXED / PROOFS-BROKEN` tokens on lines containing "verdict"; exactly one is required.
**theory_proof_ok = (verdict = PROOFS-OK) or (verdict = PROOFS-FIXED and its code fixes are applied)**; `decide_v4_4.PROOF_FIXES_APPLIED
= True` records the state at the freeze: **code fixes applied; manuscript fixes pending** (an author task before submission;
they change no criterion; round-5 M-4). It records that the code fixes are applied (section 12 lists them; `test_decide_v4_4.test_proof_fixes_present` checks
each in the frozen code). A PROOFS-BROKEN, missing or ambiguous verdict makes the label HOLD, and the run script refuses to
start. Under PROOFS-FIXED the core claim states that the proofs were corrected after internal review. The text fixes for the
paper (Appendix C replacement, G2(3c) proposition, G5 theorem and wording, Prop. `stable`(c) analytic proof, the per-bin
pooling remark of `w3_unit.py`) are applied in the manuscript, not here, and are still pending at the freeze; they change no
criterion. The PROOFS-FIXED core claim says so ("code fixes applied; manuscript fixes pending at the freeze, to be applied and
listed in the paper"). theory_proof_ok is therefore a constant plus a verdict string: it passes by construction (section 6).

## 3. W1: numerical checks (`w42_worlds.py`, `w44_w1_pop.py`, `w42_w1.py`)

Worlds NL1, NL2, NL3, NL3b, NL4 (definitions in `w42_worlds.py`), d = 2, factual n = 20 000, 300 query pairs, truth by 2·10⁵
Monte Carlo draws per pair, known N = 0.02 I, **seeds 10-14** (25 units). Bases: 1-D lin, poly2, poly3, poly4, rff6; 2-D (NL3b,
NL4) lin2, poly2_2d, poly3_2d, rff6_2d; NL3b keeps lin2 only. 2-fold factual CV (held-out MSE of vech(ρρᵀ); ties to the
smaller q). Arms: blind, reuse, L_id (τ-centre), minimax, zc, oracle; hh_single (rank 4, 20 restarts, mean) for the lin and
the CV-selected basis.

**Population check (part of the gate theory_exact), changed (review N-3): independent Monte Carlo truth.** For NL3b-lin2
(N1_pop, A1 holds) and NL3-poly2 (N4_pop, A1 fails), seeds 10-14 (`w44_w1_pop.py`):
1. 2·10⁶ draws (a, ξ, ν) (stream 20 000 + seed) → population moment-regression coefficients on h(a).
2. genkd on them in population mode (η = max(1.05 τ, 1e-8)) → τ-centre, L_id and R_id per pair (300 pairs, stream 30 000 +
   seed).
3. **Truth from 2·10⁶ fresh ξ draws, stream 40 000 + seed, independent of the moment draws** (v4.2 used the same draws:
   common random numbers, which compared the code with its own draws).
4. Per seed: signed = mean over pairs of (R_true − R_id) / R_true and relerr = mean over pairs of |R_true − R_id| / R_true.
5. se: 20 batches of 10⁵ (moments from batch b of the moment draws, truth from batch b of the truth draws); per seed
   se_signed = sd(batch signed)/√20 (and se = sd(batch relerr)/√20, reported).
6. **Pass (N1_pop, N4_pop): |mean over the 5 seeds of signed| ≤ max(0.01, 3 √(Σ se_signed²)/5).** The mean absolute relerr
   is reported. **Why the signed error (a pre-freeze design change, disclosed):** with an independent truth, |·| carries the
   Monte Carlo noise of the 2·10⁶-draw moments (about 1 % per seed), which common random numbers had cancelled; a mean of
   absolute values does not shrink with seeds, so the v4.2 metric would fail on noise alone. This was seen in the first pilot
   (NL3b, seed 960: relerr 0.0195 against the v4.2 tolerance 0.013), before the confirmatory seeds were run; the gate was
   then changed to the signed error, whose batch-means se is valid, and two further pilot seeds were run (section 6).
What it tests, stated plainly: the worlds are built so that A1/A2 hold, so this is a check of code and theory **in-model**
(a bug detector with a non-tautological truth), not a test against an external process. Pre-freeze evidence in section 6.

**Finite-n (N1, NL3b):** n ∈ {20 000, 80 000, 320 000} nested prefixes of one stream per seed, shared pairs and truth.
N1_n: error at 20 000 ≤ 0.03. **N1_noise_not_bias:** N1_pop ∧ the 97.5th percentile of the seed-bootstrap distribution of
the log-log slope (2 000 resamples of the 5 seeds, seed 31; one-sided 97.5 %; 126 distinct resamples, coarse) ≤ −0.25 ∧
error at 320 000 ≤ max(0.01, 3·se_320k), se_320k = sd of the seed-bootstrap distribution of the mean 320k error (biased low;
the 0.01 floor dominates). **FINITE_N (gate) = N1_n ∨ N1_noise_not_bias.** N1_acc: L_id share ≥ zc − 1 and ≥ hh_single − 1
(NL3b). N4_n (NL3-poly2): error at 20 000 ≤ 0.05. N4_acc: L_id ≥ zc − 1 (claim either way). N2 (NL1, NL2, NL4): the CV basis
≥ lin + 5 share points in one world and ≥ max(reuse, 0) + 5 in all three. Reported: squared error on 1/n (intercept ≈ bias²).
FINITE_N and theory_exact share N1_pop; the gates are not independent.

## 4. Evidence breadth

### 4.1 G2F: negative / descriptive case study and pre-transport ceiling diagnostic

**Data and design** (`g2f_core.py`, `w42_g2f.py`, `w42_g2f_analyze.py`): G2F 2014-2021 (CyVerse DOI 10.25739/tq5e-ak26,
`ext/g2f/trait.csv`); pair 1 yield × grain moisture, pair 2 yield × plant height; unit = environment, action = hybrid; m =
standardised training mean Silk_DAP; s = LH195 tester code; per fold: ≥ 3 training environments and silking present; μ =
leave-one-environment-out hybrid main effect within training, full training mean for test plots. Fold assignment on the sorted
217 environments (pair 2 uses the 205 with both traits). One factual plot of a (uniform among its plots, pair seed), target
the mean of the n_b plots of a′; R_floor = tr N_rep / n_b. Oracle: PSD clip of the full 4 × 4 Γ, its noise N_or = N_rep +
PSD-clip(t̂_0 − Γ̂_or,00 − N_rep). Shrunk reuse L_sr = Ĝ_00(Ĝ_00 + N_rep)⁻¹, Ĝ_00 = PSD-clip(m̂_0 − N_rep). Bases (1, m)
primary, (1, m, s) secondary. Arms: PI-UN (primary), KN L_id, KN minimax, L_id-UN, PI-UN q = 1, shrunk reuse, reuse, blind,
zc, HH 20 restarts (mean, best-of-4, best-of-20), secondary-basis arms, EC arms (only if the EC file is hashed; otherwise "not
run" and EC covariates are **untested**), FA/BLUP oracle, the A4 stratified sensitivity, interval widths. 500 pairs per test
environment; 5 × 5 cross-fitting (fold seeds 5100-5104, pair seeds 5200 + fold); LOYO 8 folds (pair seeds 5400 + k); LOLO 45
(5500 + k); cold-start on the 25 folds of pair 1 (cold draw 5300 + fold, pair seed 5600 + fold, 200 pairs per environment).
Inference: per-pair loss differences pooled per repetition; two-way (location × year) pigeonhole bootstrap, 2 000 resamples,
seed 7; p = max over the 5 repetitions; margins enter as Δ − margin × (loss_blind − floor).

**Criteria (all claim-level and descriptive; none gates):** G_R1 oracle share ≥ 10 in ≥ 20 folds; G_P1 PI-UN beats SR in ≥ 20
folds and mean share gain ≥ 2; G_P2 PI-UN share ≥ 5 in ≥ 20 folds; H_G1 PI-UN < SR, H_G2 PI-UN < blind (Holm at 0.05,
one-sided), H_G3 non-inferiority to the HH restart mean (margin 1 point) after both; **G_primary = G_R1 ∧ G_P1 ∧ G_P2 ∧ H_G1 ∧
H_G2**; secondaries G_LOYO (6 of 8), G_LOLO (34 of 45), G2_primary (pair 2), G_KN (KN L_id beats SR in ≥ 20 folds), G_COLD
(p ≤ 0.05), G_SEC (≥ 20 folds and p ≤ 0.05), G_FEAT (PI-UN (1, m) beats PI-UN q = 1 in ≥ 20 folds and p ≤ 0.05), G_NONINF
(margin 2 share points, p ≤ 0.05), G_HOMOSK (relative variation of tr N̂(a) over the 5-95 % range of m ≤ 0.25 in ≥ 20 folds).
Reported first with the power-check prediction next to it; pre-known fails labelled (section 6).

**Pre-transport ceiling / identifiability diagnostic (review C-2; descriptive).** Before transport, three training-side
quantities say whether any factual-only rule can beat calibrated shrinkage: (i) privileged oracle − shrunk reuse (the
headroom), (ii) min tr Γ_00 over the identified set (whether "no shared disturbance" is in the identified set), (iii) the A2
excess (TRU, section 4.4). **On G2F (i) and (ii) are derived from pre-freeze looks** (0.8-1.3 share points in resampled
pre-freeze studies, 2.2-3.1 unresampled, fold-to-fold sd about 5; min tr Γ_00 = 0 in (1, m) and B5, the post hoc v5
diagnostic), and are labelled so in the paper; the confirmatory run contributes the fold-level oracle shares (G_R1) and the
TRU estimate. The diagnostic is offered as the lesson of the two UNWINNABLE verdicts, not as a tested method.

### 4.2 W2-b: simulated parameter-shift cells (`w42_dm.py`)

dm_control cells R-MD, R-GO, F-MD, F-GO, R-NL (disturbances, deterministic replay from saved post-reset states; folds A 8 000,
B 8 000, C 4 000 episodes; evaluation 10 000 × 3; oracle 4 000 two-action episodes; bases lin, linx, quad by 2-fold CV on fold
B; seeds 0-4). ρ = (y − μ(H, x)) / R_ws, ‖ρ‖ ≤ B = 2 deterministically; known N = 0 (so shrunk reuse = reuse). Share =
100 (R_blind − R) / R_blind. Unknown-noise rules on every 10th evaluation pair. Claims: D1 oracle share ≥ 10 in ≥ 3 of 4
cells; D2 L_id ≥ max(reuse, 0) + 5 in ≥ 3 of 4; D_NL (R-NL) the same; D3_vs_hh mean (L_id − HH) ≥ −2; D3_determinism L_id seed
sd ≤ HH best-of-4 seed sd in ≥ 3 of 4.

### 4.3 KNCOV: real-data interval check (descriptive; no power against a G2F-sized violation)

Rule `out_v43_prefreeze/KNCOV_RULE_v43.txt` (commit b4e3e71, SHA-256 97b386e5…28f5), unchanged: per fold, the A2 interval
[lo, hi] for the mean risk of KN L_id, shrunk reuse, blind (positive control) and reuse (radius η_n = max(η_2w, η_loc)),
realised mean loss ℓ̂ with location-cluster se, covered iff lo − 1.96 se ≤ ℓ̂ ≤ hi + 1.96 se; thresholds 20/25. Its pre-freeze
synthetic check (30 studies, scenarios A U = 0, B U = G2F size, C U/4): KN L_id covered 25/25 folds in every study of A, B and
C; adoption condition (ii) 0/10: **NOT ADOPTED** (`decide_v4_4.KNCOV_ADOPTED = False`, pinned to the recorded verdict by a
test). Centre-based implied tr U = (ℓ̂_reuse − centre prediction)/2: means over studies A 0.018, B 0.180, C 0.061 (true ≈ 0,
0.16, 0.04 standardised); per-study ranges A [0.011, 0.027], B [0.169, 0.194], C [0.055, 0.066] (review N-9: the v4.3 table
gave per-fold ranges by mistake; these per-study ranges are what reproduces). **In the paper KNCOV is one descriptive
sentence:** interval coverage is not informative about A2 on G2F-sized violations (width about 0.8 loss units against an excess
of about 0.28); coverage counts and the implied tr U are reported; **no statement about A2 is drawn from KNCOV** whatever its
counts (review N-5). The KNCOV criteria are computed and reported, not used by the decision.

### 4.4 TRU: cluster-bootstrap test of the A2 excess tr U (rule committed first)

**Rule:** `out_v44_prefreeze/TRU_RULE_v44.txt`, committed and pushed alone (commit 7986111) before `w44_tru.py` existed. Summary
(the rule file is authoritative):
- **Statistic.** Pair 1, basis (1, m), the 25 primary folds and the primary's pairs (500 per environment). Per test pair p:
  e_p = (loss_p − π_p − κ_p)/2 with loss_p = ‖ρ_b − ρ_a‖² (reuse), π_p = ⟨Q_I(u, v), Γ_c⟩ + tr N_rep (1 + 1/n_b) (A2 τ-centre
  prediction for reuse), κ_p = G_tr/(G_tr − 1) Σ_g ‖s_a,g − s_a′,g‖² the location-cluster-robust estimate of tr Var(μ̂_a −
  μ̂_a′) on training plots (main-effect estimation error, which acts like unshared variance). T = mean of e_p over the 25
  folds' test pairs. Estimand: tr U (standardised units).
- **Inference.** Cluster bootstrap over test locations (a location's pairs in all folds form one cluster) and two-way
  pigeonhole bootstrap over locations and years, B = 1 999 each, seed 4321; se = max(se_2w, se_loc).
- **Null and threshold.** H0: tr U ≤ Δ = 0.03 (A2 up to a margin). **TRU_reject iff T − 1.645 se > Δ.**
- **Expected outcome** (stated in the rule before the script): rejection (model-based tr(N_or − N_rep) = 0.23 raw).
- **Pre-freeze failability check (synthetic only, NEW seeds** 4600-4619 (A), 4700-4719 (B), 4800-4809 (C)). Adoption iff
  (i) size: TRU_reject in ≤ 1 of 20 scenario-A studies (estimated size ≤ 0.05) and (ii) power: TRU_reject in ≥ 16 of 20
  scenario-B studies (estimated power ≥ 0.8).

  **Result: ADOPTED** (size: 0/20 rejections in scenario A; power: 20/20 in scenario B; `out_v44_prefreeze/tru_synth/tru_synth_verdict.json`; 50 studies, about 2.5 CPU-min each):

  | scenario | studies | TRU_reject | rate, 95 % Clopper-Pearson | T mean [min, max] (sd) | true tr U (standardised, approx.) | mean se (se_loc / se_2w) | T without κ | mean κ | blind control |
  |---|---|---|---|---|---|---|---|---|---|
  | A (U = 0) | 20 | 0 | 0.00 [0.00, 0.17] | −0.001 [−0.006, 0.004] (0.003) | 0 | 0.0052 (0.0037 / 0.0052) | 0.017 | 0.036 | 0.005 |
  | B (U = G2F size) | 20 | 20 | 1.00 [0.83, 1.00] | 0.155 [0.138, 0.168] (0.008) | ≈ 0.16 | 0.0049 (0.0035 / 0.0049) | 0.175 | 0.039 | 0.004 |
  | C (U / 4, reported) | 10 | 8 | 0.80 [0.44, 0.97] | 0.041 [0.035, 0.047] (0.004) | ≈ 0.04 | 0.0051 (0.0038 / 0.0051) | 0.060 | 0.036 | 0.005 |

  **Consequence (pre-declared, applied mechanically):** TRU is adopted; `decide_v4_4.TRU_ADOPTED = True` (pinned to the recorded
  verdict by a test); TRU_reject is the case-label gate (A2_EXCESS_DETECTED / A2_EXCESS_NOT_DETECTED; CASE_DROPPED under THEORY_NOTE). The κ correction removed
  the scenario-A bias of the uncorrected statistic (0.017 → −0.001) as intended; the two-way bootstrap se was the larger in every
  scenario and exceeds the between-study sd of T (conservative). With 20 studies the size estimate is coarse (0/20 is
  compatible with a true size up to 0.17). The generator has about 63 environments per hybrid; on G2F hybrids with few
  training environments make κ larger and noisier (rule section 4), which the synthetic check does not cover.
- Stated limits (rule section 4): κ uses location clusters; Γ_c's training error is not resampled; real G2F hybrids can have
  as few as 3 training environments (κ larger and noisier than in the generator, which has about 63 environments per hybrid).
- **Meaning of a rejection (round-5 S-1; the wording `decide_v4_4._blk_tru` emits).** TRU_reject means: realised reuse loss
  on G2F exceeds the A2 centre prediction, corrected for main-effect error, by more than 2Δ = 0.06 (T, the half-excess and
  estimate of tr U, has its one-sided 95 % lower bound above Δ = 0.03). This is **consistent with unshared variance and/or
  misfit** of the model (year effects or hybrid × location interaction in μ̂, error of Γ_c, nonlinearity in m; rule section 4);
  **it does not isolate unshared variance**, since the synthetic generator contains only U. Known-noise (A2) identified-risk
  statements are then not supported on G2F. A rejection **does not validate the unknown-noise statements either**: their
  guarantee is conditional on equal noise across actions, which G_HOMOSK examines (a pre-known fail, section 6), so the
  emitted claims say that the unknown-noise guarantee is conditional on an assumption the data contradict. The two sentences
  are consistent and are tested together for the expected G2F outcome (section 7). Not rejecting: no excess larger than Δ was
  detected at the power shown above.
- Pair 2 is reported only. The real-data computation runs only in the confirmatory run.

### 4.5 SC: synthetic SDP scalability study (confirmatory computational component; claims only)

`w44_scale.py`; 79 cells × 2 replicate problems = 158 units. Cells: d ∈ {2, 4, 8, 16} traits × q ∈ {2, 3, 4} features ×
basis {lin: φ = (1, a_1..a_{q−1}), a ~ N(0, I), A1 holds; poly: φ = (1, a, .., a^{q−1}), scalar a ~ U(−1.5, 1.5), A1 fails for
q ≥ 3} × noise {known, unknown}, solver CLARABEL (48 cells); SCS cross-check for the 28 cells with n = q d ≤ 16; a pairs sweep
P ∈ {1, 10, 40} at (d, q) = (8, 3), lin, unknown noise. Per unit: Γ_true = W Wᵀ/n (W n × n/2 Gaussian), N_lb = 0.5 I (unknown
noise: N = N_lb + 0.2 I), t̂ = D(Γ, N) + E with ‖E‖_W = η/2, η = 0.05 ‖D(Γ, N)‖_W (the truth lies in S_η); 10 query pairs; per
pair L_id, the sharp interval (2 SDPs), the dual certificate (1 SDP) and the minimax rule (1 SDP). Seeds 7700 + 37 · cell +
replicate. Pre-stated claims (constants in `decide_v4_4.py`, CLARABEL cells only):
- **SC_solve:** failed SDP solves ≤ 1 % of solves in every cell;
- **SC_valid:** R_true ∈ [lo, hi] (tolerance 1e-6 (1 + |hi|)) in ≥ 99.9 % of query pairs (a failed pair counts as invalid);
  the truth lies in the identified set by construction, so this checks solver accuracy, and the emitted claim says so
  (round-5 M-3);
- **SC_dual:** −1e-5 ≤ (certificate − hi)/(1 + |hi|) ≤ 1e-3 in ≥ 99 % of pairs;
- **SC_time:** median seconds per pair (interval + certificate + minimax) at n = 64 ≤ SC_TIME_MAX = 120 s (one thread).
Reported: SCS success and agreement, time by n and its log-log slope, setup times (ker D, completability, centre), the pairs
sweep. **Pre-freeze evidence (timing seeds, 2 pairs, under 4-process contention):** n = 16 (SCS cells) 0.1-0.9 s per pair; n = 32 (CLARABEL, d = 8, q = 4) 1.4-1.9 s per pair; n = 64 (CLARABEL, d = 16, q = 4, lin and poly, unknown noise) 32.7-40.7 s per pair (median about 37 s) plus 28-35 s setup (ker D by SVD 20-25 s); every pair solved, truth inside the interval, |duality gap| ≤ 4.4e-8, 0 solver failures (`out_v44_prefreeze/scale_timing.log`). SC_TIME_MAX was set from
these timings (about 3× the seen per-pair cost) and is disclosed as such; SC_solve, SC_valid and SC_dual are numerical
checks expected to pass (all timing pairs passed). Budget about 2 CPU-h.

## 5. W3: certificate reliability (`w42_grot.py`, `w42_w3synth.py`, `w42_dm.py`, `w42_cert.py`, `w44_analyze_extra.py w3x`)

Primary certificate EX-BET (δ = 0.05); secondary EX-CLT, EX-BOOT, EX-EB, EX-HOEF. Units: 8 GROT cells × fit seeds 5-9 (basis
linear in the action, A1 holds); dm_control 5 cells × seeds 0-4. Rules: L_id (`pi_lsym`), centre (`pi_centre`, d = 2 cells),
minimax (`pi_minimax`), zc, reuse, shrunk reuse (= reuse, N = 0), blind, hh_lift. Synthetic worlds gauss, uniform, t3clip
(in-model) and misspec; n ∈ {200, 1 000, 5 000, 20 000}; rules L_id and lift; 1 000 replications; base seed 2000. Coverage
event: UCB ≥ measured (population) risk **and no g exceedance** (section 2.2 item 10; v4.4).

- **C1_strict (gate)**, non-trivial rules only (`pi_lsym`, `pi_centre`, `pi_minimax`, `zc`): pooled EX-BET coverage over
  (GROT unit, non-trivial rule) ≥ 0.95; every non-trivial rule ≥ 0.90; every GROT cell (seeds × non-trivial rules) ≥ 0.90;
  in-model synthetic coverage ≥ 0.94 in every (world, n, rule); **and the vacuity guard C1_nonvacuous: every non-trivial
  rule's median EX-BET UCB / measured over GROT units ≤ C_VAC = 3.0** (review N-3). Justification of 3.0 from pre-freeze
  numbers (stated as such): in the W3 go/no-go the medians were 1.74 (L_sym), 1.93 (centre), 1.17 (minimax) (zc 1.80 on the
  smoke unit); the empirical-Bernstein variant, valid but much looser, had 3.46 and 3.92 and would fail. The guard rules out
  a valid-but-vacuous certificate; it is not a tightness claim.
- C1_dm (claim): pooled EX-BET coverage at n_C = 4 000 ≥ 0.90 in each of R-MD, R-GO, F-MD, F-GO (outside the theorem's
  assumptions: μ error). **A failed dm_control certificate (dual solve failure, `failed=True`) counts as not covered (a miss)
  in C1_dm, C2's pooled dm coverage and R-NL; it is not dropped from the denominator** (`w44_analyze_extra.py w3x`, round-5
  M-11; the number of failed certificates is reported as `failed_cert_dm`). C1_misspec (claim): synthetic misspec ≥ 0.94 in every (n, rule) and R-NL at n_C = 4 000 ≥ 0.90.
  C2 (claim): median UCB / measured for L_id ≤ 2.0 on the 4 dm_control cells at n_C = 4 000 and pooled dm coverage ≥ 0.90.
  C3 (claim): EX-CLT pooled over GROT ≥ 0.93. I3_adopt (claim): the range-penalised certificate (one SDP, κ = 1, constraints on
  a 21 × 21 grid, range on 41 × 41) adopted iff its coverage over GROT is ≥ 0.95 pooled, ≥ 0.90 per rule and per cell, and its
  dm_control median ratio for L_id ≤ 0.8 × the EX-BET median.
- Stated limits: the 40 GROT units per rule are 5 fit seeds × 8 cells on fixed evaluation populations, not independent draws;
  no binomial interval is claimed. A per-rule 0.90 tolerates twice the nominal miss rate.

## 6. Thresholds near seen values, and pre-known outcomes (disclosed, not moved)

Thresholds adjacent to seen values: W1_N_TOL 3 % vs the seen 3.8 %; W1_N2_GAIN +5 vs +5.2 (old CV set); G_MEAN_GAIN 2; C_CLT
0.93 vs 0.939; G_HOMOSK 0.25 (set before the v4.2 power check, which then measured 0.58); C_VAC 3.0 vs 1.74-1.93 (section 5);
TRU Δ 0.03 vs the seen scenario-A bias 0.018 (section 4.4); SC_TIME_MAX vs the timing runs (section 4.5).

**Pre-known fails on G2F** (each reported as such next to its result):

| criterion | seen before the freeze | expected |
|---|---|---|
| G_primary (and the redesign) | P̂ = 0/20 (v4.2), 0/20 (v5 MODEL and REAL) | fail |
| G_FEAT | P̂ = 0/20 (v4.2) | fail |
| G_NONINF (margin 2) | never rejects (p ≥ 0.19 v4.2, ≥ 0.22 v5) | fail |
| G_HOMOSK | 0.58 > 0.25 on fold-0 training environments | fail |
| KNCOV_pass | synthetic check: no power | uninformative (descriptive) |

**Gates and what the pre-freeze evidence says about them (review N-3).** The label is mostly descriptive of the software and
certificate state; only FINITE_N (and, if adopted, TRU) carry real uncertainty:

| gate | pre-freeze evidence | expected |
|---|---|---|
| theory_exact = T0 ∧ N1_pop ∧ N4_pop | T0: 14/14 pass (13 before v4.4 + T0(m)). Independent-truth pilots (seed 960): NL3b-lin2 signed relative error +0.018 (seed 960; se_signed 0.008), −0.011 (961; 0.012), −0.013 (962; 0.008): mean −0.002, tolerance max(0.01, 3 · 0.0055) = 0.017, pass; mean absolute relerr 0.015 (would fail the v4.2 absolute metric, 0.0105, on noise). NL3-poly2 (seed 960): signed +0.0011 (se_signed 0.0014), relerr 0.0016, pass. First NL3b / NL3 pilot JSONs without se_signed kept as `*_v1_nosignedse.json`. CRN record (v4.2 timing, NL3b seed 950): relerr 0.0074, se 0.0029 against tol 0.01. | pass; with no bias, the tolerance is max(0.01, 3·√(Σ se²)/5) ≈ 0.0123 and the mean signed error over 5 seeds has sd between 0.004 (if the batch se is right) and 0.007 (per-seed sd 0.016 seen in the pilots; the batch se omits the pair-set variance), so **a false failure (a noise HOLD) has an estimated probability of about 2-8 %** (0.2 % to 8.5 % over that range; round-5 M-2); a population bias of about 1.5 % or more would fail. The tolerance is **not** changed after the pilots; this risk is accepted and disclosed. A mean of signed pair errors can cancel opposite-sign errors; the mean absolute relerr is reported. NL3-poly2 is far inside (near-tautological: L_id = I/2, risk constant). A failure is a HOLD to diagnose |
| theory_proof_ok | PROOF_REVIEW.md: PROOFS-FIXED; code fixes applied, manuscript fixes pending | pass by construction (a constant plus a verdict string; known now) |
| C1_strict | W3 go/no-go 280/280 on the same GROT evaluation populations (only fit seeds new); median ratios 1.74-1.93 ≤ 3.0 | near-certain pass; failure would need ≥ 3 misses in a cell's about 20 (unit, rule) pairs, or a g exceedance pattern |
| FINITE_N | 3.8 % at n = 20 000 vs 3 %; rescue needs the 320k error ≤ 0.01 (3.8 %/4 ≈ 0.95 % + population bias ≈ 0.6 % ≈ 1.6 %) and a slope bound from 5 seeds | genuinely uncertain; more likely fail than pass |
| TRU_reject (case label, only if adopted) | model-based tr(N_or − N_rep) = 0.23 raw; synthetic power 20/20 at a G2F-sized U (scenario B), size 0/20 | reject (expected; a rejection is likely under any misfit, section 4.4) |

**Which gates and claims are near-certain (round-5 M-3).** Pass by construction or near-certain: theory_proof_ok (constant);
T0 (deterministic, passes now); N4_pop (near-tautological); C1_strict (pre-known pass on the same evaluation populations;
exceedance and vacuity channels checked, empty in synthetic worlds); TRU_reject (expected rejection; moves only the case part);
the claim-level SC_valid (truth in the identified set by construction), SC_dual (strong duality) and SC_time (120 s against
about 37 s seen). Real uncertainty: FINITE_N (more likely fail) and, at the 2-8 % noise level, N1_pop (a HOLD).
**Family dropping (round-5 M-7, a deliberate conservative choice):** a failed FINITE_N drops all of family F, including the
dm_control simulated-cell claims that do not depend on NL3b; THEORY_NOTE also drops the SC scalability claims, which depend on
no gate. This is kept as pre-registered.

## 7. Decision table (`decide_v4_4.label_of`, `decide_v4_4.decide`)

**Gates (five):** theory_exact (T0 ∧ N1_pop ∧ N4_pop, independent truth); theory_proof_ok (section 2.3); C1_strict (with
the vacuity guard, section 5); FINITE_N (section 3); TRU_reject (section 4.4; it enters the label only if TRU_ADOPTED).

**Label = core / case** (HOLD has no case part):

| theory_exact ∧ theory_proof_ok | C1_strict | FINITE_N | core label |
|---|---|---|---|
| no | any | any | **HOLD** (no writing; diagnose: T0 = code, population = theory or population-only path, proofs = theory) |
| yes | yes | yes | **COMP_FULL** |
| yes | no | yes | **COMP_NO_CERT** |
| yes | yes | no | **COMP_POP_ONLY** |
| yes | no | no | **THEORY_NOTE** |

| core label | TRU_ADOPTED | TRU_reject | case label |
|---|---|---|---|
| THEORY_NOTE (family R dropped) | any | any | **CASE_DROPPED** (round-5 S-2: the label never advertises a TRU result whose claims are dropped) |
| COMP_* | no | any | **CASE_DESCRIPTIVE** |
| COMP_* | yes | yes | A2_EXCESS_DETECTED |
| COMP_* | yes | no | A2_EXCESS_NOT_DETECTED |

Reachable labels: HOLD; COMP_FULL, COMP_NO_CERT, COMP_POP_ONLY each with A2_EXCESS_DETECTED / A2_EXCESS_NOT_DETECTED (or
CASE_DESCRIPTIVE if TRU is not adopted); THEORY_NOTE/CASE_DROPPED.

**Claim scope by label (review N-1; the decision function emits exactly this, tested for every label).** Every claim block
belongs to one family: **T** theory, population check, software (always, if not HOLD); **F** finite-n empirical (finite-n
accuracy, W1 accuracy and N4, N2 feature bases, the simulated parameter-shift cells); **C** certificate (C1 validity, C2, I3,
C1_dm, C1_misspec, C3); **X** SDP scalability; **R** real-data case study (G2F arms and ceiling diagnostic, KNCOV sentence, TRU).

| core label | T | F | C | X | R |
|---|---|---|---|---|---|
| COMP_FULL | ✓ | ✓ | ✓ | ✓ | ✓ |
| COMP_NO_CERT | ✓ | ✓ | excluded | ✓ | ✓ |
| COMP_POP_ONLY | ✓ | excluded | ✓ | ✓ | ✓ |
| THEORY_NOTE | ✓ | excluded | excluded | excluded | disclosure only (G2F_CASE, G2F_SCOPE) |

An excluded family contributes no claim and exactly one fixed exclusion sentence (`decide_v4_4.FAMILY_EXCL`) naming the
failed gate. Within an allowed family, each claim requires its own criterion (`CLAIM_NEEDS` in the test).

**Does the label carry evidence?** Mostly computational, and mostly predictable (section 6): theory_proof_ok is known,
C1_strict is a near-certain pass, theory_exact is a noise-dominated in-model bug detector, FINITE_N is the one quality gate with
real uncertainty, and TRU (if adopted) is the only real-data statement that can change the label, in its case part only.

**Venue:** not a function of the label; `decide` returns the constant VENUE_NOTE.

**Unit test (`test_decide_v4_4.py`, 36 tests):** the label over all 2^5 gate combinations × both TRU_ADOPTED values against an
independent table; the label reads the gates only; monotonicity of the core label; TRU never moves the core label; every gate
changes the label; **the label → claim mapping**: an independent copy of the claim-scope table rebuilds decide's output for
every outcome of the guarded block enumeration (every block × all gate combinations × all values of its own criteria × both
adoption values, i.e. all 2^37 outcomes by factorisation), for every reachable label with all other keys true / false /
random, and for 10^5 random outcomes; topic markers (e.g. "certificate", "n = 20 000", "SDP scalability", "G2F") never appear
in claims of an excluded family; the reviewer's THEORY_NOTE case emits only the core claims and the disclosure; every
criterion is consequential; no claim without its criterion; HOLD has no claim and names its reason; the criteria edges
(vacuity guard at 3.0, TRU at T − 1.645 se = Δ, NaN, proof verdicts, independent-truth flag, SC thresholds, C1 on
non-trivial rules, FINITE_N, the theory gate, G2F does not gate); decide's TRU rule equals the runner's; KNCOV counts equal
v4.3's; TRU_ADOPTED and KNCOV_ADOPTED equal the recorded verdicts; every proof-review code fix is present in the frozen code.
**Round 5:** in every enumerated outcome no emitted claim set contains a pair of mutually contradictory statements (a fixed
list: HOMOSK pass vs fail, TRU reject vs not, superiority met vs not, and every other pass / fail sentence pair), no
forbidden over-reach phrase ("only the unknown-noise ... valid", "attributable to unshared variance") and no claim together
with its own exclusion; the case part of the label agrees with the emitted TRU sentence (CASE_DROPPED ⇔ no TRU claim); a
dedicated test runs the expected G2F outcome (G_primary, G_FEAT, G_NONINF, G_HOMOSK false) over every core label × TRU_reject ×
adoption × the 16 combinations of the other G2F secondaries; THEORY_NOTE is labelled CASE_DROPPED; `w42_cert.repair_dual` is
checked numerically (min eigenvalue of D*λ − Q and of λ_0 − W ≥ 0 after repair; M-6).

## 8. Pipeline, runners and freeze manifest

| part | runner | analysis |
|---|---|---|
| T0 | `test_genkd.py` | `out_v44/T0.json` |
| W1 | `w44_w1_pop.py`, `w42_w1.py`, `w42_worlds.py` | `w42_analyze.py w1` |
| W3 synthetic, GROT, dm_control certificates | `w42_w3synth.py`, `w42_grot.py`, `w42_dm.py`, `w42_cert.py` | `w42_analyze.py w3`, `w44_analyze_extra.py w3x` |
| W2-b | `w42_dm.py` | `w42_analyze.py sim` |
| G2F case study | `w42_g2f.py`, `g2f_core.py` | `w42_g2f_analyze.py` |
| KNCOV | `w43_kncov.py` (→ `out_v43/kncov/`) | `w44_analyze_extra.py kncov` |
| TRU | `w44_tru.py` | `w44_analyze_extra.py tru` |
| SC | `w44_scale.py` | `w44_analyze_extra.py scale` |
| merge | | `w44_merge.py` → `decide_v4_4.validate_summary` → `out_v44/verdict.json` |

Runners print status and timing only. **In confirmatory mode every runner refuses (exit 2) an existing output file instead of
skipping it** (review N-6; smoke / timing modes overwrite).

**`FREEZE_MANIFEST_v4_4.txt`** (`make_manifest_v4_4.sh`; check from the repository root `sha256sum -c
strengthen/FREEZE_MANIFEST_v4_4.txt`) hashes: this file, PREREG_v4_3 / v4_2, REVIEW_prereg_v4_2 / v4_3 / v4_4, PROOF_REVIEW.md,
FREEZE_LOCAL_ONLY_v4_4.txt; every rule file and recorded pre-freeze output (`out_v42_prefreeze/*`, `out_v42_perm/g2f/*.json`,
`out_v5_gonogo/*`, `out_v43_prefreeze/` rule, environment, pin, synthetic JSONs and log, `out_v44_prefreeze/` TRU rule, TRU
synthetic JSONs, verdict and log, population pilots and log, scalability timings and log, ENV_VERSIONS / ENV_BUILD / ENV_CPU,
UPSTREAM_PIN); every runner, analysis, decision and test file of v4.2-v4.4, the manifest and freeze scripts, `bounds.py`,
`w3_unit.py`, `cwk/*.py`, `experiments/paper_common.py`; data: `ext/g2f/trait.csv`, the 24 GROT arrays, `results/cwk/
CALIBRATION.json`, the EC file if present.
- **Environment:** `ENV_VERSIONS.txt` (python 3.11.18 + sorted pip freeze: numpy 2.4.6, scipy 1.17.1, cvxpy 1.9.4, clarabel
  0.11.1, scs 3.3.2, torch 2.15.0+cpu, scikit-learn 1.9.1, pandas 3.1.2, mujoco 3.11.0, dm_control 1.0.44); `ENV_BUILD.txt`
  (numpy / scipy `show_config`: scipy-openblas 0.3.31, DYNAMIC_ARCH; interpreter path and SHA-256; written by
  `w44_env_build.py`); `ENV_CPU.txt` (Intel Xeon @ 2.10 GHz, 4 CPUs). Package or BLAS-build differences are refusals; a
  different CPU model is logged in DEVIATIONS.md (results can differ at about 1e-12, which matters for solver-status counts,
  not for any gate).
- **Upstream simulator:** `UPSTREAM_PIN.txt` (`/home/user/cwm_upstream` at 5c84bba9…d10d, clean).
- **CALIBRATION.json:** `cwk/cells.py:_cal` raises on a missing or unreadable file.

**`w44_run_all.sh` refuses to start** unless: the tree is clean apart from the output folders **and those folders are absent or
empty**; the manifest verifies; PROOF_REVIEW.md is tracked, unmodified and its verdict is OK / FIXED-with-fixes; the upstream
pin holds; packages equal ENV_VERSIONS.txt and the BLAS build equals ENV_BUILD.txt; the EC file is hashed or absent (then
EC arms "not run"); **HEAD is contained in the current remote main read with `git ls-remote`** (not the local remote-tracking
ref). A T0 or decide-test failure writes `out_v44/verdict.json = {"decision": "HOLD", ...}` and stops (review N-7). The manifest
and PROOF_REVIEW.md are re-checked at the end.

## 9. Compute budget and run order

Measured basis (single thread; v4.2 timing table, the v4.3 KNCOV timing and the v4.4 timings): T0 0.03 CPU-h; W1 population
check 10 × ≈ 1 100 s ≈ 3.1 CPU-h (independent truth adds one draw array; the pilots took 860-940 s per unit under 4-process contention); W1 finite-n 1.4; W3
synthetic 1.5; GROT 4.9; dm_control 3.3; G2F pair 1 2.8, pair 2 2.8, LOYO 0.6, LOLO 1.0, cold-start 1.3; KNCOV 0.3; TRU
50 folds × ≈ 6 s ≈ 0.1; SC 2; analyses 0.5. **Total ≈ 26 CPU-h (25.6 by the parts listed) single-thread; on 4 CPUs the ideal
wall time is about 6.4 h and waves and the sequential G2F barriers add 25-50 %, so plan for about 8-10 h wall on 4 CPUs**
(round-5 M-9; the earlier "one and a half days" overstated it). Cost-only reductions as v4.2 (G2F `--pairs 200`, dm `DM_NEV=4000`, GROT `I3_GRID=11`, W3 synthetic 500 replications,
W1 `W1_NPAIR=150`; the population check, TRU and SC are never reduced), each logged in DEVIATIONS.md.

**Run order (`w44_run_all.sh`):** 0 refusals and records; 0c optional power-check rerun; 1 T0 and decide tests; 2 W1 population
check, then W1; 3 W3 synthetic, GROT; 4 dm_control smoke and 25 units, analyses sim, w3, w3x; 5 G2F pair 1 → LOYO → LOLO →
cold-start → pair 2, G2F analysis, KNCOV, TRU; 6 SC; 7 manifest and proof-review re-check → merge → decide_v4_4 →
`out_v44/verdict.json` → paper.

## 10. Venue

**Statistics and Computing**, an author decision after the round-3 review and the two UNWINNABLE verdicts; not a function of
the label. Requirements as checked in `JOURNAL_REQUIREMENTS.md`. The cover letter states the earlier desk rejection and that
the real-data section is a negative case study. A HOLD outcome means no submission; a THEORY_NOTE outcome is sent nowhere
until the author decides again (a further human decision, recorded as such).

## 11. Deviations

A crash fix that does not change an estimand and the cost-only rule are allowed and logged; anything else (threshold, arm,
basis, split, trait pair, rule, seeds after seeing results, a different primary after confirmatory output) is a deviation,
reported with the pre-registered result first. **Recorded now, before any confirmatory run:**
1. **Revocation of the S-10 venue commitment (post hoc, disclosed):** v4.1 fixed that NARROW and THEORY_NOTE never go to
   Statistics and Computing; revoked after both G2F superiority designs were found UNWINNABLE. Reason: the ceiling analysis
   shows no factual-only rule can reach the registered real-data gate on G2F (oracle − SR about 1 share point; G_P1 needs 2
   points and 20/25 folds with a fold-to-fold sd of about 5); the thresholds were set in v4 without a ceiling analysis.
2. **Re-scoping** to a computational / identification paper with G2F as a negative case study (post power check).
3. **Label redesign** (v4.3, kept): core × case labels; C1 on non-trivial rules; FINITE_N a gate. **v4.4:** label-gated claim
   families; theory_proof_ok gate; vacuity guard in C1; the population check's truth from independent draws; KNCOV gates
   removed (not adopted); TRU added (rule first).
4. **Code changes after v4.3:** `cwk/cells.py` (`_cal` raises; v4.3); v4.4: `genkd.lid_constraints` general right-hand side,
   `w42_cert.repair_dual` and its use in `w42_dm.py`, g-exceedance counting in `w42_grot.py`, `w42_w3synth.py`, `w42_dm.py`,
   the `bounds.ucb_bet` docstring, refusal of existing outputs in `w42_*.py` and `w43_kncov.py`. The v4.2 and v4.3 manifests
   therefore no longer verify; superseded by `FREEZE_MANIFEST_v4_4.txt`. The recorded pre-freeze outputs (v4.2 power check,
   v5, KNCOV synthetic check) were produced by the earlier code; none of them depends on the changed functions (L_id
   off-support, dm dual repair, exceedance counting).
5. **KNCOV** reported descriptively only (not adopted); the centre-based implied tr U is an added reported quantity.
6. **Population-check metric** changed from the mean absolute to the mean signed relative error (with its batch-means se),
   after the first independent-truth pilot (seed 960) and before any confirmatory seed (section 3). The pilots are pre-freeze
   looks at non-confirmatory seeds, disclosed in section 6.
7. **Timing of the TRU check relative to code edits:** the TRU synthetic check started at 20:35 UTC; the genkd
   `lid_constraints` fix and the runner refusal edits were made while it ran. TRU uses `kn_model`, `centre` and the KNCOV
   generator, none of which changed; worker processes had imported the modules at start. Disclosed for completeness.

## 12. Changelog v4.3 → v4.4

| ID | Item | Resolution in v4.4 |
|---|---|---|
| N-1 (blocking) | claims contradict the label | claim families T/F/C/X/R gated by the core label (section 7 table); THEORY_NOTE emits core + disclosure only; exhaustive label → claim test against an independent table, topic-marker test, reviewer's case as a regression test |
| N-2 | freeze commit; clean clone fails | `freeze_v4_4.sh` stages exactly the manifest's non-local files with `git add -f` (the 7 logs and every new log included) and verifies that every manifest path is tracked/staged **with the manifest's content in the index** or listed in `FREEZE_LOCAL_ONLY_v4_4.txt` (trait.csv, GROT arrays; reason, download / regeneration instructions; hashes in the manifest), without cloning and without a temporary commit |
| N-3 | gates near-certain passes | section 6 "gates and pre-freeze evidence" table; section 7 "does the label carry evidence"; theory_exact truth from independent draws (`w44_w1_pop.py`) with a signed-error gate (pilots, section 3); C1 vacuity guard C_VAC = 3.0 with pre-freeze justification |
| N-4 | "pre-specified"; proofs ungated | "pre-specified design, post hoc interpretation" (sections 1, 4.1; decide text); proof gate theory_proof_ok from PROOF_REVIEW.md (section 2.3); C2 tightness stated as claim-level (section 1 item 3) |
| N-5 | KNCOV "A2 not contradicted" | one descriptive sentence whatever the counts; tested ("A2 is not contradicted" never emitted) |
| N-6 | stale output reuse | runners refuse an existing output in confirmatory mode; run script refuses non-empty output folders |
| N-7 | run-script refusals | `git ls-remote` for the push check; T0 / decide-test failure writes verdict.json = HOLD; upstream dirt check `--ignored=no` stated |
| N-8 | BLAS build, CPU | ENV_BUILD.txt (numpy / scipy show_config, interpreter SHA-256; refusal on change), ENV_CPU.txt (logged) |
| N-9 | §4.3 ranges | per-study ranges A [0.011, 0.027], B [0.169, 0.194], C [0.055, 0.066] (they reproduce); the v4.3 numbers were per-fold |
| N-10 | shared N1_pop | stated (section 3) |
| N-11 | KNCOV heading | "real-data interval check (descriptive; no power against a G2F-sized violation)" |
| C-2 | ceiling diagnostic | section 4.1, decide G2F_CEILING (descriptive, labelled as derived from pre-freeze looks) |
| C-3 | scalability | section 4.5 (SC; claims only) |
| C-5 | powered A2 test | TRU (section 4.4), rule committed alone first (7986111), synthetic check on new seeds: ADOPTED (size 0/20, power 20/20) |
| C-7 | vacuity guard | C1_nonvacuous (section 5) |
| PROOF 3.10 | lid_constraints off support | general right-hand side tr(V X Vᵀ) in genkd; T0(m) with support {0, 1}, a′ = 2 (applied) |
| PROOF 3.8 | `w42_cert.dual_at` not exactly feasible | `repair_dual` (λ_l + s E[h_l] I) in dual_at and the dm I3 dual (applied) |
| PROOF 3.12 (hi) | grid hi anti-conservative | g_i > hi counted as exceedance; exceedance = not covered in C1 / C1_dm / C1_misspec / I3 (applied; no Lipschitz margin) |
| PROOF 3.12 (wording) | "valid conditional on ‖ρ‖ ≤ B" | almost-sure assumption wording (section 2.1 G5) (applied) |
| PROOF 3.12 (name) | "hedged" capital | `ucb_bet` documented as one-sided capital (applied) |
| PROOF 3.11 | G2(3c) vertex step false for d ≥ 2 | corrected statement via Sion (section 2.1) (applied in this text) |
| PROOF 3.10 (3b) | 𝓛_id = {I/2} needs φ(a) ≠ φ(a′) | added (section 2.1) (applied in this text) |
| PROOF 3.9, stable(c), App. C, per-bin pooling remark | paper text | applied in the manuscript (not a pre-registration item); open item below |

### 12.1 Round 5 (`REVIEW_prereg_v4_4.md`, verdict ANOTHER ROUND, short) → this version

| ID | Item | Resolution |
|---|---|---|
| S-1 | the expected G2F outcome emitted two contradictory claims (TRU: "only the unknown-noise statements are valid there"; HOMOSK: "the unknown-noise guarantee is conditional on an assumption the data contradict"); TRU over-reach | `_blk_tru` rejection sentence rewritten: realised reuse loss exceeds the A2 centre prediction (main-effect corrected) by more than 2Δ (T > Δ = 0.03 at one-sided 95 %), "consistent with unshared variance and/or misfit; it does not isolate unshared variance"; known-noise statements not supported; "does not validate the unknown-noise statements either: their guarantee is conditional on equal noise across actions, which G_HOMOSK examines". Added exclusion "attribution of the TRU excess to unshared variance". Section 4.4 "meaning of a rejection". Tests: a contradiction / forbidden-phrase / claim-vs-own-exclusion check in every enumerated outcome, and a dedicated test of the expected G2F outcome over every core label × case suffix × adoption × G2F secondaries; `CLAIM_NEEDS` key phrase now "exceeds the A2 centre prediction" |
| S-2 | THEORY_NOTE/A2_EXCESS_DETECTED advertised a TRU result whose family R is dropped | `case_label` returns **CASE_DROPPED** when the core label excludes family R (THEORY_NOTE); `all_labels`, the test's independent `expected_label`, the label count test, `FAMILY_EXCL["R"]` and section 7 updated; check that the case part agrees with the emitted TRU sentence (CASE_DROPPED ⇔ no TRU / KNCOV claim) in every enumerated outcome |
| M-1 | fresh-clone check | done post-freeze by the orchestrator; exact command in section 13 item 6. The run is bound to the absolute path `/home/user/world_models` (M-10), so the clone check verifies content (manifest hashes, clean tree), not a run from the clone |
| M-2 | population-check tolerance; noise HOLD risk | threshold **not** changed after the pilots; the estimated 2-8 % false-failure (noise HOLD) probability and the signed-error cancellation are disclosed in section 6 |
| M-3 | gates / claims passing by construction | section 6 paragraph listing the near-certain gates and claims; SC_valid claim sentence and section 4.5 say "the truth lies in the identified set by construction; this checks solver accuracy" |
| M-4 | theory_proof_ok wording | section 2.3, the comment at `PROOF_FIXES_APPLIED` and the PROOFS-FIXED core claim: "code fixes applied; manuscript fixes pending" |
| M-5 | G2F_CASE overstated the power-check anchoring | `G2F_CASE`: "pre-freeze power checks (rules written before the runs, anchored by file times only; the v5 check also scored observed outcomes of training environments)"; the KNCOV and TRU rules are git-anchored (header) |
| M-6 | proof-fix test is string presence | numerical test `test_repair_dual_numerical` (linear / quadratic bases, d = 1-3, known / unknown noise, both binding cases) |
| M-7 | family dropping across unrelated claims; FINITE_N odds | kept as pre-registered (conservative), now stated as a deliberate choice in section 6; FINITE_N "more likely fail than pass" |
| M-8 | κ, Δ, C_VAC, SC_TIME_MAX | no change (reviewer: defensible, disclosed) |
| M-9 | compute text | section 9: ≈ 26 CPU-h, ≈ 8-10 h wall on 4 CPUs |
| M-10 | absolute paths | stated in section 13 (run bound to `/home/user/world_models`); the paper's reproducibility statement will say so |
| M-11 | failed dm_control certificates dropped from C1_dm | counted as misses (`w44_analyze_extra.py w3x`, `dm_cov`); `failed_cert_dm` reported (section 5) |
| — | manifest | `REVIEW_prereg_v4_4.md` added to `make_manifest_v4_4.sh`; manifest regenerated after these edits |

## 13. Freeze status and checklist

**Done before this file was finalised:**
- TRU rule committed and pushed alone (7986111) before `w44_tru.py`; TRU synthetic check run and applied mechanically:
  ADOPTED (size 0/20, power 20/20).
- Proof-review code fixes applied; `test_genkd.py` 14 tests pass (14 passed, 105 s).
- `test_decide_v4_4.py` 36 passed after the round-5 edits; `test_decide_v4_3.py` 23 passed (unchanged file).
- Population-check pilots with independent truth (seed 960), scalability timing (5 units).
- `FREEZE_MANIFEST_v4_4.txt` regenerated after the round-5 edits (the last edit of every listed file); `sha256sum -c` from
  the repository root: all files OK.

**Freeze checklist (in this order):**
1. `bash strengthen/scripts/make_manifest_v4_4.sh` (only if any listed file changed since the manifest was written).
2. `bash strengthen/scripts/freeze_v4_4.sh --stage`: stages with `git add -f` every manifest path that is not local-only,
   including the gitignored logs `out_v42_prefreeze/{ABORTED_first_run_unread, T0_full, decide_full_enum, g2f_prefreeze_v42,
   g2f_prefreeze_v42_run1_prev_solver_policy}.log`, `out_v5_gonogo/g2f_prefreeze_v5.log`, `out_v43_prefreeze/kncov_synth.log`,
   `out_v44_prefreeze/{tru_synth, w1pop_pilot, scale_timing}.log`, and the manifest and LOCAL_ONLY list; it must end with
   "freeze check: OK".
3. Local-only (not tracked; verified by hash only; instructions in `FREEZE_LOCAL_ONLY_v4_4.txt`): `strengthen/ext/g2f/trait.csv`
   (DOI download) and the 24 `results/cwk/data/GROT_*.npz` (regeneration by `paper_common.ensure_data`, bitwise
   reproducibility not verified).
4. Commit (author and committer Vinh) and push to main; `git ls-remote origin refs/heads/main` must equal the commit.
5. `W44_CHECK_ONLY=1 bash strengthen/scripts/w44_run_all.sh` must print "all refusal checks passed".
6. **Fresh-clone content check (round-5 M-1; run post-freeze by the orchestrator, after step 4).** Every runner, test and
   the run script are bound to the absolute path `/home/user/world_models` (M-10), so the clone check verifies content, not
   a run from the clone:
   ```
   T=$(mktemp -d) && git clone -q https://github.com/vinhqdang/world_models "$T/wm" && cd "$T/wm" && \
   [ "$(git rev-parse HEAD)" = "$(git -C /home/user/world_models rev-parse HEAD)" ] && \
   mkdir -p strengthen/ext/g2f results/cwk/data && \
   cp /home/user/world_models/strengthen/ext/g2f/trait.csv strengthen/ext/g2f/ && \
   cp /home/user/world_models/results/cwk/data/GROT_*.npz results/cwk/data/ && \
   sha256sum -c --quiet strengthen/FREEZE_MANIFEST_v4_4.txt && [ -z "$(git status --porcelain)" ] && \
   echo "fresh clone: manifest OK, tree clean"; cd /; rm -rf "$T"
   ```
   It must print "fresh clone: manifest OK, tree clean" (the local-only files are gitignored, so they do not dirty the tree).
Not part of the freeze: `out_v44_smoke/`, `out_v43_smoke/` (plumbing only; delete or commit before running, since the run
script needs a clean tree).

**Open items that do not block a freeze:** the EC file download and README licence check (if fetched, regenerate the manifest
before freezing; otherwise EC arms are "not run"); reference verification before `refs.bib`; the manuscript text fixes of
PROOF_REVIEW.md (Appendix C, G2(3c) proposition, G5 theorem and wording, Prop. stable(c), the per-bin pooling remark); the
optional converse T0(d2) check suggested by the proof review (run by the reviewer, not added to T0).
