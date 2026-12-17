# PREREG v4.3: a computational / identification paper on counterfactual transport, with G2F as a negative case study

Written 2026-12-17, **before any confirmatory v4/v4.1/v4.2/v4.3 run**. It replaces `PREREG_v4_2.md` (never frozen; kept as
the record with an erratum note at its top) and answers every item of the round-3 report `REVIEW_prereg_v4_2.md`
(changelog, section 12). Where a section says "as v4.2", the cited text of `PREREG_v4_2.md` is part of this
pre-registration unchanged; everything that differs is written out here.

The decision is computed by `strengthen/scripts/decide_v4_3.py`; its unit test `strengthen/scripts/test_decide_v4_3.py`
enumerates every outcome (section 7). Thresholds are constants in that file and are not changed after the first
confirmatory run; any later change is a deviation (section 11). Every input of the confirmatory run (spec, rule files,
recorded pre-freeze outputs, runners, modules, data arrays, calibration, package versions, upstream pin) is hashed in
`strengthen/FREEZE_MANIFEST_v4_3.txt`; `w43_run_all.sh` refuses to start on a mismatch, a dirty tree, a moved upstream
repository, different package versions or an unhashed EC file (section 8).

**Author decision (taken before this file, not reopened here).** Target venue: **Statistics and Computing**. Both G2F
superiority designs are unwinnable, so the paper is **re-scoped** to a computational / identification paper: general
ker-D identification theory, the minimax SDP rule and SDP risk bounds, the split-sample certificate, the genkd software,
and failable simulation checks; **G2F is a pre-specified negative / descriptive real-data case study**. The v4.1 venue
commitment S-10 ("NARROW and THEORY_NOTE never go to Statistics and Computing") is **revoked as an explicitly disclosed post
hoc deviation** (section 11).

**Status at the end of this file** (section 13): ready to freeze once the files listed there are committed and pushed.
One rule file (`out_v43_prefreeze/KNCOV_RULE_v43.txt`) is already committed and pushed (commit `b4e3e71`), alone, before its
script existed (review S-1).

---

## 0. What has been seen before the freeze

### 0.1 Seen before v4 (as v4.2 0.1)

W1 go/no-go (NL1, NL2, NL3, NL3b, seeds 0-2; N1 failed narrowly: identified-risk error 3.8 % vs 3 %, per seed
0.1 / 4.0 / 7.2 %). W2 go/no-go on G2F (void as evidence of the method; **scored reuse, L_sym and the oracle against
test-split outcomes** of random 70/30 environment splits; shares reuse 19.8-49.0, L_sym 29.1-51.0, oracle 42.4-61.3). W3
go/no-go (GROT, fit seeds 0-4: BET 280/280, CLT 0.939, median ratio L_sym 1.74). G2F schema counts and the trait.csv hash.
The A1 violation of (1, m, s).

### 0.2 Seen while writing v4.1, v4.2, v5 and v4.3 (after v4, before this freeze)

(a)-(h) **as v4.2 0.2(a)-(h)** (T0 tables, v4.2 power check, timing, dm_control structure, G2F schema, decision code,
label-permuted dry run, smoke tests), with these corrections and additions from the round-3 review:

- **0.2(b) v4.2 power check.** Verdict UNWINNABLE: P̂ = 0/20 pseudo-studies passed G_primary, and 0/20 the pre-declared
  redesign. **Resolution (M-6):** 0/20 is compatible with a true pass probability up to about 0.14 (one-sided 95 %), so
  "UNWINNABLE" means P < 0.15, not P = 0.
  - **Rule before result (S-1):** "the rule was written before the script" rests on file modification times only. They are
    consistent with that order (rule 14:56:30, first smoke output 14:59:17, recorded JSON 16:05:20), but **not
    independently anchored**: the first commit that contains the rule file (04f2ab0) also contains its result.
  - **Resampling bias (S-2):** a resampled environment was copied into the pseudo-training set as separate environments
    `e#0, e#1, ...`. (a) The leave-one-environment-out hybrid mean of `e#0` then includes the exact copy `e#1`, so training
    residuals are under-dispersed; (b) copies are separate clusters, so η_n is understated. **Both favour PI-UN** (near
    I/2) over shrunk reuse, so P̂ is an over-estimate (median PI-UN − SR gain +0.16 in resampled studies against −0.91 in
    the unresampled study 0). The unresampled study already fails (7/25 folds, p = 0.73), so the verdict cannot flip. Not
    rerun: no further G2F outcome looks are made before this freeze. No v4.3 code resamples real environments; the v4.3
    synthetic check generates fresh studies instead (section 4.3).
  - **Provenance (M-1):** the recorded `g2f_prefreeze_v42.json` was produced before the last edits of
    `g2f_prefreeze_v42.py`, `genkd.py` and `g2f_core.py`. The round-3 reviewer re-ran the frozen code (4 processes,
    1 244 s): every numeric field equals the recorded JSON (0 differences above 1e-6). Closed; the JSON and logs are now
    hashed (section 8). The rerun stays available as run step 0c.
  - **G_HOMOSK (M-5):** the same check put the G_HOMOSK quantity at 0.58 (> 0.25) on fold-0 training environments: its
    failure is pre-known (section 6).
- **0.2(g) permuted dry run (M-4), wording corrected:** the two-way bootstrap holds its size **under the simulated additive
  null** (Gaussian and t3 location + year + environment components taken from permuted-label loss differences). That null
  does not reproduce the heterogeneous, skewed per-fold paired differences of the real data (per-fold PI-UN − SR from −7.3
  to +5.6 share points in the reviewer's check), and there are 8 year clusters. "Holds its size" is a statement about that
  null only. One-sided size 0.030 at 0.025 with 1 000 simulations (Monte Carlo se 0.005) is compatible with nominal.
- **0.2(i) v5 go/no-go (after the v4.2 text was drafted; commit 8f4fff1; `out_v5_gonogo/`).** A genomic-feature design
  (basis B5 = (1, m, z1, z2), genotype PCs) was checked with its own rule file before its scripts (anchoring as in S-1:
  file times only). **It scored rules on observed outcomes:** in REAL mode it computed realised losses
  ‖ρ_b − Lρ_a‖² of PI-UN (B5), PI-UN (1, m) (the v4.2 primary), shrunk reuse, PI-UN q = 1, KN L_id (B5), the B5 oracle and
  the blind rule on pseudo-test environments drawn from the **173 fold-0 training environments, i.e. about 80 % of all 217
  environments, each a test environment of other confirmatory folds** (40 pairs per environment). Reported: PI-UN (1, m) −
  SR in REAL mode, median over 20 resampled studies +0.10 share points (unresampled study −0.3); PI-UN (B5) − SR −1.8
  (unresampled −3.0); oracle (B5) − SR +0.8; P(G_primary_v5) = 0 in MODEL and REAL mode; verdict UNWINNABLE. Before its
  rule, v5 also read genotype-only structure (PC variance shares, tester association, corr(z1, silking) = 0.51,
  A1 conditioning; no trait outcome). Post hoc diagnostic: min tr Γ_00 over the identified set is 0 in (1, m) and B5.
  The NOGO text over-reached in two places; corrected in `out_v5_gonogo/NOGO.md` (appended section): the negative
  conclusion is about superiority / non-inferiority of factual-only rules on G2F; EC covariates are untested.
- **0.2(j) The round-3 reviewer's own look** (REVIEW_prereg_v4_2 B2, disclosed for completeness): on the 173 fold-0
  training environments with its own 5-fold split (seed 424242), 60 pairs per environment, realised losses: pooled shares
  blind 0, reuse 41.3, SR 55.5, I/2 53.0, PI-UN (1, m) 53.3 (−2.15 vs SR, se 3.1), privileged oracle 56.8 (+1.33, se 1.4),
  feature-free best constant L* 57.1 (+1.64, se 1.1). It fed nothing back into the design.
- **0.2(k) v4.3 pre-freeze work (no G2F outcome read).**
  - KNCOV rule written and committed + pushed alone (commit b4e3e71) before its script.
  - Script `w43_kncov.py`; first smoke runs on synthetic data (scenarios A and B, 50 pairs per environment, 3 s per fold),
    replaced by the final smoke set of section 13.
  - Synthetic failability / power / ceiling check (section 4.3): **NOT ADOPTED** by its own pre-declared rule.
  - Decision code and tests (section 7), runner and manifest (section 8), package versions and upstream pin recorded.
  - The `_cal` fallback of `cwk/cells.py` now raises on a missing or unreadable calibration file (B-1).

### 0.3 What is confirmatory, and what the data have already been used for

- Simulation parts (W1, W3 synthetic, GROT, dm_control) use new seeds, folds and evaluation sets (as v4.2 0.3). One
  exception, unchanged: a GROT cell's evaluation population is fixed per cell and is the one the W3 go/no-go used; only the
  fit seed (5-9) is new. The GROT arrays are now hashed (B-1), so "the same population" is verifiable.
- **G2F is not virgin data, and rules have been scored on its observed outcomes.**
  - The void W2 run scored reuse, L_sym and the oracle against test-split outcomes (about 83 % of environments).
  - The v4.1 and v4.2 power checks used second moments and per-environment cross-hybrid fits of the 173 fold-0 training
    environments (model-based; risk differences that estimate realised loss differences).
  - **The v5 go/no-go (0.2(i)) scored PI-UN (1, m), PI-UN (B5), shrunk reuse, PI-UN q = 1, KN L_id (B5), the B5 oracle and
    the blind rule on realised losses of those 173 environments** (about 80 % of all 217; each a test environment of other
    folds). The reviewer's look (0.2(j)) did the same for further rules.
  - Consequence: the G2F p-values and the claims G_primary, G_NONINF, G_FEAT and G_HOMOSK are **not from untouched
    outcomes**. They are computed exactly as pre-registered, reported as **pre-known fails** (section 6), and gate nothing.
  - KNCOV (section 4.3): realised losses of shrunk reuse and the blind rule (as shares) were seen in v5 REAL mode; KN L_id in
    basis (1, m) was never scored on realised loss, and no realised loss was ever compared with an A2 interval. Its expected
    direction comes from the model-based oracle point of 0.2(b) and is stated in the rule.
- The power-check fold (repetition 0, fold 0) is part of the confirmatory design (as v4.2).

---

## 1. Positioning (re-scoped)

A computational-statistics methods paper: **identification, computation and certification of cross-action
(counterfactual) transport in random-coefficient models from factual second moments, with software, failable simulation
checks and a negative real-data case study.** Classical parts are cited as such (as v4.2 section 1).

Claimed as new (and nothing else):
1. The kernel of the factual map D for an arbitrary finite feature basis, including A1 failure, and the unknown-noise null
   space (−E_00 ⊗ Z, Z) under the equal-noise-across-actions assumption (G2(3b)), with its consequence for 𝓛_id.
2. Under known noise (A2): the identified-risk rule subspace 𝓛_id, the rule L_id, and the identification ⇒ SDP bound ⇒
   certificate chain. Under unknown noise: 𝓛_id is trivial or empty; the minimax rule's risk is bounded by an SDP over the
   identified set, not identified.
3. An exchangeable betting certificate with a validity theorem, and its measured coverage and tightness.
4. Software (genkd) with exact-arithmetic tests (T0) and failable population and finite-n checks.
5. **A negative real-data case study (G2F), pre-specified:** factual second moments carry almost no transportable
   cross-hybrid structure beyond a common environment effect; shrunk reuse is near the privileged-oracle ceiling (oracle −
   SR about 1 share point in resampled studies, 2-3 in the unresampled one, fold-to-fold sd about 5); the identified set
   under unknown noise contains "no shared disturbance". This is a finding about when factual moments identify transport.

**Headline rule per claim type (as v4.2):** simulators: L_id (A1/A2 hold there); certificate: L_id; real data: PI-UN
(bounded, not identified), reported with every arm. The abstract states the factual-only restriction, that G2F is a
negative case study, and that every G2F environment was used in pre-freeze looks.

**Not claimed in any outcome:** beating the zero-skew completion; a rank-aware rule; rich or universal feature spaces;
minimaxity among all measurable rules without Gaussianity; "the features help on real data" unless G_FEAT passes; any
real-data superiority or non-inferiority as a confirmed result (G2F criteria are descriptive whatever their value).

## 2. Theory and code

As v4.2 section 2 and 2.1 (G1, G2 with (3b) and (3c), G3 remark, G4, G5; genkd: product reduction, moment regression,
ker D by SVD, two radii η / η_c and the τ-centre, L_id by KKT, solver policy, zc, HH). Added (used by section 4.3):

- **A2 excess.** Let the unshared variance be U = N − N_rep (hybrid × environment, not averaged by plot replicates). For a
  rule L, input one plot of a and target the mean of n_b plots of a′, the true risk exceeds the A2 prediction (which
  absorbs U into Γ_00) by exactly 2 tr(L U) (symmetrised). It is 0 for the blind rule whatever U is (so the blind rule is a
  positive control of any A2-interval test) and 2 tr U for reuse.
- **η_n is not a calibrated 95 % radius (S-3).** genkd turns a cluster-robust covariance into the radius of a ball that
  circumscribes a 95 % Wald ellipsoid (λ_max). On G2F the v4.2 code clusters by environment, which 0.2(g) shows to be
  anti-conservative (location effects dominate). In the paper η_n on G2F is called a **heuristic radius**; interval widths
  and the out-of-sample guarantee check are descriptive. The v4.3 KNCOV test uses max(two-way location × year, location)
  clustering, and its calibration is checked on synthetic data only (section 4.3).

**T0 (gate):** the 13 tests of `test_genkd.py`, re-run on the frozen commit as run step 1.

## 3. W1: numerical checks

As v4.2 section 3 (worlds NL1-NL4, bases, CV, arms, population check, finite-n design, N1_n, N1_noise_not_bias with
se_320k, N1_acc, N4_n, N4_acc, N2). Changes:

- **FINITE_N (gate, new):** N1_n ∨ N1_noise_not_bias. It can fail on data: the W1 go/no-go measured 3.8 % at n = 20 000
  against the 3 % threshold. If FINITE_N fails, the paper makes population-level identification claims only.
- **M-3:** the slope criterion uses the 97.5th percentile of the seed-bootstrap distribution (2 000 resamples of 5 seeds),
  i.e. a one-sided 97.5 % upper bound (the v4.2 code comment said "one-sided 95 %"; the computation is unchanged). With 5
  seeds (126 distinct resamples) the bootstrap is coarse; se_320k is biased low and the 0.01 floor of the tolerance
  dominates. Stated in the paper.

## 4. Evidence breadth

### 4.1 G2F: pre-specified negative / descriptive case study

Data, folds, pairs, arms, bases, metrics, inference and every G2F criterion **exactly as v4.2 section 4.1** (G_primary =
G_R1 ∧ G_P1 ∧ G_P2 ∧ H_G1 ∧ H_G2; secondaries G_LOYO, G_LOLO, G2_primary, G_KN, G_COLD, G_SEC, G_FEAT, G_NONINF,
G_HOMOSK). All are **claim-level and descriptive**; none gates the label. The paper reports the pre-registered result
first, with the power-check prediction next to it, and states that G_primary, G_FEAT, G_NONINF and G_HOMOSK were
**pre-known fails** (section 6). EC arms: run only if the EC file is hashed in the manifest; otherwise "not run", and
weather / soil / EC covariates as transport features are reported as **untested**.

### 4.2 W2-b: simulated parameter-shift cells

As v4.2 section 4.2 (cells R-MD, R-GO, F-MD, F-GO, R-NL; claims D1, D2, D_NL, D3_vs_hh, D3_determinism).

### 4.3 KNCOV: failable real-data validity test of the known-noise interval (rule committed first)

**Rule:** `out_v43_prefreeze/KNCOV_RULE_v43.txt`, committed and pushed alone (commit `b4e3e71`, SHA-256 `97b386e5…28f5`)
before `w43_kncov.py` existed. Summary (the rule file is authoritative):

- **Question.** Does the A2 (known-noise) interval for the risk of the identified-risk rule KN L_id, computed on training
  environments, cover the realised transported loss on held-out environments? It is a validity test, not a superiority
  test. **Expected outcome stated before the script existed: failure** (model-based tr(N_or − N_rep) = 0.23 against
  tr N_rep = 0.43, 0.2(b); theory predicts an excess 2 tr(L U)). Failure would quantify the A2 violation and show why
  only the unknown-noise bound is valid on G2F.
- **Design.** Pair 1, basis (1, m), the 25 primary folds and the primary's pairs (500 per test environment). Per fold:
  KN model with η_n = max(η_2w, η_loc) (two-way location × year, CGM 2011; location); rules KN L_id (primary of the test),
  shrunk reuse, blind (positive control), reuse (quantifies U). Interval [lo, hi] = min / max over 𝒮_η of the mean A2 risk
  of the fold's test pairs; realised mean loss ℓ̂; location-cluster se; covered iff lo − 1.96 se ≤ ℓ̂ ≤ hi + 1.96 se.
- **Criteria.** KNCOV_valid: blind covered in ≥ 20/25 folds. KNCOV_pass: KN L_id covered in ≥ 20/25. KNCOV_sr: shrunk reuse
  covered in ≥ 20/25 (claim). KNCOV_above: KN L_id misses more often above than below (direction). Pair 2 reported.
- **Pre-freeze failability / power / ceiling check (synthetic data only; `w43_kncov_synth.py`).** G2F-shaped generator
  (217 environments over 45 locations × 8 years, 900 hybrids, 260 per environment; Γ blocks and N_rep from 0.2(b));
  scenario A (A2 holds, U = 0), B (U = N_or − N_rep, the G2F magnitude), C (U / 4, reported); 10 studies each, the full
  25-fold test with the confirmatory function. Adoption required (i) A: valid and pass in ≥ 8/10, (ii) B: valid, not pass
  and above in ≥ 8/10, (iii) valid in ≥ 8/10 in A and in B.

  **Result: NOT ADOPTED** (`out_v43_prefreeze/kncov_synth/kncov_synth_verdict.json`; 30 studies, about 7 CPU-min each):

  | scenario (10 studies each) | valid (blind ≥ 20/25) | KN L_id covered ≥ 20/25 | folds covered, KN L_id (every study) | "above" misses | median A2-interval width (KN L_id) | median location-cluster se | mean real − centre prediction, KN L_id | centre-based implied tr U, mean [min, max] over studies (true value, standardised, approximate) |
  |---|---|---|---|---|---|---|---|---|
  | A (U = 0) | 10/10 | 10/10 | 25/25 | 0 | 0.86 | 0.017 | 0.028 | 0.018 [−0.005, 0.047] (0) |
  | B (U = G2F size) | 10/10 | 10/10 | 25/25 | 0 | 0.77 | 0.015 | 0.279 | 0.180 [0.151, 0.213] (≈ 0.16) |
  | C (U / 4) | 10/10 | 10/10 | 25/25 | 0 | 0.81 | 0.016 | 0.092 | 0.061 [0.029, 0.086] (≈ 0.04) |

  Adoption conditions: (i) 10/10 (met), **(ii) 0/10 (not met)**, (iii) 10/10 and 10/10 (met). Losses are in standardised
  trait units (the fold denominator, blind loss minus floor, is about 0.93-1.04).

  **Consequence (pre-declared, applied mechanically).** The test has no power against a G2F-sized A2 violation: with a
  radius that respects location and year clustering, the A2 identified set is about 0.8 loss units wide on the
  fold's test pairs, against an excess 2 tr(L U) of about 0.28 in scenario B (realised minus centre prediction), so coverage
  is decided by the width of the set, not by the data (it is met trivially in A, B and C alike). KNCOV is therefore
  **reported descriptively only**; `decide_v4_3.KNCOV_ADOPTED = False`; the case-study label is CASE_DESCRIPTIVE whatever KNCOV
  returns. No threshold, Z, radius or rule was changed and no second variant was tried (rule section 5). The rule's
  reported quantities (per-fold intervals, the centre-based implied tr U, which recovered U in the synthetic check:
  0.18 in scenario B against a true value of about 0.16, 0.02 in scenario A) are reported in the case study. That an
  honest interval test cannot detect a G2F-sized A2 violation with 45 location clusters is itself stated in the paper as a
  computational finding about identified-set width. A better-powered variant (for example a cluster-bootstrap test of the
  centre-based implied tr U) would need its own rule, committed first, and its own synthetic check; it is not part of v4.3.
- Code added beyond the rule's list (reported only): the τ-centre point prediction per rule and the centre-based implied
  tr U = (ℓ̂_reuse − centre prediction) / 2. The rule's own implied tr U uses the interval midpoint, which is biased because
  the η-ball is cut by the PSD cone; both are reported.

## 5. W3: certificate reliability

As v4.2 section 5 (EX-BET primary; units, rules, synthetic worlds, n-curves; C1_dm, C1_misspec, C2, C3, I3_adopt), with
the C1 gate redefined (S-4):

- **C1_strict (gate):** over GROT units and the **non-trivial rules** only, named as the GROT runner names them:
  `pi_lsym` (the identified-risk rule L_id; pid implementation, equal to genkd under A1 by T0(a)), `pi_centre` (centre rule,
  d = 2 cells only), `pi_minimax` (minimax rule), `zc`. Pooled EX-BET coverage over (unit, non-trivial rule) pairs ≥ 0.95;
  every non-trivial rule ≥ 0.90; every GROT cell over seeds × non-trivial rules ≥ 0.90 (`w43_analyze_extra.py w3nt`);
  in-model synthetic coverage ≥ 0.94 in every (world, n, rule). (Found while smoke-testing v4.3: the v4.2 decision example
  used the names L_id / centre / minimax, which the GROT runner does not emit; v4.2 took the minimum over whatever names were
  present, so nothing was wrong there, but a rule-specific gate must use the runner's names. The schema now requires them.)
  The trivial rules (blind; reuse, which equals shrunk reuse at N = 0; hh_lift) and the all-rule pooled coverage are
  reported only.
- **Stated limits:** the 40 GROT units per rule are 5 fit seeds × 8 cells on fixed evaluation populations, not independent
  draws; no binomial interval is claimed for them. A per-rule threshold of 0.90 tolerates twice the nominal miss rate for a
  single rule; the pooled 0.95 over non-trivial rules bounds the average. The W3 go/no-go covered 280/280, so C1_strict is
  likely to pass; it is kept as a gate because a failure would be decisive for the certificate claim.

## 6. Thresholds adjacent to go/no-go values, and pre-known outcomes (disclosed, not moved)

As v4.2 section 6 (W1_N_TOL 3 % vs the seen 3.8 %; W1_GEN_N_TOL; W1_N2_GAIN vs +5.2; G_MEAN_GAIN; C_CLT vs 0.939). New
constants: KNCOV_Z = 1.96, KNCOV_PASS = 20/25 (fixed in the rule file before its script); C1_strict uses the v4.2
constants on the non-trivial rules. **Correction of v4.2 section 6 (M-5):** v4.2 said G_HOMOSK was set "with no data seen
on it"; its threshold was set before the v4.2 power check, but that check then measured the quantity at 0.58 > 0.25.
**Pre-known outcomes on G2F** (each will be reported as such, next to its result):

| criterion | what was seen before the freeze | expected |
|---|---|---|
| G_primary (and the redesign) | P̂ = 0/20 (v4.2), 0/20 (v5 MODEL and REAL) | fail |
| G_FEAT | P̂(G_FEAT) = 0/20 (v4.2) | fail |
| G_NONINF (margin 2) | never rejects (p ≥ 0.19 v4.2, ≥ 0.22 v5); margin below the fold-to-fold se of about 3 | fail |
| G_HOMOSK | 0.58 > 0.25 on fold-0 training environments | fail |
| KNCOV_pass | model-based A2 violation (0.2(b)); synthetic check: no power | likely pass (no power), descriptive |

## 7. Decision table (`decide_v4_3.label_of`, `decide_v4_3.decide`)

**Gates (five; review S-4):** theory_exact = T0 ∧ N1_pop ∧ N4_pop; C1_strict (section 5); FINITE_N (section 3); KNCOV_valid
and KNCOV_pass (section 4.3; they enter the label only if KNCOV_ADOPTED, which is False).

**Label = core / case** (HOLD has no case part):

| theory_exact | C1_strict | FINITE_N | core label | paper |
|---|---|---|---|---|
| no | any | any | **HOLD** | no writing; diagnose (T0 failure = code; population failure with T0 passing = theory or a population-only path) |
| yes | yes | yes | **COMP_FULL** | identification theory + SDP rules and bounds + valid certificate + finite-n accuracy + software + case study |
| yes | no | yes | **COMP_NO_CERT** | as COMP_FULL without the certificate claims |
| yes | yes | no | **COMP_POP_ONLY** | population-level identification claims only (no finite-n accuracy claim) + certificate |
| yes | no | no | **THEORY_NOTE** | identification note; empirical claims dropped |

| KNCOV_ADOPTED | KNCOV_valid | KNCOV_pass | case label |
|---|---|---|---|
| no (the pre-declared synthetic check failed) | any | any | **CASE_DESCRIPTIVE** |
| yes | no | any | CASE_UNINTERPRETABLE |
| yes | yes | yes | A2_CONSISTENT |
| yes | yes | no | A2_CONTRADICTED |

Reachable labels with KNCOV_ADOPTED = False: HOLD, COMP_FULL/CASE_DESCRIPTIVE, COMP_NO_CERT/CASE_DESCRIPTIVE,
COMP_POP_ONLY/CASE_DESCRIPTIVE, THEORY_NOTE/CASE_DESCRIPTIVE. The code keeps the adopted branch (tested) so that the
encoding of the rule is visible.

**Does the label carry evidence (S-4)?** FINITE_N can fail on data (it failed its 3 % threshold in the W1 go/no-go; only
the noise-not-bias route can rescue it, and that route is near its tolerance by construction, v4.2 section 3). C1_strict can
fail and, restricted to non-trivial rules, is no longer padded by rules whose bound holds trivially. theory_exact can fail
(a population check is a hard test of code and theory). The real-data gate that the reviewer proposed is pre-registered,
but its own pre-declared failability check showed no power, so by its rule it does not gate (section 4.3). Stated plainly:
**no real-data result gates the label**; the label's evidence is computational.

**Venue (B-3):** not a function of the label; `decide` returns the fixed note VENUE_NOTE (section 10).

**Claims and exclusions:** blocks in `decide_v4_3.BLOCKS` (34 boolean criteria: 5 gates + 29 block criteria). The G2F
block always carries the negative-case-study disclosure (G2F_CASE) and the scope statement (G2F_SCOPE: the negative
finding is about superiority / non-inferiority of factual-only rules on G2F; EC covariates untested). Pre-known fails are
labelled as such. The KNCOV block states whether the test was adopted.

**Unit test (`test_decide_v4_3.py`):** the label over all 2^5 gate combinations × both KNCOV_ADOPTED values, against an
independent table; the label reads the gates only; monotonicity of the core label in the quality gates (partial order);
the KNCOV gates never move the core label; every block × all gate combinations × all values of its own criteria (× both
adoption values for the KNCOV block), **each block run on a guarded mapping that raises on any undeclared key** (so the
block enumeration is, by factorisation, an exhaustive enumeration of decide over all 2^34 outcomes); decide = label + blocks
on 10^5 random outcomes; every criterion consequential; no claim without its criterion; HOLD has no claim; the venue note
is constant; the criteria edges (KNCOV 20/25, ± z se, solver failures and NaN, the positive control; C1 on non-trivial
rules; FINITE_N; theory gate; G2F does not gate); decide's KNCOV criteria equal the runner's on 3 000 random studies;
KNCOV_ADOPTED equals the recorded synthetic verdict.

## 8. Pipeline, runners and freeze manifest (B-1, M-2)

| part | runner | analysis |
|---|---|---|
| T0 | `test_genkd.py` | `out_v43/T0.json` |
| W1 | `w42_w1_pop.py`, `w42_w1.py`, `w42_worlds.py` | `w42_analyze.py w1` |
| W3 synthetic, GROT | `w42_w3synth.py`, `w42_grot.py` | `w42_analyze.py w3`, `w43_analyze_extra.py w3nt` |
| W2-b / W3 dm_control | `w42_dm.py`, `w42_cert.py` | `w42_analyze.py sim`, `w42_analyze.py w3` |
| G2F case study | `w42_g2f.py`, `g2f_core.py` | `w42_g2f_analyze.py` |
| KNCOV | `w43_kncov.py` | `w43_analyze_extra.py kncov` |
| merge | | `w43_merge.py` → `decide_v4_3.validate_summary` → `out_v43/verdict.json` |

v4.2 runners write to `strengthen/out_v42/<part>/` (their fixed location); v4.3 additions and the verdict to
`strengthen/out_v43/`. Runners print status and timing only.

**`FREEZE_MANIFEST_v4_3.txt`** (written by `make_manifest_v4_3.sh`; check `cd /home/user/world_models && sha256sum -c
strengthen/FREEZE_MANIFEST_v4_3.txt`) hashes:
- this file, PREREG_v4_2.md, REVIEW_prereg_v4_2.md;
- every rule file and recorded pre-freeze output: `out_v42_prefreeze/*` (power-rule file, power-check JSONs and logs,
  T0 log, decide enumeration log, permuted dry-run size, the aborted-run log), `out_v42_perm/g2f/*.json`,
  `out_v5_gonogo/*` (rule, its hash, JSONs, log, summary, diagnostic, NOGO.md), `out_v43_prefreeze/` (KNCOV rule,
  synthetic-check JSONs, verdict and log, ENV_VERSIONS.txt, UPSTREAM_PIN.txt);
- every runner, analysis, decision and test file (v4.2, v5 and v4.3 scripts), `make_manifest*.sh`, `bounds.py`,
  `w3_unit.py`, `cwk/*.py`, `experiments/paper_common.py`;
- data: `ext/g2f/trait.csv`; **the 24 GROT arrays `results/cwk/data/GROT_*.npz`** (gitignored, 2 GB; the manifest is their
  only record; a missing array would otherwise be regenerated silently by `paper_common.ensure_data`);
  **`results/cwk/CALIBRATION.json`**; the EC file if present.
- **Package versions:** `out_v43_prefreeze/ENV_VERSIONS.txt` = python version + sorted `pip freeze` (numpy 2.4.6, scipy
  1.17.1, cvxpy 1.9.4, clarabel 0.11.1, scs 3.3.2, torch 2.15.0+cpu, scikit-learn 1.9.1, pandas 3.1.2, mujoco 3.11.0,
  dm_control 1.0.44). Note: the round-3 review listed numpy 2.5.3 and scipy 1.18.1; the interpreter used for every v4.x
  script (`/usr/local/bin/python3`) imports numpy 2.4.6 and scipy 1.17.1 at the time of writing. The run script compares
  the live `pip freeze` with the recorded file and refuses on any difference.
- **Upstream simulator:** `out_v43_prefreeze/UPSTREAM_PIN.txt` (path `/home/user/cwm_upstream`, commit
  5c84bba92b2ff19d41175070a61238fa1396d10d, clean tree). The run script refuses if the commit differs, the upstream tree is
  dirty, or `CWM_UPSTREAM` is set to another path.
- **CALIBRATION.json fallback:** `cwk/cells.py:_cal` now raises on a missing or unreadable file (it used to return the
  default silently); a key absent from the file keeps its documented per-cell default, as before. GROT cells read no
  calibration key (code read), so this cannot change a confirmatory GROT unit.

**`w43_run_all.sh` refuses to start** unless: the working tree is clean apart from `out_v42/` and `out_v43/`; the manifest
check passes; the upstream pin holds; the installed packages equal ENV_VERSIONS.txt; the EC file is hashed or absent (if
absent, `G2F_EC_CSV` is pointed at an impossible path so that an EC file appearing mid-run cannot switch EC arms on for some
folds); the frozen commit is on origin/main. It records the commit, re-checks the manifest at the end, and runs T0 and
`test_decide_v4_3.py` first.

## 9. Compute budget and run order

As v4.2 section 9 (≈ 23 CPU-h nominal; plan for one and a half days on 4 workers; cost-only reductions logged), plus
KNCOV: 50 folds × about 20 s (measured on G2F-sized synthetic data at 500 pairs per environment) ≈ 0.3 CPU-h.
**Run order** (`w43_run_all.sh`): 0 refusals, commit record; 0c optional power-check rerun; 1 T0 and decide tests; 2 W1
population check, then W1; 3 W3 synthetic, then GROT; 4 dm_control smoke, then 25 units; analyses sim, w3, w3nt; 5 G2F pair 1
→ LOYO → LOLO → cold-start → pair 2, G2F analysis, then KNCOV pairs 1 and 2 and its summary; 6 manifest re-check → merge →
decide_v4_3 → `out_v43/verdict.json` → paper.

## 10. Venue

**Statistics and Computing**, chosen by the author after the round-3 review and the two UNWINNABLE verdicts. This is a
human decision, recorded here and in section 11; it is not a function of the label. Requirements as checked in
`JOURNAL_REQUIREMENTS.md` (sn-jnl, abstract 150-250 words, 4-6 keywords, Statements and Declarations, data availability
with DOI 10.25739/tq5e-ak26, LLM-use statement in Methods; the submission form read screen by screen). The cover letter
states the earlier desk rejection and that the real-data section is a negative case study. Risk stated, not removable: an
editor may repeat "limited evidence of broader applicability".

A HOLD outcome means no submission. A THEORY_NOTE outcome is sent nowhere until the author decides again (a further
human decision, recorded as such).

## 11. Deviations

Rules as v4.2 section 11 (crash fixes that do not change an estimand and the cost rule are allowed and logged; anything
else is a deviation reported with the pre-registered result first). **Recorded now, before any confirmatory run:**

1. **Revocation of the S-10 venue commitment (post hoc, disclosed).** v4.1 fixed that NARROW and THEORY_NOTE outcomes never
   go to Statistics and Computing, and v4.2 coded this in `decide_v4_2.VENUE`. The author revokes it **after** seeing that
   both G2F superiority designs are UNWINNABLE. Reason, stated plainly: the ceiling analysis shows that no factual-only rule
   can reach the pre-registered real-data gate on G2F; even the privileged oracle beats shrunk reuse by only about 1 share
   point (0.8-1.3 in resampled studies, 1.3-1.6 in the reviewer's re-run, 2.2-3.1 in the unresampled study; G_P1 needs 2
   points and 20/25 folds, with a fold-to-fold sd of about 5). The "+2 points and 20/25 folds" thresholds were set in v4
   without a ceiling analysis; that is the root cause of both verdicts. The paper's pre-registration section reports
   S-10, its revocation and this reason.
2. **Re-scoping** to a computational / identification paper with G2F as a negative case study (section 1): a post-power-
   check design change relative to v4.1 and v4.2, reported as such. All v4.2 G2F criteria are kept and computed as
   registered; none gates.
3. **Label redesign** (section 7): FULL / NARROW / THEORY_NOTE replaced by core × case labels; C1 restricted to non-trivial
   rules; FINITE_N promoted from claim to gate. Made before any confirmatory result.
4. **`cwk/cells.py`** changed (`_cal` raises on a missing or unreadable calibration file). The v4.2 manifest
   (`FREEZE_MANIFEST.txt`) therefore no longer verifies; it is superseded by `FREEZE_MANIFEST_v4_3.txt`.
5. **KNCOV** pre-registered (rule committed first) and, by its own pre-declared failability check, reported descriptively
   only. The descriptive centre-based implied tr U is an addition to the rule's list of reported quantities.

## 12. Changelog v4.2 → v4.3 (every round-3 item)

| ID | Round-3 item | Resolution in v4.3 |
|---|---|---|
| B-1 | Manifest does not hash every input | `make_manifest_v4_3.sh` hashes the 24 GROT arrays, CALIBRATION.json, every recorded pre-freeze output (v4.2, permuted run, v5, v4.3), every runner/module/test, ENV_VERSIONS.txt (pip freeze) and UPSTREAM_PIN.txt; `_cal` raises instead of defaulting; `w43_run_all.sh` refuses on a dirty tree, a moved/dirty upstream or a foreign `CWM_UPSTREAM`, different packages, an unhashed EC file, or an unpushed commit, and re-checks the manifest at the end (section 8) |
| B-2 | §0.2/§0.3 false after v5; v5 look omitted | 0.2(i) discloses the v5 REAL-mode scoring of the 173/217 environments (rules listed), the genotype-only exploration and the NO-GO; 0.2(j) the reviewer's own look; 0.3 rewritten; G_HOMOSK contradiction fixed (section 6); erratum note at the top of PREREG_v4_2.md; §13 updated |
| B-3 | Venue open and hard-coded | Author decision: S&C; venue removed from the decision code (VENUE_NOTE constant, tested); S-10 revocation recorded as a post hoc deviation with its reason (sections 10, 11) |
| S-1 | Rule-before-result rests on mtimes | Stated "consistent with file times, not independently anchored" for v4.2 and v5 (0.2(b), NOGO correction). Going forward: the KNCOV rule was committed and pushed alone (b4e3e71) before its script existed; any further rule file must be committed and pushed before its script exists |
| S-2 | Duplicate resampled environments leak and break clustering | Disclosed with mechanism and direction (favours PI-UN; P̂ over-estimated; verdict cannot flip because the unresampled study fails); not rerun (no further G2F looks); no v4.3 code resamples real environments (0.2(b)) |
| S-3 | η_n with environment clusters is not a 95 % radius | Stated as a heuristic radius on G2F in the paper (section 2); KNCOV uses max(two-way location × year, location) clusters, with calibration checked on synthetic data only (section 4.3) |
| S-4 | Label carries little evidence | Five gates; C1_strict on non-trivial rules only; FINITE_N (can fail: 3.8 % seen) promoted to a gate; KNCOV gates pre-registered (descriptive by their own failability check); stated plainly that no real-data result gates the label (section 7) |
| M-1 | Recorded JSON from older script versions | Closed by the reviewer's identical re-run; JSON and logs hashed; rerun kept as step 0c |
| M-2 | Run script gaps (EC step, clean tree) | EC hashed or forced "not run"; clean-tree, upstream, package and push checks; end-of-run manifest re-check |
| M-3 | Slope bound wording | 97.5th percentile = one-sided 97.5 % bound; coarseness of the 5-seed bootstrap stated (section 3) |
| M-4 | Permuted dry run size claim | Restricted to the simulated additive null; heterogeneity and 8 year clusters stated (0.2(g)) |
| M-5 | G_HOMOSK "no data seen"; pre-known fails | Corrected; pre-known-outcome table (section 6); decide labels them in the claim text |
| M-6 | P̂ resolution | "UNWINNABLE" = P < 0.15 (0/20) (0.2(b), NOGO correction) |
| M-7 | "Technically ready to freeze" | Section 13 lists exactly what remains; v4.2 erratum |
| NOGO B4 | Over-reaching conclusions | Appended correction in NOGO.md: claims restricted to superiority / non-inferiority on G2F; EC covariates untested; P(G_alt) = 0 is a power fact; decide's G2F_SCOPE claim carries the same restriction |
| C-3 | Failable real-data validity test | KNCOV (section 4.3): rule committed first, exact thresholds, meaning of pass/fail, synthetic-only failability check; result NOT ADOPTED, reported descriptively |

## 13. Freeze status

**Done before this file was finalised:**
- `out_v43_prefreeze/KNCOV_RULE_v43.txt` committed and pushed alone (b4e3e71) before `w43_kncov.py` existed.
- KNCOV synthetic check run and applied mechanically: NOT ADOPTED.
- `test_decide_v4_3.py`: 23 tests pass (14 s; the guarded block enumeration covers all 2^34 outcomes by factorisation).
- `test_genkd.py` and `test_decide_v4_2.py` (unchanged) re-run: 41 passed, 1 skipped (the 2^30 enumeration, run in v4.2), 103 s.
- Smoke tests on synthetic / non-confirmatory data (outputs in `out_v43_smoke/`; only status was inspected):
  `w43_kncov.py --smoke` (synthetic scenario A, folds 0-24 for pair tags 1 and 2, 20 pairs per environment; scenario B
  fold 0); `w43_analyze_extra.py w3nt` on the 8 v4.2 GROT smoke units (seed 99) and `kncov`; `w43_merge.py` →
  `decide_v4_3.validate_summary` → `decide` on the v4.2 smoke summaries (already padded to the full schema in v4.2): a
  verdict was produced. This smoke run found that the GROT runner names the non-trivial rules `pi_lsym`, `pi_centre`,
  `pi_minimax`, `zc` (section 5); fixed before the freeze. `W43_CHECK_ONLY=1 w43_run_all.sh` refuses on the current
  (uncommitted) tree, as it should.
- `w43_kncov.py` was edited once after the synthetic check started: command-line output naming only (smoke output
  folders); `kncov_fold`, `fold_events`, `study_criteria` and the generator are unchanged since the check began.
- `FREEZE_MANIFEST_v4_3.txt` generated after the last edit of every listed file; `sha256sum -c` from the repository root:
  all 143 files OK (`sha256sum -c strengthen/FREEZE_MANIFEST_v4_3.txt` from `/home/user/world_models`).

**Freezing means** committing and pushing to main: this file; `FREEZE_MANIFEST_v4_3.txt`; `out_v43_prefreeze/`;
`out_v5_gonogo/NOGO.md` (correction appended); `PREREG_v4_2.md` (erratum note); `cwk/cells.py`; every v4.3 script
(`decide_v4_3.py`, `test_decide_v4_3.py`, `w43_*.py`, `w43_run_all.sh`, `make_manifest_v4_3.sh`). `w43_run_all.sh` refuses
to run from an uncommitted or unpushed state. The recorded logs listed in the manifest (`out_v42_prefreeze/*.log`,
`out_v5_gonogo/*.log`, `out_v43_prefreeze/kncov_synth.log`) are matched by the repository's `*.log` ignore rule and must be
added with `git add -f`, so that a clean clone verifies; the 24 GROT arrays (2 GB, ignored) stay local and are verified by
hash only. Not part of the freeze: `out_v43_smoke/` (plumbing only; may be committed
for the record).

**Open items that do not block a freeze:** the EC file download and the README licence check (if the EC file is fetched,
regenerate the manifest before freezing, otherwise EC arms are "not run"); reference verification before `refs.bib`; the
proofs' internal review pass (theory gate, section 2 of v4.2).
