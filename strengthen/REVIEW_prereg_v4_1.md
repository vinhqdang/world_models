# Referee report, round 2: PREREG_v4_1 (target: Statistics and Computing)

Reviewer role: hard, fair, before any confirmatory run.

**Read in full:** `PREREG_v4_1.md`, `REVIEW_prereg_v4.md`, `scripts/genkd.py`, `scripts/test_genkd.py`, `scripts/decide_v4_1.py`,
`scripts/test_decide_v4_1.py` (structure and edge tests), `scripts/g2f_prefreeze.py`, and all of `out_v41_prefreeze/` (T0 log, enumeration log,
POWER_RULE file, g2f_prefreeze.json).

**Run by me:**
- `pytest strengthen/scripts/test_genkd.py strengthen/scripts/test_decide_v4_1.py`: **32 passed, 1 skipped, 97.6 s.** The skipped test is the 2^26 full
  enumeration (it needs `DECIDE_FULL=1` and takes about 294 s). I did not rerun it. I relied on `decide_full_enum.log` (OK, 67 108 864 outcomes).
- Every number in §0.2 (a)-(c) matches the logs and JSON: T0 tolerances, timings, power-check ranges, 66 cross-tester pairs, 18 % LH195.
- Three extra checks of my own, in the scratchpad only, nothing edited:
  - (i) q = 1 unknown-noise minimax with N_lb > 0;
  - (ii) the pre-registered shrunk-reuse (SR) matrix against the one the power check used;
  - (iii) the centre of S_η against the plug-in estimate.

I did **not** re-measure dm_control timings (§0.2d). I have no basis to dispute them.

**Verdict: ANOTHER ROUND (short).** There are no blocking items. There are five serious ones, all fixable in a few hours without touching the data
(§5). The theory corrections are right in substance but over-generalised. The primary should stay PI-UN (§3).

---

## 1. Round-1 items: is the fix actually there?

Status refers to what exists in the repo, not to what the changelog asserts. Where the item is a design rule for scripts that do not exist yet
(W1/W3/dm_control/G2F runners, `merge_v4_1.py`), I mark it RESOLVED only if the spec is unambiguous and, where code exists, the code matches.

| ID | Status | Evidence / remaining issue |
|---|---|---|
| **B-1** primary unwinnable, power unknown, no shrunk reuse | **PARTIAL** | (1, m) primary: present, and T0(g) confirms A1 (ker D = 1 for known noise, 4 for unknown). SR arm and q=1 arm: specified. The power check, however, (a) uses a *different* SR from the one pre-registered (N-1), (b) is a vacuous test (N-2), (c) evaluates at an arbitrary "centre" (N-3), (d) ignores the fold-count criterion (N-2). The B-1 request ("a calculation that can fail") is not met. |
| **B-2** HOLD gate tests the algebra, sits inside MC noise | **RESOLVED (spec)** | §3 is now moments → genkd → L_id at the centre → CRN truth, with tol max(0.01, 3·se), batch-means se, and a statement of what a failure means. `set(t, 0)` gives η = max(1.05τ, 1e-8), matching "population mode". Runner not written, so not code-verified. `decide_v4_1.pop_tol` and its tests are present. |
| **B-3** C1 by construction, tightness and misspecification inconsequential | **PARTIAL** | C2 gate, FULL_LOOSE_CERT, C1_misspec and the n-curves are present in code and spec. But the C1 cell gate includes the dm_control cells, including R-NL, which is a misspecified-loading cell with MLP μ-error. That contradicts the stated reason for not gating on misspecification (N-4). |
| S-1 novelty framing | RESOLVED | §1 lists the classical parts and the precedents, and G3 is demoted. See §2: contribution 2 must now be worded more narrowly. |
| S-2 baselines | RESOLVED (spec) | The arms table has SR as the H_G1 comparator, q=1, both EC arms mandatory-reported, the oracle in the main table, and a tuning-budget column. The SR *definition* in the power-check code differs (N-1). |
| S-3 leakage / clustering | RESOLVED (spec) | Two-way pigeonhole bootstrap, LOLO, the A4 diagnostic, and fold-level filters. The script's training-only filters are correct: test environments are dropped first, and m, μ, sd and N_rep use training data only. |
| S-4 real-data wording, cold start | RESOLVED | Factual-only restriction in §1, cold-start secondary, misspecification stated. |
| S-5 a.s. bound | RESOLVED (spec) | Deterministic hi in dm_control (μ clipped to the workspace disc, B = 2R_ws). Elsewhere "valid conditional on ‖ρ‖ ≤ B", with exceedances counted as failures. Claim strings carry `CERT_ASSUMPTIONS`. |
| S-6 Holm vs gatekeeping | RESOLVED | `gatekeep()` is correct (Holm on {G1, G2}; G3 at 0.05 only after both reject). Edge tests pass. |
| S-7 pop tolerance | RESOLVED | `pop_tol`, tested. |
| S-8 dm_control framing | RESOLVED (spec) | Renamed, R-NL cell, D_NL criterion, μ-error treatment. Interacts with N-4. |
| S-9 arm switching | RESOLVED | Headline per claim type fixed. Note the real-data headline arm is not the one that carries the identification claim (§2). |
| S-10 venue | RESOLVED | `VENUE` is mechanical and tested for the label → venue map. |
| S-11 compute | **PARTIAL** | G2F is measured (the SDP timings reproduce from the JSON; the per-pair 26 ms, per-fold 650 s and 33 CPU-h arithmetic checks). W1 with rff6 / poly4 (n up to 14, r up to 28), I3 and the dm_control MLP pipeline are not measured. The cost rule covers the risk. Acceptable, but say "G2F measured, rest estimated". |
| S-12 criteria without consequence | RESOLVED | `test_every_criterion_consequential` passes (26 booleans). |
| S-13 slope window | RESOLVED, new defect | Code matches the spec. The 320k tolerance clause is calibrated at the noise floor (N-6). |
| M-1…M-10 | RESOLVED | M-5 verified in the tests (slope ±0.25 edge, 24-fold error, N1_acc/N4 edges, NaN p-values, missing keys). M-6 seeds 5100 / 5200+ / 5300+ / 5900 do not clash. M-1 and M-7 are plan items (refs.bib and the README check are not done and are correctly marked as publication-blocking only). |
| A-1 | RESOLVED | Ordered-pair sum. The poly2 example (X_11 = 2E, X_02 = X_20 = −E) is consistent with `c[l, j, k]` in the code and with T0(g). |
| A-2 zc | **PARTIAL** | Code implements the joint-Frobenius min-norm projection as specified. **No test touches `zc`** (grep: none in `test_genkd.py`), although zc is a comparator in N1_acc, N4_acc and D3 (N-7). |
| A-3…A-11 | RESOLVED (spec) | Script matches A-3 and A-10 (LH195 → +1, missing → −1, ≥ 3 training environments). A-4, A-5, A-11 are spec only. |
| A-12 | RESOLVED | N enters l = 0 with weight 1; `_resid` and `_dual_obj` are consistent. |
| Review §1 (G1.3, G2.3, G2.6, G4, T0 tol) | RESOLVED | All adopted. T0 tolerances are 1e-4 for the extremiser tests and tight for the exact-algebra ones. |
| Review §6 µs claim | RESOLVED (not re-measured) | Measurement is reported. The smoke test still reports per-episode time. |

**Process point.** The "freeze" commits only the spec, genkd, the tests, decide, and the pre-freeze script. All runners (W1, W3, dm_control, G2F pair
sampling, oracle, HH, EC, bootstraps, `merge_v4_1.py`) are still to be written, "about 3 days". That is acceptable only if the runners are
committed and hashed before step 1 and the freeze text says so (N-9).

---

## 2. The two theory corrections

### 2a. "Unknown noise: identified-risk set is trivial or empty": **correct, and not over-generalised**

I re-derived the kernel pieces.

- **Common null direction.** Since φ_0 ≡ 1, (X, Z) = (−E_00 ⊗ Z, Z) ∈ ker D for every symmetric Z. Then V X Uᵀ = −v_0 u_0 Z = −Z, so the identified-risk
  condition 2⟨L, V X Uᵀ⟩ = −tr Z gives ⟨sym L, Z⟩ = tr Z / 2 for all Z. Hence **sym L = I/2 for every L ∈ 𝓛_id**, for any N_lb. Correct.
- **A1, basis (1, m).** The remaining kernel elements are the τ-odd ones, X_01 = K, X_10 = −K with K skew. The condition becomes
  2⟨L, K⟩(m_a − m_a′) = 0. So skew L = 0 whenever m_a ≠ m_a′, and 𝓛_id = {I/2}. This is **not special to d = 2**: it holds for every d, since all skew K are
  in the kernel. The restriction "d = 2" in G2(3b) can be dropped.
- **Binary code and poly2.** Empty on cross-code pairs and on a ≠ a′ respectively. T0(i) tests both and passes.

The G2F output agrees: `lid_un_empty.primary = 0`, `secondary = 66` of 1 000.

An observation that matters for the design. Only 6.6 % of within-environment pairs are cross-tester, against about 29 % for random pairs. So s carries
little within-environment information, and the secondary (1, m, s) arm will be close to the primary.

**Consequence for what the paper can claim.**
- The identified-risk rule is a *known-noise (A2) object* for any basis satisfying A1. Under unknown noise 𝓛_id collapses to the rule that averages reuse
  and blind, or is empty.
- "Identification ⇒ SDP bound ⇒ certificate" survives only through the minimax rule, whose risk is *bounded*, not identified. The contribution list must
  say this. Contribution 2 should read "identified-risk subspace and rule under known noise; under unknown noise it is trivial or empty, and the minimax
  rule is the feature-using rule".
- Real-data results come from PI-UN. The simulator results (known noise) and the real-data result therefore use different rules. The headline-per-claim
  table already fixes this. The abstract must not blur it.
- The unknown-noise null space assumes N is the same for every action. Heteroskedastic noise (early vs late hybrids) breaks the l = 0 localisation and
  would reduce the kernel. State this as an assumption of the null-space claim; it is an unverified modelling assumption on G2F.

### 2b. "q = 1 unknown-noise minimax = I/2": **right only conditionally**

I ran genkd with q = 1, unknown noise, M = 1 on the diagonal, η = 0:

| N_lb (scalar × I) | minimax L (× I) |
|---|---|
| 0, 0.3 | 0.5 |
| 0.6 | 0.4 |
| 0.8 | 0.2 |

The scalar derivation: the risk is tr(G(I − 2 sym L)) + tr(L M Lᵀ) with 0 ⪯ G ⪯ M − N_lb. The minimax is I/2 only when N_lb ⪯ M/2 (roughly; with η > 0 the
condition is looser). Otherwise it shrinks, to about 1 − N_lb/M in the scalar case. T0(d) uses N_lb = 0 only, so the code is consistent with the narrow claim.
The text in §0.2(a) ("the minimax rule is I/2") and the arms table ("PI-UN q = 1 = I/2") are stated unconditionally. On G2F the condition holds: M̂_00 = 0.937,
0.941 against 2N_rep = 0.64, 0.23, and the output is exactly 0.5 · I. So no criterion changes. But the paper must state the condition, and T0(d) should add
one case with N_lb = 0.6 M to pin the general formula.

### 2c. A consequence the author has not drawn

In the power check, PI-UN (1, m) and the q = 1 rule I/2 differ by about 2 share points at the centre (31.5 vs 29.6 in the unknown-noise set; 60.9 vs 58.6
in the A2 set). So **most of "PI-UN beats shrunk reuse" would be the effect of I/2 vs SR (heavier vs lighter shrinkage), not of the features.**
G_primary does not test the feature contribution. A referee who reads the q = 1 arm will say so. See N-5.

---

## 3. Should the primary change? **Keep PI-UN (basis (1, m)); keep KN L_id as the pre-registered secondary.**

**Reasons to keep it.**

1. **The check did not trigger the pre-declared redesign.** The rule was fixed before the output was read. The file timestamp is 14:24:32 against a JSON
   write at 14:24:47 and a 24.8 s run; I can only confirm the ordering, not that the file was unedited. The redesign order is (i) KN L_id, then
   (ii) drop the G2F gate. Switching to KN now, with condition (i) not met, is exactly the forking path the freeze exists to prevent.
2. **KN L_id as primary would be a claim under a probably-false assumption.**
   - A2 says unshared variance = replicate noise, i.e. no hybrid-specific GxE beyond the basis. That is implausible for G2F.
   - The SR comparator also assumes A2 (L_sr uses N_rep as the whole noise). So H_G1 is in effect a test of "unshared variance ≫ replicate noise". If that
     holds, SR is mis-specified (it over-trusts ρ_a) and PI-UN should win. If A2 is about right, SR is near-optimal and PI-UN pays the premium
     (A2-set gain −14.1…3.4, centre −3.8).
   - KN L_id can only win cleanly in the A2 regime, which the data argue against (next point).
3. **Weak outside evidence for the favourable regime.** The void W2 run's *reuse* shares (19.8-49.0) do not depend on the unidentified pin, so they are
   not void as a measurement of the reuse share. The model-based A2-set reuse share is centre 55.1, minimum 35.5. Observed values below that floor are
   mildly inconsistent with A2 and consistent with more unshared variance. This is a different sample (random 70/30 splits) and a loose comparison. But it
   means the author's "the void shares do not decide between the regimes" is a little too cautious. It also shows that G2F is not virgin (below).
4. **The check does not support changing the primary toward anything else.** Over the unknown-noise set, PI-UN is the best of the candidate rules at the
   centre and has the narrowest negative tail against SR (−14.1 vs −4.6 for KN L_id, whose set range is wider on the other side).

**Caveats.**
- **The data are not virgin.** The W2 void run scored reuse / L_sym / oracle shares against *test* outcomes on random splits of all environments (§0.1).
  The v4.1 power check touched second moments of 173 of 217 environments, each of which is a test environment in another fold. Nothing here makes a change
  of primary illegitimate. But "only training data were seen" is true of v4.1 only. Add one sentence to §0.3 saying that every G2F environment has already
  contributed to a model-based pre-freeze look.
- **P(G_primary) is probably near a coin flip or lower.**
  - A2-ish truth fails H_G1.
  - The count criterion "≥ 20 of 25 folds" is a second hurdle. The 25 folds are 5 repetitions of the same ≈ 43-environment folds. A mean gain of about 2 share
    points with fold-to-fold noise of a few points makes 20/25 the binding constraint, and the power check says nothing about it.
  - The label table then sends NARROW and THEORY_NOTE away from S&C. The author should decide knowingly that a S&C submission has maybe a 40-50 % chance
    of ever being "FULL".
- **If the author wants a robust-vs-efficient claim**, a non-inferiority H_G1 (margin fixed now, justified by the estimand "robust rule, not an A2-efficient
  one") is defensible. But making it the gate *now*, after the power check showed superiority may fail, is a visible goalpost move, and it must be disclosed as
  such. My recommendation: **do not move the gate. Add non-inferiority to SR with a stated margin as a claim-only secondary**, so the robustness story
  can be told without a label effect. If the author nonetheless prefers to change the gate, it must be written into §0 and §11 as a post-power-check
  design change.
- **What should change is the check, not the primary** (N-1 to N-3).

---

## 4. New problems in v4.1

### SERIOUS

**N-1. The power check's "shrunk reuse" is not the pre-registered SR, and the centre is not a plug-in estimate.**
- §4.1 defines SR as L_sr = Γ̂_00 (Γ̂_00 + N_rep)⁻¹ with Γ̂_00 = PSD-clip(m̂_0 − N_rep). The script uses `M_kn0.centre()`, the max-min-eigenvalue point of the
  S_η ball with η = η_n = 0.317.
- I recomputed both from the same training data:

  | | G_00 | L_sr |
  |---|---|---|
  | PSD-clip | [[0.617, 0.152], [0.152, 0.828]] | [[0.649, 0.062], [0.028, 0.875]] |
  | script (centre) | [[0.866, 0.021], [0.021, 0.896]] | [[0.730, 0.012], [0.008, 0.888]] |

  The centre drifts by up to η_n = 0.32 in Frobenius norm, which is 30 % of the entries. It removes the cross-trait covariance and inflates the diagonal.
- So every "gain vs SR" in §0.2(b) (centre 17.1, −3.8, 10.0, 5.7, 12.4) refers to a comparator that H_G1 will not use. It is also inflated toward reuse.
  The published ranges are less affected, because they are extremes over S.
- *Fix:* recompute the check with SR exactly as §4.1 defines it, and report values at the plug-in point (see N-2). Freeze the corrected script. The
  current `g2f_prefreeze.py` is committed as the record of the power check, so it must either be corrected or labelled "superseded; see …".

**N-2. The pre-declared rule cannot fail, and the check does not address the criteria that will actually decide G_primary.**
- UNWINNABLE iff max over S of {share < 5, gain over SR < 2, gain over blind ≤ 0}. S is a ball of radius η_n = 0.52 (τ is only 0.026), so it contains
  points of every kind. The max gain over SR is **95.9** against the threshold of 2. Even in the A2 set the max is 3.4 against 2 (a pass by 1.4 points at
  the extreme point). A check that returns "winnable" for any basically non-degenerate problem is not the B-1 power check; the review asked for something
  that "cannot pass" to be detected.
- "WEAK iff the centre fails" does not help, because the centre is not an estimate (N-1).
- Nothing evaluates fold-to-fold variability against the 20/25 count, or the clustered bootstrap.
- *Fix (training data only):*
  - evaluate gains at plug-in points: (a) A2 (N = N_rep); (b) N from the training-only oracle fit (free-Γ LS on cross-hybrid pairs of the fold-0
    training environments, PSD-projected), which gives a data-based location of the truth inside S;
  - get fold variability by resampling the training environments (location × year pigeonhole) of the model-based gain;
  - report the implied probability of "≥ 20/25 and mean ≥ 2 and p ≤ 0.025", clearly labelled model-based;
  - state **before reading** that this check is informational. It does not alter the primary. Commit the rule first this time (a commit hash is a
    stronger timestamp than an mtime).

**N-3. The centre of S_η is used by KN L_id and zc, and with η = max(1.05τ, η_n) it is far from the estimate on G2F.**
- In the power check τ = 0.026 for the primary model while η = η_n = 0.516, a factor of 20. The max-min-eigenvalue point maximises the interior margin,
  which pulls it away from t̂ toward Γ ≻ 0 and away from correlations. In G2F-sized samples, KN L_id (secondary G_KN), zc (reported) and the "identified
  risk" are therefore evaluated at a point that is only "somewhere in the 95 % set".
- This was harmless in W1 (small η_n at n ≥ 20 000) and in T0 (η = 0). On G2F it is not.
- *Fix:* define the centre in a ball of radius η_c = max(1.05τ, ε) around t̂ (the "τ-centre"), or the minimum-distance point of the PSD cone. Keep η_n only for
  PI-UN's minimax, the intervals and the certificates. Add this to §2.1 item 4 and to T0 (the exact-moments case remains unchanged).

**N-4. C1 gates on cells that are outside the theorem's assumptions, contradicting B-3's own reasoning.**
- §5: C1 requires every cell (all seeds × rules) ≥ 0.90, and the 13 cells = 8 GROT + 5 dm_control (see `bet_per_cell` and the example summary). The dm cells
  include R-NL (loading strongly nonlinear in x, basis lin/linx/quad chosen by CV) and all have an MLP μ-error that, by the prereg's own words, "violates
  E[b | H] = 0".
- If R-NL undercovers, FULL becomes FULL_NO_FS_CERT. That is "a gate that tests the assumption, not the code", which is why C1_misspec was made claim-only.
- C2 (tightness) is likewise measured on cells whose coverage is not guaranteed.
- *Fix:* C1's cell gate over GROT + synthetic in-model only. Report dm_control coverage as `C1_dm` (claim). Define C2 as "median ratio ≤ 2 *and* dm
  coverage ≥ 0.90 at n_C = 4 000". Exclude R-NL from the C1 cell minimum, or move it to C1_misspec. Update `criteria()` and the tests.

**N-5. G_primary does not test that the features matter.** See 2c. The unknown-noise PI-UN with basis (1, m) is within about 2 share points of I/2.
- *Fix:* add a claim-only secondary G_FEAT: PI-UN (1, m) beats PI-UN q = 1 in ≥ 20/25 folds with the same two-way bootstrap p ≤ 0.05. Wire it into
  `decide_v4_1` (one boolean, one claim, one exclusion) and the full enumeration (27 booleans, so about 2^27 ≈ 10 min). The abstract may only say "features
  help" if it passes. Otherwise it says "the benefit is from calibrated shrinkage".

### MINOR

**N-6. N1_noise_not_bias, the 320k clause.** With 3.8 % error at 20k and slope −0.5, the expected error at 320k is about 0.95 %. The tolerance max(0.01, 3·se) is
right at the noise floor, so a "noise-only" world passes about half the time. `se_320k` is not defined. The population-check se is not the right
quantity, since the finite-n error is estimation noise. Define se_320k as the seed-bootstrap se of the 320k error, or take the tolerance as
max(0.01, 3·se) with the finite-n se. Claim-only.

**N-7. `zc` untested.** Add a T0 case: under A1 and A2, `zc` equals `pid`'s zero-skew completion (the changelog says "under A1/A2 this is the old Π_+
completion", which is asserted and not tested).

**N-8. `_solve` accepts `optimal_inaccurate` silently.** T0 itself emits "Solution may be inaccurate" for (b), (e), (h). Count inaccurate statuses and
report them (as with the SCS fallback), and fail a pair when the dual-gap check exceeds a tolerance.

**N-9. Process.**
- Commit and hash all runners before step 1, not just genkd/decide.
- Run the G2F pipeline once on a label-permuted copy (hybrid labels shuffled within environment, or the outcomes of each environment shuffled across
  environments), outcomes unread, to check the bootstrap's size. This is a technical check, not a result.
- Commit the next power-check rule file before running anything.

**N-10. I3_adopt.** It is "as in v4" in the text, but v4.1 never restates it. The code has C_I3_GAIN = 0.20 and the C1-style cell checks. Restate it.

**N-11. G2(3b) wording.** Drop "d = 2" (see 2a). Add the q = 1 minimax condition N_lb ⪯ M/2 (see 2b) and the "N independent of a" assumption.

**N-12. Power-check denominator.** `analyse` takes the target's noise as N/n_b including the unknown part, as if hybrid-specific GxE were averaged by plot
replicates. It is not (the same environment effect is shared by all plots of a′). This does not change signs of gains, but it makes absolute share
levels a little different from what the observed shares will be. State it.

**N-13. Weights for A1-failing bases.** `w_l` = 1 for square / ½ otherwise depends on the greedy selection order (e.g. poly2: h = a² is selected as
the product (0, 2), weight ½, not (1, 1)). This only rescales the η-ball geometry (and η_n is computed in the same geometry). Say so, so a reader does not
treat the weights as canonical.

### Compute
Re-derived and consistent with the JSON (26 ms × 21 700 pairs ≈ 565 s, plus 90 s ≈ 650 s per fold; 33.3 CPU-h; 8.5 h nominal on 4 cores). Per-pair
timings came from one thread on 10 environments; four concurrent processes will add some contention. The ×2 / ×4 columns cover it. No new compute risk
beyond the unmeasured W1 high-q and I3 cases (S-11).

### Leakage in the power check
No test-environment outcome enters. The script drops the test environments before the standardisation, the hybrid filter and every second moment.
Disclosed limitation: those second moments come from environments that are test environments in other folds. They are pooled second moments, so I
consider the leakage into the design low. It is not zero, and the paper's pre-registration section should say what was seen, as §0.2 already does.

### Ambiguities an implementer would still have to guess
- `se_320k` (N-6).
- Whether the centre uses η or τ (N-3).
- Whether the oracle's FA/BLUP PSD-projection uses the eigenvalue clip on the full 4 × 4 Γ or per block (the text says "eigenvalue clip"; this is
  probably the full matrix).
- The bootstrap multiplicity rule for environments that appear in neither a sampled location nor year (zero weight). Natural, but unstated.
- How hybrids with multiple plots in a test environment are used as a "one plot of a" factual observation (first plot? all plots averaged over the
  pair?). This changes N in M(a), so it should be one sentence.

---

## 5. Summary and verdict

**Verdict: ANOTHER ROUND (short; no new run and no new outcome is needed).**

v4.1 is a real improvement. The primary basis now satisfies A1, SR is a comparator, the HOLD gate tests identification against CRN truth, C2 now gates a
label, the decision logic is mechanical and now fully enumerated, and the author found and disclosed two theory errors. Both theory corrections are right
at their core: sym L = I/2 on 𝓛_id under unknown noise, so 𝓛_id is {I/2} or empty. The paper's identified-risk rule is therefore a known-noise object, and
only the minimax rule uses the features under unknown noise. The minimax = I/2 claim for q = 1 holds only when N_lb ⪯ M/2.

What is not yet solid is the power check that justifies "winnable". It uses a comparator that differs from the pre-registered one (N-1), a rule that
cannot fail (N-2), and an arbitrary centre (N-3). The certificate gate includes misspecified cells (N-4), and G_primary can be passed without the
features mattering (N-5).

**PI-UN should remain primary, and KN L_id the secondary.** Switching after a vacuous check would be a visible forking path, and KN rests on an A2
assumption that the SR comparator shares and that the void reuse shares argue against. The probability of passing G_primary is plausibly 40-50 % at best.
Add non-inferiority to SR as a claim-only secondary if a robustness claim is wanted. After fixing N-1 to N-5 (plus the minor items), a freeze is
reasonable.
