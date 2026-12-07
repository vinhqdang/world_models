# Referee report and fact-check: `paper_ml/main.tex` (Machine Learning, Springer)

Reviewer role: demanding referee and fact-checker. Files read: `main.tex` (all 708 lines), `supplementary.tex`, `refs.bib`, `refs_check.md`, `make_figs.py`, `make_tables.py`, `tables/*.tex`, `figs/*.pdf` (viewed), `cover_letter.txt`, `submission_metadata.md`; ground truth `internal/THEORY_v2.md`, `internal/REVIEW_theory_v2.md`, `internal/PREREG_v3.md`, `results/paper/PI.md`, `PI.json`, `PI3.md`, `PI3.json`. No manuscript file was edited. To test reproducibility I re-ran `make_tables.py` on a scratch copy: all 19 table files are byte-identical to the shipped ones. I also compiled a scratch copy of `main.tex`: no undefined references, but see M2 and S22.

Line numbers refer to `main.tex` unless a file is named.

## Verdict

The mathematics is faithful to THEORY_v2 with a handful of transcription losses (listed in section 1). The numbers are accurate. I traced 70+ numbers and found no wrong value, only presentation mismatches. The paper is honest about most failures. The weak points are framing, not arithmetic:

1. The headline certificate claim rests on a criterion adopted after the strict criterion failed.
2. The recommended rule is not the rule the theorems describe, and the symmetric rule `L_sym` is the honest hero of the experiments but is almost invisible.
3. Several statements in the basis section and in the theory text are unsupported or self-contradictory.

All five blocking items are fixable in text, with no new experiments. If they are fixed, I would expect a major-revision-level reception at Machine Learning. If they are not fixed, the "recommended rule" and "certified" claims invite a rejection.

Counts: **5 blocking, 24 should-fix, 21 minor.**

---

## 1. BLOCKING

### B1. The certificate headline is stated on a post-hoc, lenient criterion and generalised beyond its support (abstract line 60; intro line 88; Section 8.4, lines 538-560; `tables/tab_cert.tex`)

Facts from PI3 and the tables:
- The strict criterion (bound at least measured risk) failed in round 1 (S9: 77/124 = 0.621). The "noise-aware" criterion was then made primary in PREREG_v3 §1, after that result was known. Line 538 says "fixed as primary in the second specification" but not that this followed the strict failure.
- A noise-aware triple counts as covered if measured exceeds bound by up to 1.645 standard errors of the measured risk. This inflates the bound by `1.645 se_meas`, so the "0.92 to 0.97" figures are coverage of a bound that is looser than the nominal 95% bound. In bins with 1 parent the strict rule is used.
- Strict coverage on the same units is much lower, and the abstract and intro omit it. In PI3 H1 (F1+F3), the minimax rule has strict coverage 0.855 on round-1 cells, 0.792 on fresh cells and 0.897 on earlier cells. The regret rule has 0.944, 0.925 and 0.911.
- The abstract's "0.92 to 0.97" pools over 8 + 11 cells. Per-cell noise-aware values are 0.83 to 1.00 (`tab_covcells.tex`). Minimum cells include Hand-3-drivers 0.83, Cup rotation+offset 0.83, Hand-GR fresh regret 0.88 and Cup-GRO-w fresh minimax 0.89.
- Intro line 88 states "bounds are about 1.3 times the measured risk" for "real cells". That holds only for the gain-rotation cells (regret rule 1.327 first round, 1.312 fresh). On the earlier cells (PI3.json `H1`, "G3 units", F1) the median bound-to-risk ratio is **3.56 for the regret rule and 1.58 for the minimax rule**. The 0.92 coverage on those cells (line 553, V3) is therefore obtained with bounds 3.6 times the risk.
- "Reuse is certified worse in 20 of 20 cases" (line 88, line 555) refers to 2 distinct no-offset cells, each with a replicate, times 5 seeds (not independent). The text says "the four no-offset cells" (line 555), which is misleading. The test is also nearly trivial: reuse scores -89 to -110 against about +50.
- Reweighting efficiency on real cells is worse than disclosed in the main text. PI3: fold-C `n_eff/n` has median 0.125, 10% quantile 0.032 and minimum 0.005. Median maximum weight is 20.9, against a clip of 20 (the clip is binding). Line 557 reports only the synthetic 0.29 and says heavy tails are "plausible" but untested. The real-cell value is in supplementary S3 only.
- The V7 explanation is incomplete. The minimax bound under-covers (0.92 to 0.93) even against the factual-law target without any shift (PI3 V7 table, column "unweighted vs factual target"; G6 also 0.904 to 0.958). This points to the delta-method standard error, not to weights.

Fix:
- (i) Abstract: replace by "noise-aware coverage 0.92 to 0.97 (strict coverage 0.79 to 0.94; the noise-aware rule, which allows 1.645 standard errors of the measured risk, was adopted after strict coverage failed)".
- (ii) Intro line 88: state "bounds are about 1.3 times the measured risk on the gain-rotation cells and 1.6 to 3.6 times on the earlier cells".
- (iii) Line 555: write "two no-offset cells, each with a fresh replicate, five seeds".
- (iv) Move the `n_eff/n` real-cell numbers into line 557 and say the clip binds.
- (v) Add the unweighted-versus-factual under-coverage to the V7 discussion.

### B2. "Which rule to use" is not coherent as written, and the implemented rules are not the rules of the theorems (lines 81, 431, 534, 563; Algorithm 1; Table `tab:fresh`; `tab_earlier_main.tex`)

Editor point 1 asks for the identified set to be used to choose a rule. The theory does this, but the experiments blur it.

(a) The regret rule actually run is not the Theorem-regret rule over the relaxed set. Algorithm line 431 takes `K_s` and `M` from `T_c`, the nearest completable matrix. Only the skew interval `[δ-, δ+]` comes from the relaxed set `Ŝ_η`. THEORY §7 Remark (ii) says line 7 "is exact for the fibre at `T_c` when η→0 and is a defined rule otherwise". The manuscript omits this caveat. Theorem plug-in (lines 439-448) covers only the minimax SDP (7.1), so the headline rule has no stated plug-in guarantee.

(b) The "minimax rule" run is the SDP over the relaxed set `S_η`, in which `K_s` and `M` also move. Theorem minimax(2)-(3) (projection formula, `L° = L_sym` when `D* ∈ D`) holds on the exact set `S` only. Evidence: PI.md G5, GROT_E2o. The estimated sets contain 0 in every seed (S6), so `D* ∈ D`. Theorem `minimax`(3) would then give `L° = L_sym`. Yet the run minimax rule scores 37.75 and `L_sym` 49.74, while the exploratory small-η minimax equals `L_sym` (49.74). The comparison "regret beats minimax by 4 to 13 points" (lines 88, 534) therefore compares a rule that spends the relaxation on `(K_s, M, D)` with one that spends it on `D` only. It is an artefact of implementation, not a property of the two criteria. The abstract's "explicit projection" is likewise a population statement.

(c) The symmetric rule `L_sym` is the practical winner but is nearly invisible.
- On the gain-rotation cells the regret rule is within 0.13 to 1.13 (round 1) and 0.21 to 0.94 (fresh) of `L_sym` (line 530, which is honest about it).
- On several earlier cells the regret rule is less stable than `L_sym`. PI.json G3, seed minima (`L_sym` / regret): Cup rotation-only 94.8 / **-41.0**; Hand-3-drivers 71.5 / 56.4; Hand gain amplitude 0.8 71.1 / 66.6. (On other cells the regret rule is better: Cup-3-drivers 79.5 against 73.3, Cup rotation+offset 87.0 against 77.0 in the mean.)
- `L_sym` is absent from the main Tables `tab:fresh` and `tab:earlier` (it appears only in supplementary S6, S8). The Discussion says the data "do not show that the centre of the set is a better choice than the symmetric completion" (line 610), but the abstract, intro and Section 8.3 headline do not.

(d) Line 534: "The conservatism is therefore a property of the statistical relaxation" is a conclusion drawn from an arm that was explicitly not pre-specified. PREREG_v3 §3 says "No eta retuning is done in this round" and "Minimax rule: reported as the conservative rule". Then: "We recommend the minimax rule when a worst-case guarantee is required, and the regret rule when a small, stable deviation ... is the goal." The pre-specified evidence against both halves is not weighed:
- The minimax rule failed S2 (one cell), S3 (two cells), S9 and V7.
- The regret rule collapses on earlier cells (line 571), so "stable" is true only on the gain-rotation cells.
- No experiment tests a guarantee delivered by the minimax rule. The only worst-case evidence is the certificate, which under-covers in shift.

Fix:
- State in Algorithm 1 and in Section 8.1 that regret mode is a plug-in centre at `T_c`, exact only as η→0, and add a sentence on its guarantee (or say none is claimed).
- Say that the run "minimax rule" is the relaxed-set SDP and that Theorem 4 applies only at η=0.
- Add `L_sym` as a column to `tab:fresh` and `tab:earlier`, and state in the abstract and intro that the symmetric rule `L_sym` (identified risk, deterministic) matches the regret rule on the gain-rotation cells and is the safer rule on the earlier cells.
- Re-word the recommendation as follows. Use `L_sym` as the default. Use the regret rule only when the set is small, as on the gain-rotation cells. Use the minimax rule when the guarantee over the full relaxed set matters, noting that its certificate under-covers under shift.
- Mark the line-534 sentence as a hypothesis from an exploratory arm.

### B3. The basis section (the answer to editor point 2) contains unsupported or incorrect statements (lines 387-391, 405, 579, 584-587; `supplementary.tex` S4 table)

1. **Proposition `falsify`** claims "at level at most δ". It has no proof, and THEORY §6 says "no sampling distribution computed". Two tests are combined, so by the union bound the level is at most 2δ. The test actually used (Section 8.7 and Table `tab:g4a`) is a 2-fold cross-validated paired t statistic against the union of products, a different statistic with no stated size. Two other statistics were tried first, and one rejected nearly everything. The statement is a procedure, not a proposition.
2. **Breakdown logic (line 405):** "The conclusion that transport beats reuse then survives every misspecification below ε*." This does not follow. `ε*` is where the inflated minimax bound `B_ε` reaches the unperturbed identified reuse risk. Under misfit, the reuse risk also moves: (6.1) with `L = I` allows `√R_reuse` to be lower by `2ε`. The right comparison is `√B_ε(L°) ≤ √R_reuse − 2ε`. Using the tabulated curves in `PI.md` G4, I get breakdown values about 10% smaller than reported (≈0.023 against 0.0256 on the first cell and ≈0.0049 against 0.0054 on the second). The numerical effect is small but the logic is wrong. Note also that `B_reuse(0)` = 4.48 exceeds the "identified reuse risk" 3.96 in the same table, because of the relaxation. This should be explained.
3. **Dangling reference (line 579):** "The practical use is the one stated in Proposition `falsify`: the smallest non-rejected basis gives the point estimate and the union gives the bounds." The proposition (lines 387-391) does not state this. It was dropped from THEORY Prop 10, which has the sentence "Among non-rejected nested candidates the smallest is chosen for the point estimate and the union for the bounds".
4. **Union with nested bases is vacuous.** Line 579 reports union score 14.7 against 92.6, and 61.4 against 81.4. The recommended use ("union gives the bounds") is therefore vacuous when nested larger bases are kept. The paper should say that the union only yields useful bounds when the candidates have comparable complexity, and that the experiment contradicts the THEORY §9.5 expectation "the union reduces to (1,x) on hand_affine100".
5. **Falsification and sensitivity (Section 8.7) use privileged exact means and one bin.** This is stated (line 575), but the Discussion (line 612) and the abstract then rely on them ("sensitivity curves show the guarantee is fragile"). The abstract's "tests of fit and sensitivity curves" should say "illustrated on two cells with exact means".

Fix: demote Proposition `falsify` to a "Procedure" with the actual statistic, or add the proof with the test's size. Correct the breakdown definition (compare against the lower bound of reuse) and recompute `ε*`. Restore the dropped sentence in Prop 14, or rewrite line 579. Qualify the union statement.

### B4. Theory-text defects a referee will catch (lines 118, 339, 363, 701)

1. **Line 339** asserts "The condition `K_s = M` and `0 ∈ D` holds for the separate-channel worlds of Balestriero et al., for which they prove reuse minimax. We did not check their definition against it, and mention it only as a possible link." The paper asserts a fact and admits it is unchecked in the same paragraph. THEORY §2.3 says to add this "after checking it against their definition". Either check and prove it as a corollary (a real selling point), or delete the first sentence.
2. **Line 118:** "Without a basis our set reduces to the Cauchy-Schwarz interval, which is coarser than Fréchet-Hoeffding unless the marginals are Gaussian." This comes from the old paper's "Prop. gauge". It is not proved here, and THEORY's Thm 1(3) (gauge form) is silently dropped from the manuscript's Theorem 1. For `d = 1` the interval is `[-|g'||g|, |g'||g|]` by Theorem 12's argument. For `d ≥ 2` the set is a convex hull of rotated products, not an interval. Either state it as "for `d = 1`, by Theorem 12" or cite where it is proved.
3. **Appendix B (line 701):** "Lemma 2(3) applies with M fixed." Lemma 2 (`lem:p1`) has only parts (1) and (2). The part (3) of THEORY Lemma P1 (the Schur-complement SDP for linearly varying `(c, K, M)`) was dropped in transcription. The unknown-noise result and the experimental `pi_minimax_N` arm depend on it. Restore Lemma P1(3) with its two-line proof.
4. **Line 363:** "The regret rule is the one choice that bounds this worst case." Overclaim: any `D' ∈ D` has regret at most `diam_M²` (Theorem 5(5)), and `L_sym` is one of them when `D* ∈ D`. Say "the choice that minimises it".

### B5. Disclosure of pre-specified failures is incomplete in the main text, and "pre-registered" overstates the process

**Coverage of the failures you named.**

| criterion | in main text | in supplement |
|---|---|---|
| S2 | yes (534, Table `verdicts-short`) | S1 table |
| S3 | yes (604, table) | yes |
| S4 | yes, plainly (528) | yes |
| S7 | yes (556, table) | yes |
| S9 | yes (552, table) | yes |
| V1 | yes (556) | yes |
| V4 | yes (554) | yes |
| V7 | yes (557) | yes |
| G6 | in text only (505) | S3 table |
| G3 | partial: seed-sd 7/11 (571) | S3 table: coverage 0.795, seed sd, upstream within 1.5 |

**Gaps.**
- Table `verdicts-short` and the count sentence at line 604 cover S1-S9 and V1-V7 only (4/9 and 4/7). The G-series verdicts are missing from the summary. From Supplementary Table S3, 6 of 8 non-S/V items failed or partly failed (misalignment-world oracle gap, G6 known and unknown, earlier-cell coverage, upstream cells, seed sd). Add one row and one count.
- Supplementary S3 itself omits PI.md items that failed:
  - the G1 criterion "every linear arm inside its interval" (0.84 in `misalign_only`; main text line 503 gives the number without calling it a miss);
  - the G2 expectations "sets narrow, relative width below 0.1" and "PI rules within 1 point of HH" (statistical-relaxation widths are 0.24 to 3.19; `pi_minimax` is 1 to 26 points below);
  - the G4 expectation "union reduces to `(1,x)`".
- Line 503: "At the statistical relaxation the minimax rule is below the oracle by 3.1 to 4.7 points in three worlds, **as expected** for a conservative rule". The pre-specified expectation was "within 0.3 of the oracle" (THEORY §9.2, supplement S3 row "not met"). It was not expected. Say "not as pre-specified; explained post hoc by the relaxation".
- Line 503 also compares a *scaled* `λ_min(T̂)` (-1.50, -1.20) with an *absolute* true value (-0.5). The report gives absolute -0.500 and -0.499 against true -0.500. Quote the absolute values.
- "Pre-registered" (abstract; line 589; subsection title; supplement S1) describes documents committed to the author's own repository, with commit hashes. That is time-stamped pre-specification, not registration with an independent registry. Use "pre-specified" throughout and say once, in Section 8.1, that the record is a git history of the author's repository.
- Selection of the confirmation hypothesis: V6 (regret beats restarts by at least 2) was formed after round 1 showed +4.2 to +9.25 against a band of [-3, +4]. The paper says so (line 528). Also state that V6's thresholds were set after seeing round-1 values and that the fresh cells re-use the same cell definitions, basis and pipeline.

---

## 2. SHOULD FIX

**Mathematics and statements**

S1. Undefined or clashing symbols:
- `R̄` and `V` in Theorem `plugin` (lines 442-446) are never defined. Only `R̄_n` is. Define `R̄(L) = max_S R(L;·)` and `V = min_L R̄(L)`. Also `V` is the query matrix (line 142), and `V̂` is the minimax value.
- `R̃`, `R̃_sig` in Proposition `misfit` are undefined (the true risk under misspecification).
- `φ` (product features) is undefined.
- `T_00` (line 701) is undefined.
- `Y` is both the outcome (line 132) and the dual certificate.
- `c` is the target variance (line 211), the mean-error coefficients (line 198) and the stability constant (line 274).
- `τ` is the partial transpose and the statistic `τ_stat` / `τ_b`.
- `q` is the basis size and the summation index (lines 139, 142).
- `S` is the target `S*`, the set `𝒮` and the blocks `S_jk`.
- `A1`-`A4` and "Assumption 1" are different things.
- `n` is both `qd` and the sample size.

S2. Lines 139-142: write `q = p+1` before the sum and use another index.

S3. Theorem `risk` and Theorem `minimax`: say once that `D` denotes both the skew-set element and, in `D = D_Γ(a',a)`, a function of `Γ`. The Table of notation lists `D` only as "skew part of the kernel".

S4. Theorem `set` (line 248): the Gaussian-sharpness sentence needs A1 and A2 and `ξ`, `ν` jointly Gaussian. State it.

S5. Proposition `stable` (c): the sentence "This happens for `q = d = 2`, rank two, with Ker isotropic for the τ-odd generator" should reference the construction (the referee's `check2.py` world) in the supplementary numerical-checks table or in an appendix. A "can" claim backed only by an unexposed numerical example is weak.

S6. Lemma `p2` proof (line 652): "such a prior exists by the duality between the radius and the variance of a measure on a compact set". Give one sentence or a citation (it is a standard minimax/Jung-type duality).

S7. Proposition `misfit`: the F2 allowance (line 470, `ε̂_b = -g + √(g²+r_b)`) converts a *lower bound* on moment misfit into a *lower bound* on `ε`. Inflating the bound by it is not a cover. Call it a heuristic. It had median zero effect, which supports dropping the claim "covers detectable misfit".

S8. Theorem `plugin`: the guarantees (2)-(3) are asymptotic in `η→0`, but the experiments use `η_n(0.05)` with `η/scale` 0.18 to 0.53 (PI.md G2, 1 bin; 0.6 to 3.2 relative set width). In this regime the stated bounds `2η‖Q_L‖/c` are vacuous. Say so after the theorem (line 450 touches this but not the vacuity).

S9. Line 303-306 (Theorem `dual`): "the infimum is attained if `S` contains a positive definite element" is correct; add that the *real cells* satisfy neither this nor Slater (line 443), so the dual is used for validity (weak duality) only.

S10. Table `tab:status`, line 108 and intro line 82 cite "Propositions `union`--`falsify`" for "falsification test and a sensitivity curve". Sensitivity is Proposition `misfit` (15). Cite `union`--`misfit`.

**Experiments, numbers, framing**

S11. Fresh data replicate the data, not the environment (line 612 admits this). The abstract's "on fresh data" and the intro's "fixed in advance" should say "on fresh replicates of the same four cells".

S12. Baseline strength. The "shipped predictor" is best-of-4 random restarts by fit loss, which the paper itself says does not discriminate within `S`. It is a random draw from the same bimodal distribution. Per-seed, it beats the regret rule by up to 12 points on some seeds (Hand-GR fresh seeds: 64.5, 59.8 and 58.7 against regret 51.5 to 52.2; PI3 V6 per-seed values). "Matches or beats the shipped predictor" (abstract) holds on the 5-seed mean only. Add the per-seed picture, or a stronger deterministic baseline (for example the minimum-norm lift or the zero completion).

S13. Real-cell intervals (intro item (i), "sharp risk interval") are barely used empirically on real cells. PI.md G5 P-cert: at `η_n` the median width-to-risk is 0.62 to 5.71 (regret rule 2.2 to 3.4, HH lift 2.6 to 5.7), and at the small exploratory η the measured risk lies inside the interval for only 0.00 to 0.87 of cases (reuse 0.00 to 0.03). Section 8.4 and the abstract do not report this. Report it, and explain the second finding (mean-predictor error not covered by the interval).

S14. Line 503: the "Four synthetic worlds" paragraph contains five distinct claims and no table in the body. Move to Table S14 and quote only three numbers. Also state that the rotation-world minimax gap (-36.1) is the oracle's skew coordinate, not a conservatism artefact.

S15. Line 523-525: percentages quoted to 0.01 on 5 seeds (for example "+10.51"). The paper writes one decimal; keep one decimal and add the sd.

S16. Section 8.3: "exceeds the mean single restart" is a comparison with the *mean of a bimodal distribution* whose bad mode the cell design makes likely (the privileged skew coordinate lies near one end of the interval). Say this in one sentence so readers do not read +10 as an average algorithmic gain.

S17. Line 564-571 (earlier cells): "We did not diagnose these failures" and "A plausible cause ... we did not test this". The diagnosis is cheap: compare the regret rule's `T_c` with `L_sym` on the failing seed (the collapse is in the centre, not the symmetric part, since `L_sym` is 94.8 on the same seed). Do it, or state that `L_sym` does not collapse on those seeds (PI.json G3).

S18. Section 8.4 headline Table `tab:cert` lacks the bound-to-risk ratio per group. Add a column (see B1).

S19. Section 8.5 (line 560): "Under the interpretation rule fixed in advance, neither reading is established." Good. But then line 604 and the abstract say the certificates "reach near-nominal coverage". Align.

S20. The S4 failure is a *success* (the regret rule beat the band), as the paper says (line 604). But S3 is not the same kind: the minimax rule missed by 0.8 and 10.7 points (19.2 against 20; 9.3 against 20), partly because the threshold was set from exact-mean, one-bin pilot values (45, 37). The text (604) says "below its threshold on two cells". Add the margins.

S21. `make_figs.py` Figure `fig_interval`: the curves are an analytic formula (`r_lsym − k l² + 2 k l δ` with `k = oracle − r_lsym`), not simulation. The caption says the curves follow from Theorem `risk`(3) and gives the three population values, which is accurate. Add explicitly "the curves are computed from the formula; only the open circles are measured". The restarts are plotted at an arbitrary x position (the caption says so).

S22. `main.tex:705`: `\bibliographystyle{sn-mathphys-num}` duplicates the class's own `\bibstyle` (BibTeX reports "Illegal, another \bibstyle command", 1 error). Remove the line.

S23. `refs.bib:71-78` (Pearl): no `address`; the compiled list prints "Cambridge University Press, ??? (2009)". Add `address = {Cambridge}`. Also `refs.bib:36` Swamy (no pages), `:237` Sturm (no volume or pages; `refs_check.md` says unconfirmed, so look the record up), `:156` Eldar 2005 (no DOI), `:217` Horodecki 1996 (no DOI), `:197` Jung (no issue number). Complete them.

S24. Repository statement (line 631): the linked repository contains `internal/` review memos and a commit history. Before submission, check that nothing there conflicts with the generative-AI declaration, tag the version as in the paper and archive it with a DOI.

---

## 3. MINOR

M1. Abstract (236 words, within 250) uses undefined terms: "transport share", "noise-aware coverage", "shipped predictor", "regret rule", "restart". A Springer abstract should be self-contained. Define or replace each.

M2. Hyperref warnings (bookmark level jumps) and `rsfs` font-size substitutions in the compile log. Cosmetic.

M3. The intro empirical paragraph (line 88) has about 30 numbers in 11 sentences and reads as a results table. Cut to three sentences and point to Section 8.

M4. "Round" language ("first round", "second round") is internal process. Replace by "initial experiments" and "confirmation experiments", or "Study 1/Study 2", and explain once.

M5. Criteria labels S1-S9 and V1-V7 appear in the body (lines 476, 528, 534, 552-557, 604) and are defined by description only at first mention. Table `verdicts-short` lists labels with descriptors; use descriptors in the text and keep labels in the supplement.

M6. "Shipped predictor" is the author's term for the Hildreth-Houck estimator as implemented in the earlier version. Use "the Hildreth-Houck predictor (best of four restarts)".

M7. Line 565: describing six drivers as "intermittent" and a "fetch-reach task (gripper position, d=3)" before the cells are defined; add one row per cell in a main-text table or point to Table S4.

M8. "Transport share" is introduced at line 499 after use in the abstract and intro.

M9. Line 88: "at least as good as the shipped predictor on every cell" is true for fresh data only (and round-1 Cup-GR is -0.15 points). Fine as stated, but say "fresh".

M10. Line 553: "(V2 and V3, both passed)": V2 is pooled over round-1 gain-rotation units only. Fresh and earlier-cell numbers are reported separately in PI3 and are not criteria. Make the distinction explicit.

M11. Line 556: "The identified reuse risk is not fully calibrated (V1, failed)": the number of seeds (4/5, 3/5, ...) is reported, but not the direction. The identified risk is below the measured one in 32 of 40 runs (stated); say "biased low by a median 2.8%".

M12. `supplementary.tex` hard-codes theorem numbers ("Theorem 8", "Proposition 15", "Proposition 13(3)", "Theorem 16(5)", "Proposition 6", equation "(12)", "(11)" and "Table 3"). They are correct today (checked against the compiled PDF) but will break with any edit. Use `xr` or labels.

M13. `supplementary.tex:25`: git commit hashes (0b5453f, d63e202, 75d7827, 65890b0, bd5b3d1) in the supplementary text. Fine for provenance but read as internal code; add one sentence "(commits of the repository named in the Code availability statement)".

M14. Table S1 row S7 gives "-109.6" while main text line 499 gives "-109.7" for the same value (-109.65). Harmonise.

M15. Fig. `fig_coverage` caption: "95% binomial intervals" use the Wald approximation and treat (cell, seed, bin) triples as independent. They are not (bins nest in seeds and cells). Use Wilson or a cluster bootstrap and say so.

M16. Line 495: "five seeds ... three seeds" mixes cohorts; add a sentence on why the earlier cells have fewer seeds.

M17. Table `tab:cells` and Table S4 label cells with different names (Cup-GR vs GROT_E2o in logs). Fine, but state the mapping once for reproducibility in the Code availability.

M18. Line 337 (`Theorem minimax(6)`): `δ°` and `δ*` ok; add "`J` defined in Proposition 2" at first use.

M19. Springer check: the Machine Learning journal's guidelines should be checked for the preferred reference style. If it asks for author-year citations (sn-basic or sn-mathphys-ay), switch the class option. I could not confirm this offline.

M20. The declaration of generative-AI use is present and is the only AI mention in `main.tex`, `supplementary.tex`, `cover_letter.txt`, `submission_metadata.md`, `refs.bib` (grep confirms). Springer Nature's policy asks that LLM use beyond copy-editing be documented in the Methods or an equivalent section. The Declarations placement is acceptable, but the sentence "All research ideas are the author's own" may attract queries. Keep to what the author can attest.

M21. Cover letter: "Many pre-registered predictions failed" and "the regret rule ... matches or beats the shipped predictor on the four cells" repeat the abstract's framing issues (B1, B2, B5). Update after revision.

---

## 4. Item-by-item answers to the brief

### 4.1 Mathematical correctness (main.tex against THEORY_v2)

**Statements that match THEORY exactly (checked line by line; theorem names below follow THEORY_v2 numbering, so THEORY "Thm 4" is the manuscript's Theorem `minimax`, number 9 in the compiled PDF):**
- model, (1.1) risk, A1-A4, Lemma 0 (`lem:bin`);
- Proposition 1 (`split`), Theorem 1 (parts 1, 2, 4, 5 and 6 are renumbered 1-5), Examples (rotation: eigenvalues `1±|α|`, `M = (1+a²)I`, `D = {δJ: |δ| ≤ |a'-a|}`; misalignment: smallest eigenvalue -1/2);
- Proposition 3 (a, b, c);
- Theorem 2 (`risk`) with parts (1) to (4); Theorem 3 (`dual`);
- Theorem 4 (`minimax`) with parts (1) to (6); the `d = 2` clip formula re-derived by me (`δ* = (X_12 - X_21)/tr M^{-1}`, `‖J‖_M² = tr M^{-1}`);
- Corollary 2; Theorem 5 (`regret`) with parts (1) to (6), including the factor `2(k+1)/k` to 4 and the rotation numbers (reuse risk `2(a'-a)²`, `R_+(L_sym) = 2(a'-a)²/(1+a²)`, diameter `8(a'-a)²/(1+a²)`, ratio to reuse in `[2,4]` for `|a| ≤ 1`, all re-derived);
- Theorem 7 (`necessity`), Proposition 8 (`union`) with its program and regret lower bound; Proposition 9 (`misfit`) including (6.1), (6.2) and `η_basis`;
- Theorem 6 (`plugin`) with parts (1) to (5); Proposition 6 (`cert`).

The proofs in Appendix A follow THEORY's proof sketches and are correct. The Gaussian lower-bound arguments in the proofs of Lemmas 2-3 and Theorem `necessity` are sound. The dual proof (Y = cI strictly feasible) is sound.

**Losses and defects in transcription:**
- Gauge form of Theorem 1(3) dropped (B4.2).
- Lemma P1(3) dropped; Appendix B refers to it (B4.3).
- Proposition 10's last sentence dropped; line 579 refers to it (B3.3).
- Proposition 2 (unknown noise) moved to Appendix B with `T_00` undefined.
- Proposition `shift` and the allowance F2 are new relative to THEORY. The proposition is correct for the true density ratio (stated, line 468). F2 is heuristic (S7).
- `R̄`, `V`, `R̃`, `φ` undefined (S1).
- Overclaims: B3.1, B3.2, B4.4.

THEORY_v2 was already checked by a referee. Its two logical gaps that survive into the paper are B3.1 (no sampling distribution) and B3.2 (breakdown comparison).

### 4.2 Numbers (traced to PI.md / PI.json / PI3.md / PI3.json)

I traced **74 numbers** from the abstract, text, tables and captions. All agree, except for the presentation issues noted. A selection:

| location | claim | source | ok |
|---|---|---|---|
| abstract | 236 words | count of `\abstract` | yes (≤250) |
| abstract | "3 to 14 points" | PI3 V6(a): 3.43, 4.61, 10.51, 13.72 | yes |
| abstract | "below 0.31" | PI3 seed sd 0.307 max | yes |
| abstract | "0.92 to 0.97" | PI3 H1 F1 noise-aware 0.919 to 0.968 | yes (see B1) |
| 88 | 3.4 to 13.7; 9.3 to 34.7 | V6 (a), (d) | yes |
| 88 | 4.2 to 13.2 (minimax below regret, fresh) | PI3: 12.51, 4.21, 5.65, 13.16 | yes |
| 88 | 20 of 20 | PI3 V5 | yes (see B1) |
| 499 | -88.7 to -109.7 | PI3 -88.69, -98.90; PI.md -109.65, -107.4 | yes (rounding, M14) |
| 503 | -43.4, 99.8, median 72.1, 0.37, 0.22 | PI.md G1 | yes |
| 503 | minimax and regret 63.7 / 63.8, sd 0.75 | PI.md G1 | yes |
| 503 | within 0.4 of oracle; 3.1 to 4.7 below | 0.33, 0.06; -3.13, -3.17, -4.66 | yes |
| 503 | `λ_min` -1.50, -1.20 against -0.5 | PI.md G1 | scaled against absolute (B5) |
| 503 | intervals 1.00, 1.00, 0.84, 1.00 | PI.md G1 | yes |
| 505 | 45/48, 0.904, 0.940, 36 cells, 0.934, 46/48, 0.06 to 0.71, 9.8 | PI.md G6 | yes |
| 523 | 0.18 to 0.31; shipped sd 4.3 to 16.7 | PI3 V6 seed sd | yes |
| 524 | +10.5, +4.6, +3.4, +13.7; +11.9, +1.9, +4.9, +3.1 | V6 (a), (b) | yes |
| 525 | 34.7, 9.3, 13.1, 34.1; 50-point spread | V6 (d); 50.19, 50.14 | yes |
| 528 | S4 +9.25, +5.60, +4.20, +6.89; pilot +1.1, +2.1, +0.9, -1.1 | PI.md S4 | yes |
| 530 | 0.13 to 1.13 (round 1); 0.21 to 0.94 (fresh) | recomputed: 0.42, 0.13, 1.13, 0.39; 0.43, 0.21, 0.94, 0.60 | yes |
| 530 | 12.8, 13.1 below oracle; 1.7, 0.5 | 65.55-52.71, 65.07-52.00, 61.56-59.86, 49.33-48.85 | yes |
| 530 | privileged 0.76, 0.76; sets [-1.13, 1.24], [-1.20, 1.26] | PI.md S6 | yes |
| 534 | 4.2 to 13.7 (round 1); 24.8, 26.3; 2.06 to 2.46 | PI.md "Differences", S5, S6 | yes |
| 534 | 0.1 to 1.0 for the exploratory variant | recomputed 0.09 to 0.96 | yes |
| 534 | S2 sd 2.15 (limit 1.5); regret at most 0.39 | PI.md S2 | yes |
| 552 | 77/124 = 0.621; ratios 1.33, 1.09 | PI3 H1 | yes |
| 553 | 0.960, 0.968, 119/124, 120/124; 0.933, 0.958; 0.929, 0.919; 0.855, 0.944 | PI3 H1 and V2/V3 | yes |
| 553 | misfit present 0.00 to 0.43; median allowance 0 | PI3 diagnostics | yes |
| 554 | 1.327 over 124; 1.188 | PI3 V4 | yes |
| 555 | lower bounds 2.55 to 3.21; upper bounds 0.92 to 1.19 | PI3 V5 | yes |
| 556 | V1 seed counts (4,3,3,3; 5,1,3,5); 32/36 of 40; 2.8%, 4.1% | recomputed from PI3.json | yes |
| 557 | V7 coverage ranges; 0.868, 0.894, 0.904, 0.892; n_eff/n 0.29 | PI3 V7 | yes |
| 564 | widths 0.02 to 0.25; 0.24 to 1.63; 0.59 to 3.19 | PI.json G2 | yes |
| 571 | +0.3, +2.2, 0.0, +0.2; 4.1 to 60.4; -41.0; 0.4 to 24.7; 7 of 11; -0.4; -12.0 | PI.md G3; PI.json | yes |
| 577-579 | 28.3, 21.0; 0.43, -4.46; 14.7 against 92.6; 61.4 against 81.4; p = 0.55, 0.77; kernels ±0.300; 0.462; 0.248 | PI.md G4 | yes |
| 587 | `ḡ`, 3.96, 0.82, 0.0256 (0.0616); 1.73, 0.91, 0.60, 0.0054 (0.0093) | PI.md G4 | yes |
| 599, 604 | 4 of 9, 4 of 7 passed | PI.md, PI3.md | yes |
| Table 7 (`tab:fresh`) | all entries | PI3 V6 | yes |
| Table 8 (`tab:earlier`) | all entries | PI.json G3 | yes |
| Table `tab:cert` | all entries | PI3 H1 | yes |
| Table S9 (`tab_covcells`) | all entries | PI3 per-cell table | yes |

Mismatches and presentation issues:
- Line 503: scaled `λ_min` against absolute true value (B5).
- Line 499 against supplement S1: -109.7 against -109.6 (M14).
- Line 555: "four no-offset cells" is two cells plus replicates (B1).
- Line 560 and line 610: "three pre-registered criteria on the certificate failed" counts only round 2 (V1, V4, V7). Over both rounds the certificate-related failures are S7, S9, V1, V4, V7.
- Intro line 88: "bounds about 1.3 times the measured risk" holds on gain-rotation cells only (B1).

**Scripts.** `make_tables.py` reproduces all shipped tables exactly. I found no error in it. Points to note:
- `np.std(ddof=1)` is used consistently.
- `rows.insert(8, "MID")` assumes 8 gain-rotation rows.
- The per-cell coverage table is parsed from `PI3.md` text, which is fragile (a change in the markdown would silently break it).
- The "(d) threshold" column in `tab_v6.tex` is computed by string matching on the cell key (`"off"` and `"weak"` in the name).

`make_figs.py`:
- `fig_interval` asserts agreement with the population values (tolerance 0.2).
- `fig_basis` plots `ε = 0` at 0.002 on a log axis, which the caption discloses.
- `fig_coverage` uses Wald intervals (M15).
- `fig_cells` computes `rmean` from `hh_single_pooled` and draws restarts at the cell level. Correct.

### 4.3 Honesty of framing

- Every named failure (S2, S3, S4, S7, S9, V1, V4, V7, G6, G3) is disclosed somewhere. S2 to V7 are in the main summary table; G6 is in text only; G3 is partly in text and wholly in supplement S3 (B5 lists what is missing from S3).
- No exploratory result is presented as confirmatory, with these exceptions:
  - the noise-aware criterion as primary (B1);
  - the conservatism sentence at 534 (B2d);
  - "as expected" at 503 (B5).
  Sections 8.6 and 8.7 explicitly flag their exploratory status.
- Recommended-rule logic. The regret rule is the pre-specified confirmed result (V6 passes on the 5-seed mean). The manuscript recommends the minimax rule "when a worst-case guarantee is required" on a decision-theoretic basis. It does not do so on the strength of the non-pre-specified small-η variant. It does use that variant to explain why the pre-specified minimax rule underperforms (line 534). The two uses are coherent in logic (theory-based recommendation, post-hoc explanation) but the post-hoc explanation is stated as fact. The recommendation is not supported by pre-specified evidence (S2, S3, S9, V7 all failed for the minimax rule); see B2.
- Earlier-cell losses are stated plainly (line 571: ties on four of nine cells, below by 4.1 to 60.4 on five, collapse to -41.0 on one seed, seed-sd criterion failed on seven of eleven). The abstract does not mention them (only "Several pre-registered predictions failed"); the intro does ("at best tie ... unstable on several cells").

### 4.4 Editor points

- **Point 1 (identified set used to bound risk and to choose a rule).** Answered in the theory: Theorems 2, 4, 5 and 7 bound the risk, give the minimax and regret rules and a lower bound for all rules. Not fully answered in the experiments: on real cells the interval is wide at the statistical relaxation and narrow only at an exploratory η (S13), and the implemented rules are not the theorem rules (B2). The contribution list (lines 79-84) is crisp, and the "classical or new" Table 1 and paragraph (line 86) are good.
- **Point 4 (one clear message, not an experimental record).** The one-sentence message (line 75) and the four consequences work. Section 8 (about 7 pages, 40+ pass/fail statements, 8 subsections) still reads partly as a record. Suggestion: keep 8.1, 8.2 (shortened), 8.3 (headline plus `L_sym` column), 8.5 (shortened) and one paragraph on earlier cells. Move certificate detail (V1, V7) and the basis experiments to the supplement with a two-sentence summary each. Also drop the S/V labels from the body.
- Points 2 and 3 (basis, few environments): the basis is handled by B3's section. Environments: still two tasks and four constructed cells with replicates. Acknowledged in the Discussion.

### 4.5 Journal fit and Springer requirements

| requirement | status |
|---|---|
| abstract at most 250 words | 236, yes |
| keywords | 6, yes |
| sn-jnl template (`sn-mathphys-num`) | used; duplicate `\bibliographystyle` (S22); check journal's reference style (M19) |
| Declarations: funding, competing interests, ethics, consent, data, code, author contribution | all present (lines 623-633) |
| generative-AI declaration, only AI mention | present (line 633); grep finds no other AI mention in any manuscript-side file |
| length (target 25-30 pp) | 34 pp in total: main text and declarations pp. 1-28, appendices 29-31, references 32-34; fits |
| supplement | separate 12-page PDF (fine) |
| bibliography | all 35 entries cited and every cite resolved; five incomplete entries and one "???" (S23) |

Journal fit: the paper is statistics and econometrics in tone (partial identification, minimax regret) with a simulator application. A Machine Learning referee will ask where the learning is. The mean predictor is an MLP on exact states; the contribution is on the second-moment layer. Add two sentences in the intro positioning relative to learned world models and counterfactual prediction, which the keywords promise ("world models").

### 4.6 Writing

Internal-name leakage in `main.tex`: no `pi_centre`, `GROT`, `hh_*`, file names or `G1-G6` appear in the body. "First round / second round" and the S1-S9 / V1-V7 labels do (M4, M5). The supplement carries commit hashes (M13) and the "Protocol of the earlier study" section.

Jargon before definition: "transport share", "noise-aware coverage", "shipped predictor", "restart" (abstract and intro). Long sentences: line 88 (about 230 words) and lines 530, 534, 553. Hype: none found. The text is sober.

### 4.7 What a referee would use to reject

1. The linear-Gaussian second-moment scope with a known basis and `N = 0` in all experiments, on simulators with exact states.
2. The core result (identification of the symmetric part) is simple and the paper says so; most machinery is classical. The paper's own numbers show the practical rule is `L_sym` (B2c), which needs no SDP and no set. The "algorithmic claim" is then thin.
3. The certificate: strict coverage fails (0.79 to 0.94), V1, V4, V7 fail, reweighting efficiency is 0.11 to 0.15, and the sensitivity curve shows the guarantee breaks at 0.5% to 2.6% misfit. A referee will read this as "certificates that do not certify".
4. Four constructed cells, replicated on the same simulator, with the pilot used to design them. The fresh replicate confirms the data, not the environment family (Discussion, line 612).
5. The baseline is a random draw (best of four restarts by fit loss) and the headline gain is relative to a bimodal restart distribution.

---

## 5. Suggested order of work

1. B2 (rewrite recommendation, add `L_sym`, caveat regret-mode and minimax-SDP): about half a day, no new runs.
2. B1 (abstract, intro, `tab_cert` ratio column, strict coverage).
3. B3 and B4 (basis section statements; Balestriero sentence; restore Lemma P1(3); dropped sentences).
4. B5 (add G-series row and count; change "pre-registered"; fix "as expected").
5. S22, S23 and the other mechanical items.
6. Trim Section 8 (point 4).
