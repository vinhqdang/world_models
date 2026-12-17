# PREREG v4.2: the strengthened counterfactual-transport paper

> **Superseded by `PREREG_v4_3.md` (never frozen).** Kept unchanged below as the record, except for this note. Statements
> that later events made false (round-3 review B-2, M-5, M-7), corrected in v4.3:
> - section 0.2 (opening paragraph) and section 0.3 (second bullet) ("No rule was scored against an unpermuted / an observed confirmatory test outcome"): false since the
>   v5 go/no-go (commit 8f4fff1) scored PI-UN (1, m), shrunk reuse, PI-UN q = 1 and the blind rule on realised losses of
>   the 173 fold-0 training environments (REAL mode); see PREREG_v4_3 section 0.2(i);
> - section 6 ("G_HOMOSK ... no data seen on it"): contradicted by section 0.2(b) (0.58 > 0.25 on fold-0 training environments);
>   G_HOMOSK, G_primary, G_FEAT and G_NONINF are pre-known fails (PREREG_v4_3 section 6);
> - "technically ready to freeze" (status line and section 13) should have read "ready after the round-3 blockers B-1 to B-3";
> - the venue coupling of `decide_v4_2.VENUE` and section 13's open choice: the author chose option 2 (PREREG_v4_3 sections
>   10 and 11).

Written 2026-12-17, **before any confirmatory v4/v4.1/v4.2 run**. It replaces `PREREG_v4_1.md` (kept unchanged for history,
as is `PREREG_v4.md`) and answers every item of the round-2 report `REVIEW_prereg_v4_1.md` (changelog, section 12). The
decision is computed by `strengthen/scripts/decide_v4_2.py`; its unit test `strengthen/scripts/test_decide_v4_2.py`
enumerates every outcome. Thresholds are constants in that file and are not changed after the first confirmatory run. Any
later change is a deviation, reported in the paper as such (section 11). Every runner the confirmatory study needs is
written, smoke-tested on settings that read no confirmatory outcome, and hashed in `strengthen/FREEZE_MANIFEST.txt`
(section 8). The target venue is Statistics and Computing (section 10.1).

Status at the end of this file: **technically ready to freeze, but under the pre-declared consequence of the v4.2 power check no reachable label goes to Statistics and Computing; the author should choose between the options in section 13 before freezing** (section 13).

---

## 0. What has been seen before the freeze

### 0.1 Seen before v4 (unchanged)

- W1 go/no-go: worlds NL1, NL2, NL3, NL3b, seeds 0-2, including the narrow N1 failure (identified-risk error 3.8 % vs
  3 %; per seed 0.1 / 4.0 / 7.2 %).
- W2 go/no-go: G2F, random 70/30 splits, seeds 0-4, basis (1, m, s), known noise. **Void as evidence of the method**
  (A1 violated, min-norm pin of the unidentified Γ_00/Γ_ss split). Shares seen: reuse 19.8-49.0, L_sym 29.1-51.0,
  oracle 42.4-61.3. **These were scored against held-out (test-split) outcomes of random environment splits** (see 0.3).
- W3 go/no-go: GROT cells, fit seeds 0-4 (280 bounds). BET covered 280/280, CLT 0.939, median ratio for L_sym 1.74.
- G2F schema counts and `sha256 5fd2bfc4…37fd` (`ext/g2f/trait.csv`).
- The A1 violation of (1, m, s), found by reading code.

### 0.2 Seen while writing v4.1 and v4.2 (after v4, before this freeze)

Every item is a code test, a timing, a schema count, a model-based functional of training-environment second moments, or a
technical check on label-permuted data. Two exceptions to "nothing was computed on outcomes of confirmatory test
environments" are disclosed in full: part C of the power check (0.2(b)) uses per-environment cross-hybrid fits of the fold-0
training environments, which are test environments of other folds. The label-permuted dry run (0.2(g)) computed losses on
the rep-0 test environments with hybrid labels shuffled; only variance components of its loss differences, solver counts
and timings were looked at. No rule was scored against an unpermuted confirmatory test outcome.

**(a) Software tests T0** (`scripts/genkd.py`, `scripts/test_genkd.py`; full run of 50 instances, 200 extremisers;
log `out_v42_prefreeze/T0_full.log`, final genkd; 119 s with the decide enumeration running alongside). All 13 tests pass.

| test | what | worst value seen | tolerance |
|---|---|---|---|
| T0(a) | A1 + A2: genkd = pid (L_sym, interval, certificate) | 1.6e-7 / 3.0e-8 / 2.3e-8 | 1e-6 |
| T0(b) | poly2 (A1 fails): R(L_id) constant over 200 extremisers of 𝒮 | 4.5e-8 (reuse: 0.72) | 1e-4 |
| T0(c) | interval endpoints attained by feasible points | pass | 1e-4 |
| T0(d) | q = 1, unknown noise, N_lb = 0: sym L_id = I/2, minimax rule = I/2 | pass | 1e-6 / 1e-5 |
| **T0(d2)** (new) | q = 1, unknown noise, N_lb > 0: minimax L = I/2 iff N_lb ⪯ M/2; scalar case (1 − c) I for N_lb = c M, c ∈ {0.6, 0.8}; random matrix cases with N_lb ⪯ 0.95 M/2 give I/2 | pass | 1e-4 |
| T0(e) | minimax SDP value = max_𝒮 R(L*) | 6.9e-8 | 1e-5 |
| T0(f) | exact moments: R(L_id; Γ_true) = identified value | 1.8e-7 | 1e-6 |
| T0(g) | dim ker D as predicted | exact | exact |
| T0(h) | binary code + unknown noise: R(L_id) constant | 4.4e-8 | 1e-4 |
| T0(i) | 𝓛_id empty where the theory says so | exact | exact |
| **T0(j)** (new, N-7) | zc = pid's zero-skew completion V T_c Uᵀ (U T_c Uᵀ + N)⁻¹ under A1/A2 with exact moments; zc does not move with η_n | 2.0e-7; change with η_n 5.5e-12 | 1e-5 |
| **T0(k)** (new, N-3) | τ-centre inside the η_c-ball, unchanged by η_n, no farther from t̂ than the v4.1 η-centre | pass | 1e-4 |
| **T0(l)** (new, N-8) | every inaccurate solve is confirmed or failed, and counted | 21 506 solves: 73 inaccurate, all accepted by the violation check; 0 failures; 0 SCS | exact |

**(b) G2F power check, v4.2** (`scripts/g2f_prefreeze_v42.py`, output `out_v42_prefreeze/g2f_prefreeze_v42.json`).
The verdict rule was written to `out_v42_prefreeze/POWER_RULE_v42_written_before_running.txt` **before the script was
written or run** (file SHA-256 in `FREEZE_MANIFEST.txt`; this session cannot commit, so the first commit containing it is its
timestamp of record). A first launch of the script was killed unread after 12 minutes because the τ-centre definition in
genkd changed underneath it (item N-3 below); its log is kept as `ABORTED_first_run_unread.log`, and it never wrote output.

Data: repetition 0, fold 0 (seed 5100), the 173 **training** environments (the 44 test environments of that fold are
dropped first), pair 1. Shrunk reuse is now exactly the pre-registered comparator, L_sr = Ĝ_00(Ĝ_00 + N_rep)⁻¹ with
Ĝ_00 = PSD-clip(m̂_0 − N_rep) (N-1). Shares use the corrected denominator R_blind − R_floor = ⟨Q̄_blind, Γ⟩ + tr(N − N_rep)
(N-12: unshared hybrid-by-environment variance is not averaged by plot replicates).

Training-only quantities: N_rep = [[0.320, -0.008], [-0.008, 0.113]]; m̂_0 = [[0.937, 0.144], [0.144, 0.941]]; Ĝ_00 = [[0.617, 0.152], [0.152, 0.828]]; **L_sr (pre-registered) = [[0.649, 0.062], [0.028, 0.875]]** (the v4.1 script's
centre-based L_sr was [[0.730, 0.011], [0.008, 0.887]]); PI-UN q = 1 = I/2 (to 4 decimals); oracle (Γ 4 × 4, PSD-clipped): N_or = [[0.404, -0.014], [-0.014, 0.255]]; oracle Γ blocks: Γ_00 = [[0.554, 0.167], [0.167, 0.651]], Γ_11 = [[0.006, 0.002], [0.002, 0.035]].

*(A) The v4.1 table recomputed with the pre-registered SR* (old denominator, so that only the comparator changes;
range over 𝒮, the value at the τ-centre, and in parentheses the value at the v4.1 η-centre):

| quantity | over 𝒮, unknown noise: [min, max]; τ-centre (η-centre) | over 𝒮, A2: [min, max]; τ-centre (η-centre) |
|---|---|---|
| share PI-UN | [-58.7, 70.2]; 38.8 (31.5) | [56.8, 70.2]; 67.0 (60.9) |
| gain PI-UN − SR (pre-registered SR) | [-14.3, 87.3]; 13.0 (13.3) | [-14.3, 0.9]; -9.7 (-4.5) |
| gain PI-UN − SR (v4.1 script's SR) | [-14.1, 95.9]; 14.9 (17.1) | [-14.1, 3.4]; -9.2 (-3.8) |
| gain PI-UN − blind | [-58.7, 70.2]; 38.8 (31.5) | [56.8, 70.2]; 67.0 (60.9) |
| gain PI-UN − reuse | [-9.7, 170.3]; 34.0 (40.8) | [-9.7, 22.7]; -0.7 (5.8) |
| gain PI-UN − PI-UN q = 1 | [-1.6, 3.4]; 0.3 (1.9) | [-0.6, 3.2]; 0.6 (2.3) |
| gain KN L_id − SR (pre-registered) | [-2.9, 6.8]; 1.9 (2.1) | [-2.2, 4.6]; 0.7 (1.8) |
| gain SR (pre-registered) − reuse | [3.0, 98.0]; 21.1 (27.5) | [3.0, 25.4]; 9.0 (10.3) |

v4.1 reported, for the unknown-noise set, gain PI-UN − SR [−14.1, 95.9], centre 17.1, and for the A2 set [−14.1, 3.4], centre −3.8: those used the v4.1 script's SR (row 3 reproduces them at the η-centre).

*(B) Plug-in points* (corrected denominator):

| point | denominator | share PI-UN | share SR | share PI-UN q=1 | share KN L_id | share oracle | PI-UN − SR | PI-UN − q=1 | KN L_id − SR |
|---|---|---|---|---|---|---|---|---|---|
| A2 (τ-centre of KN (1, m), N = N_rep) | 1.469 | 67.0 | 76.7 | 66.4 | 77.4 | 75.3 | -9.7 | 0.6 | 0.7 |
| oracle (Γ̂_or, N_or) | 1.459 | 51.6 | 53.1 | 51.4 | 53.7 | 55.9 | -1.5 | 0.2 | 0.6 |

*(C) Environment-resampling simulation of the confirmatory decision* (model-based; 20 two-way pigeonhole resamples of the
173 environments; in each, 5 repetitions × 5 folds with every rule fitted on the pseudo-training environments by the
confirmatory code `g2f_core.Fold`, and per pseudo-test environment the truth (Γ_e, N_e) from an unclipped free-Γ fit on
cross-hybrid plot pairs of that environment; 40 query pairs per environment; same thresholds, same two-way bootstrap with
2 000 resamples, p = max over repetitions):

| quantity | median [min, max] over the 20 resampled pseudo-studies | unresampled pseudo-study |
|---|---|---|
| mean share PI-UN / SR / q = 1 / KN L_id / oracle | 46.3 / 46.1 / 46.2 / 45.8 / 47.1 (means) | 49.3 / 50.2 / 49.2 / 50.8 / 52.3 |
| fold-to-fold sd of the share, PI-UN / SR | 10.9 / 16.7 (means) | 5.8 / 9.8 |
| mean gain PI-UN − SR (G_P1 needs ≥ 2) | 0.2 [-2.8, 6.7] | -0.9 |
| folds PI-UN beats SR (G_P1 needs ≥ 20/25) | 12 [3, 16] | 7 |
| p H_G1 (vs SR), max over 5 repetitions | 0.745 [0.249, 0.867] | 0.733 |
| p H_G2 (vs blind), max over 5 repetitions | 0.013 [0.002, 0.058] | 0.001 |
| p H_NI (non-inferiority, margin 2), max over 5 repetitions | 0.615 [0.186, 0.787] | 0.461 |
| p G_FEAT (vs q = 1), max over 5 repetitions | 0.665 [0.127, 0.962] | 0.664 |
| folds PI-UN beats q = 1 (G_FEAT needs ≥ 20) | 14 [5, 24] | 17 |
| folds with the guarantee met (G_GUAR) | 25 [24, 25] | 25 |
| fraction passing: G_R1 / G_P1 / G_P2 / G_GUAR | 1.00 / 0.00 / 1.00 / 1.00 | 1 / 0 / 1 / 1 |
| **P̂(G_primary)** / P̂(redesign) / P̂(G_FEAT) / P̂(G_NONINF) | **0.00** / 0.00 / 0.00 / 0.00 | 0 / 0 / 0 / 0 |

**Verdict of the pre-declared rule: UNWINNABLE** (P̂ = 0 of 20 pseudo-studies pass G_primary; the pre-declared redesign also 0 of 20. A second, complete run made before the final solver policy of section 2.1 item 6 gave the same verdict and the same numbers to the first decimal (P̂ = 0.00, redesign 0.00; kept as `g2f_prefreeze_v42_run1_prev_solver_policy.json`)).

**Consequence (pre-declared, applied mechanically).** The primary is UNWINNABLE, so the pre-declared redesign
G_primary_R = G_R1 ∧ G_GUAR ∧ Holm{H_NI, H_G2} was evaluated in the same run. It is UNWINNABLE too (P̂ = 0/20): the
non-inferiority test never rejects (model-based p 0.19-0.79). By the rule's last clause, **no real-data test gates the
label: G2F is descriptive, and FULL, FULL_LOOSE_CERT and FULL_NO_FS_CERT are unreachable** (section 7; `decide_v4_2.UNREACHABLE`).
The best reachable label is NARROW, which the unchanged venue commitment (S-10) keeps away from Statistics and Computing.
No threshold was lowered.

What the check says about the data (model-based, training environments only). PI-UN, shrunk reuse, PI-UN q = 1, KN L_id and the
privileged oracle reach nearly the same share. At the oracle point PI-UN trails SR by 1.5 share points; at the A2 point by 9.7.
In the median pseudo-study PI-UN beats SR in 12 of 25 folds. The oracle's own Γ̂ has m-blocks of 0.006 and 0.035 against
common-effect variances of 0.55 and 0.65. With basis (1, m), then, the factual second moments carry almost no transportable
cross-hybrid structure beyond a common environment effect, and no (1, m) rule can beat calibrated shrinkage by 2 share
points. That is a property of the data and the basis, not of a threshold. The same check puts the G_HOMOSK quantity on these
training environments at 0.58 (> 0.25). Unshared variance appears to vary with maturity: replicate noise by maturity
tertile is 0.408, 0.421, 0.458. This claim-level diagnostic was seen before the freeze and nothing was adjusted for it.

Not done, and why:
- A third gate chosen after seeing these components would be selected because it is known to pass. The candidate is
  G_R1 ∧ G_GUAR ∧ H_G2 at 0.05: it passes in 18 of 20 pseudo-studies, the guarantee holds in 24-25 of 25 folds by
  construction, and beating the blind rule is shared by every shrinkage rule. It is not adopted.
- The suggested test "unshared variance exceeds replicate noise" is reported, not made a gate. At the oracle point
  tr(N_or − N_rep) = 0.23 against tr N_rep = 0.43.

Whether to keep this design is the author's decision (section 13).

**(c) Timing.** v4.1 measured the G2F SDPs (unchanged; 26 ms per pair, all arms). v4.2 measures the rest (S-11), single
thread, while 4 other processes ran (so the numbers are conservative):

| part | what was timed (non-confirmatory seeds) | measured | per unit |
|---|---|---|---|
| W1, 1-D bases (NL1, n = 20 000, seed 950) | minimax SDP per pair: lin / poly2 / poly3 / poly4 / rff6 | 5 / 9 / 10 / 12 / **349** ms | ≈ 200 s (300 pairs, 5 bases, widths, 2 HH sets) |
| W1, 2-D bases (NL4, seed 950) | lin2 / poly2_2d / poly3_2d / rff6_2d | 11 / 16 / 76 / 43 ms | ≈ 120 s |
| W1 population check (NL3b, 2·10⁶ draws, 21 chains, seed 950) | whole unit | 1 031 s | 1 031 s (v4.1 estimate 900) |
| W1 rff6, smoke size (n = 2 000) | failing minimax SDPs under the v4.1 SCS settings | 11 s per pair | led to the SCS change in section 2.1 item 6 |
| GROT (GROT_E2o, seed 99) | whole unit incl. I3 at 21 × 21 | 445 s; I3 31-42 s per rule | 445 s (I3 at 41 × 41: ≈ 130 s per rule, 1 217 s per unit) |
| dm_control (seed 98; full folds A, B, C and oracle; 300 evaluation episodes) | simulation per episode; MLP fit on 8 000; evaluation per pair (all rules); 8 certificates incl. I3 | R-MD 0.77 ms, 4.4 s, 11 ms, 34 s; F-MD 0.75 ms, 3.2 s, 12 ms, 35 s; R-NL 0.61 ms, 2.5 s, 12 ms, 32 s | ≈ 420-470 s with 10 000 × 3 evaluation pairs |
| dm_control MLP quality (seed 98, fold-A validation R²) | R-MD / F-MD / R-NL | 0.96 / 0.84 / 0.24 | R-NL's μ is poor by design (1 s swings); reported |
| G2F (label-permuted dry run, real data, 50 pairs per environment, 2 HH restarts) | all arms per pair (3 SDPs + closed forms + subsampled strata and intervals) | 16.5 ms per pair; fold fit 6 s; HH 1.7 s per restart | ≈ 400 s per pair-1 fold (21 500 pairs, 20 HH restarts) |

**(d) dm_control model structure** (v4.1, unchanged): reacher 56 µs per `env.step`, finger 97 µs; the finger outcome is
geom `fingertip` on body `distal`. Workspace radii from the model geometry: reacher R_ws = 0.24 (0.12 + 0.12 around the
shoulder), finger R_ws = 0.3255 (0.18 + 0.1455 around the proximal anchor, x-z plane).

**(e) G2F schema** (no outcome): 217 environments (pair 2: 205), 45 locations, 8 years.

**(f) Decision code:** `test_decide_v4_2.py` passes (29 tests; the full enumeration is skipped unless DECIDE_FULL=1). The full enumeration of all 2^30
boolean outcomes: passes, 1 073 741 824 outcomes, 79 min on 4 CPUs (`out_v42_prefreeze/decide_full_enum.log`; decide_v4_2.py SHA-256 da89da74…a28).

**(g) Label-permuted dry run of the G2F bootstrap (N-9)** (`scripts/w42_perm_dryrun.py`): Step 1: the confirmatory G2F runner on the 5 folds of repetition 0 of
pair 1 (every environment once) with hybrid labels shuffled within environment (seed 1), 50 pairs per environment and 2 HH
restarts; output in `out_v42_perm/`, not inspected beyond status, timing and solver counts. Step 2: per-environment loss
differences (PI-UN − SR) were centred so that H0 holds exactly. An additive location + year decomposition gave the variance
components sd_loc 0.20, sd_year 0.06, sd_env 0.13. From these, 1 000 null data sets were simulated on the real design
(217 environments, 45 locations, 8 years, real pair counts), each tested with the pre-registered recentred two-way
bootstrap (500 resamples):

| one-sided level | two-way, Gaussian | two-way, t3 | environment-cluster, Gaussian | environment-cluster, t3 |
|---|---|---|---|---|
| 0.025 | 0.030 | 0.017 | 0.233 | 0.228 |
| 0.05 | 0.053 | 0.042 | 0.278 | 0.274 |

The two-way bootstrap holds its size. The environment-cluster bootstrap over-rejects about 5×, because location effects
dominate; it stays a sensitivity analysis only. The reported p (maximum over 5 repetitions) is more conservative still.
This run also exercised the real-data path of the runner end to end: solver counts 0 failures, 14-31 accepted inaccurate solves per fold.

**(h) Smoke tests** of every runner on settings that read no confirmatory outcome: synthetic G2F-shaped data
(`g2f_core.synthetic`) for the G2F runner and its analysis; seed 99 for dm_control and GROT; seed offset 900 for W1 and the
population check; base seed 2999 for W3 synthetic. All ran end to end; only status and timing were looked at.
Final smoke set, all on the frozen code: W1 NL1, NL2, NL3, NL3b (with the n-sweep) and NL4; population check NL3b and
NL3; W3 synthetic gauss, uniform, t3clip, misspec (n = 200); GROT_E2o (seed 99, I3 at 21 × 21); dm_control R-MD, R-GO,
F-MD, F-GO, R-NL (seed 99); G2F main (3 folds), cold-start, LOYO and LOLO on synthetic data, and the three EC arms with a
synthetic EC file (`G2F_EC_CSV`, with missing values). The analyses
(`w42_analyze.py w1/sim/w3`, `w42_g2f_analyze.py`) and `w42_merge.py` → `decide_v4_2` ran end to end on these outputs,
padded to the full schema (the 8 GROT cells by copies of the one smoke unit; 25 folds by repetition). This tests the plumbing
only; the smoke verdict was not inspected beyond confirming that it was produced. Timing runs (seed 98 for dm_control R-MD,
F-MD, R-NL; seed offset 950 for W1 NL1, NL4 and the NL3b population check) used full sizes.

Bugs the smoke and timing runs found, all fixed before the freeze:
- cold-start regression indexing;
- the unstable max-min-eigenvalue centre (N-3);
- an unbounded I3 objective on the quad basis;
- a too-strict cross-solver check for inaccurate solves (N-8);
- 11 s per failing rff6 SDP under the old SCS settings;
- a crash when a W1 basis's completability SDP failed. Now a fallback upper bound on τ is used and counted, and a basis whose
  model fails is scored as blind and counted.

### 0.3 What is confirmatory, and what the data have already been used for

- Everything below uses new seeds, new folds and new evaluation sets. NL1-NL3b and the GROT cells are replications on fresh
  randomness. One exception: a GROT cell's evaluation population (its simulated parents and their counterfactual truth) is
  fixed per cell and is the one the W3 go/no-go used. Only the fit seed (split, mean network, bins, fold C) is new (5-9). NL4, the misspecified synthetic world, the dm_control cells (including R-NL) and every G2F analysis with the
  general code have never been run.
- **Disclosure (review §3, caveat 1). G2F is not virgin data.**
  - The void W2 go/no-go run **scored rules (reuse, L_sym, oracle) against test-split outcomes** of random 70/30
    environment splits (seeds 0-4). About 83 % of the environments (1 − 0.7⁵) were in at least one of those test splits; the reuse share (19.8-49.0) does not depend on the unidentified pin and is therefore a real, if loose,
    look at how much a single plot transports.
  - The v4.1 power check and the v4.2 power check used second moments, the oracle cross-hybrid fit and (v4.2, part C)
    per-environment cross-hybrid fits of the 173 training environments of fold 0. **Each of these environments is a test
    environment in another confirmatory fold**, so every G2F environment has contributed to a model-based pre-freeze look.
    No rule was scored against an observed confirmatory test outcome, but the risk differences of part C are unbiased
    estimates of realised loss differences in those environments, which is close to scoring.
  - The label-permuted dry run (0.2(g)) computed losses on permuted labels; only variance components and rejection rates
    were looked at.
  - Consequence: the G2F p-values are reported as pre-registered, and the paper states these looks in its pre-registration
    section. The power check did not change any threshold.
- The power-check fold (repetition 0, fold 0) is part of the confirmatory design.

---

## 1. Positioning

A computational-statistics methods paper: **a computational framework for partial identification of cross-action
(counterfactual) transport in random-coefficient models, with software and a real-data benchmark.**

Classical parts, cited as such (unchanged from v4.1): Ben-Tal and Nemirovski 1998; Eldar, Ben-Tal and Nemirovski 2005;
Donoho 1994; Juditsky and Nemirovski 2009; Manski 2003; Tamer 2010; Molinari 2020; Heckman, Smith and Clements 1997; Fan and
Park 2010; Hildreth and Houck 1968; Swamy 1970; Grone et al. 1984; Bakonyi and Woerdeman 2011; Waudby-Smith and Ramdas 2024
(JRSSB 86(1), 1-27); Ville 1939; Bahadur and Savage 1956; Finlay and Wilkinson 1963; Smith, Cullis and Thompson 2001;
Jarquín et al. 2014; Owen 2007; Cameron, Gelbach and Miller 2011.

What is claimed as new (and nothing else):
1. The kernel of the factual map D for an arbitrary finite feature basis, including A1 failure, together with the
   unknown-noise null space (−E_00 ⊗ Z, Z) (under the equal-noise-across-actions assumption, G2(3b)) and its consequence for
   𝓛_id.
2. **(reworded, review 2a)** Under known noise (A2): the identified-risk rule subspace 𝓛_id, the rule L_id, and the
   identification ⇒ SDP bound ⇒ certificate chain for transport. **Under unknown noise 𝓛_id is trivial ({I/2} under A1) or
   empty; the risk of the feature-using minimax rule is then bounded (by an SDP over the identified set), not identified.**
   Each step is one SDP or a closed form.
3. An exchangeable betting certificate with a stated validity theorem, deterministic or stated range assumptions, and
   tightness measured as a function of n.
4. Software (genkd) and a benchmark protocol on G2F with real counterfactual truth.

G3 (nonlinear in ξ) is a remark, not a contribution.

**The factual-only restriction on G2F is a benchmark device and is stated in the abstract.** The privileged FA/BLUP-type
oracle that uses cross-hybrid data appears in the same table as the primary result.

**Headline rule per claim type (fixed; S-9):** real data: PI-UN (unknown noise; its risk is bounded, not identified);
simulators: L_id (A1/A2 hold there); certificate: L_id. **The abstract must not blur these:** the identified-risk claims
are known-noise claims; the real-data rule is the minimax rule. One table shows every arm in every study.

**Not claimed in any outcome:** beating the zero-skew completion; a rank-aware rule; support for rich or universal feature
spaces; minimaxity among all measurable rules without Gaussianity; "the features help on real data" unless G_FEAT passes.

## 2. Theory (proved in full in the paper; sketches fixed here)

Notation as in PREREG_v4_1 section 2: D(Γ, N)_l = Σ over ordered (j, k) of c^l_jk Γ_jk + [l = 0] N.

**G1** as in v4.1 (the "iff" statements carry the strict-feasibility condition).

**G2** as in v4.1, with these changes (review 2a, 2b, N-11):
- (2), (3) unchanged: 𝓛_id may be empty; L_id is the best rule among rules whose risk is identified, never "the optimal rule".
- **(3b) Unknown noise.** *Assumption (stated, new): the noise N = Var(ε | a) is the same for every action a* (it enters
  only the coefficient of h_0 ≡ 1). Under it, (−E_00 ⊗ Z, Z) ∈ ker D for every symmetric Z, so every L ∈ 𝓛_id has
  sym L = I/2, for any N_lb.
  - Under A1, **for any d** (the restriction "d = 2" is dropped): the τ-odd kernel elements X_jk = K, X_kj = −K (K skew)
    force skew L = 0 whenever the pair's features differ in a coordinate that A1 keeps, so 𝓛_id = {I/2}.
  - If ker D has a τ-even direction forcing sym L = 0 (cross-code pairs of a binary code; poly2 with a ≠ a′), 𝓛_id = ∅.
  - Consequently, under unknown noise only the minimax rule uses the features, and its risk is bounded, not identified.
  - If N varies with a (heteroskedastic unshared variance, e.g. early vs late hybrids), the l = 0 localisation fails, the
    kernel shrinks, and these statements do not apply. On G2F this is an unverified modelling assumption; it is checked by
    the pre-registered G_HOMOSK diagnostic (section 4.1) and its failure is a claim (a stated limitation).
- **(3c) q = 1 under unknown noise (conditional; review 2b).** With M = m̂_0 and the lower bound N_lb, the risk of L over
  {G + N′ = M − N_lb, G, N′ ⪰ 0} is maximised at G ∈ {0, M − N_lb}. The minimax rule is **I/2 when N_lb ⪯ M/2**; in the
  scalar case it is (1 − n_lb/m) I when n_lb > m/2 (η > 0 loosens the condition). On G2F the condition holds in the power
  check (M̂_00 diagonal (0.937, 0.941) vs 2 N_rep diagonal (0.640, 0.227)), and the computed rule is I/2 (to 4 decimals). T0(d2) pins the
  general formula. The paper states the condition wherever "q = 1 PI-UN = I/2" appears.
- (6) unchanged: per-pair minimax.

**G3** a remark. **G4** as in v4.1. **G5 (certificate)** as in v4.1 (model correctness, a.s. bound; deterministic hi in
dm_control with B = 2 in units of R_ws; elsewhere "valid conditional on ‖ρ‖ ≤ B", exceedances counted as failures).

**Theory gate (not numerical):** all proofs written in full and checked by one internal review pass before writing.

### 2.1 Code (`scripts/genkd.py`)

1. Product reduction: greedy Gram-Schmidt on the products φ_jφ_k on the support sample, constant first. Weights w_l = 1
   for a selected square product, 1/2 otherwise. **(N-13)** When A1 fails, the weights depend on the greedy selection order
   (e.g. poly2 selects a² as the product (0, 2), weight 1/2, not (1, 1)); they rescale the η-ball geometry only, and η_n is
   computed in the same geometry. They are not canonical.
2. Moment regression on h with cluster-robust covariance; η_n(0.05) = √(χ²_{dim,0.95} λ_max(W^{1/2} Σ̂ W^{1/2})).
3. ker D by SVD (joint Frobenius on (Γ, N′)).
4. **(N-3) Two radii.** η = max(1.05 τ, η_n, 1e-8) for the minimax rule, the intervals and the certificates.
   **η_c = max(1.05 τ, τ + 1e-7 (1 + ‖t̂‖_W), 1e-8) for the point estimate.** The **τ-centre** (Γ_c, N_c) is the
   minimum joint-Frobenius-norm point (‖Γ‖² + ‖N − N_lb‖²) of 𝒮_{η_c}. It is unique and stable. (Reasoned deviation from
   the review's literal suggestion "max-min-eigenvalue point in the τ-ball": that point is not unique, and in W1 smoke tests
   with ill-conditioned bases (poly4, rff6) it ran off along near-null directions of D; the two-stage tie-break we tried
   first failed for the same reason.) If the η_c-ball is numerically empty (τ is itself an SDP value), η_c is doubled, up to
   5 times, and each retry is counted. L_id, zc, the "centre" rule and every identified risk use the τ-centre. The v4.1
   η-centre (max-min-eigenvalue point of 𝒮_η) is kept only as a reported quantity.
5. L_id by KKT; emptiness reported.
6. **(N-8) Solver policy.** CLARABEL first, then SCS (eps 1e-8, at most 20 000 iterations; v4.1 used 1e-9 / 200 000, which
   cost 11 s per failing W1 rff6 pair).
   - "optimal" is accepted.
   - CLARABEL "optimal_inaccurate" is its AlmostSolved status (relative duality gap ≤ 5e-5, feasibility ≤ 1e-4). It is
     counted, and accepted only if no constraint of the returned point is violated by more than 1e-5 (1 + |value|).
     Otherwise SCS is tried.
   - SCS "optimal_inaccurate" is never accepted.
   - A first implementation cross-checked CLARABEL against SCS instead. It made T0(b)/(h) fail, because the unconverged SCS
     value differed by up to 5 %, and was replaced.
   - Completability: if its SDP fails, the residual of the PSD clip of the minimum-norm solution of D(Γ) = t̂ is used. This
     is an upper bound on τ, so it only enlarges η and η_c, and it is counted as `tau_fallback`.
   - A pair whose minimax SDP fails gets the blind rule and is counted as a failure. A W1 basis whose model-level SDP fails
     is scored as blind and counted.
   - All counts (`solves`, `inaccurate`, `inaccurate_ok`, `inaccurate_fail`, `fail`, `scs`, `centre_retry`,
     `tau_fallback`) are written to every unit's JSON and reported.
7. zc: L = K M⁻¹ at the minimum-norm representative of the τ-centre's class modulo ker D (tested: T0(j)).
8. HH lifts as before.

**T0 (gate):** the 13 tests of `test_genkd.py`; re-run on the frozen commit as step 1.

## 3. W1: numerical checks (`w42_w1.py`, `w42_w1_pop.py`, `w42_worlds.py`)

As v4.1 (d = 2, factual n = 20 000, 300 query pairs, truth by 2·10⁵ MC draws per pair, known N = 0.02 I, seeds 10-14),
with these clarifications:
- Worlds NL1, NL2, NL3, NL3b, NL4 (25 units). Bases: 1-D actions lin, poly2, poly3, poly4, rff6; **2-D actions (NL3b, NL4)
  lin2, poly2_2d, poly3_2d, rff6_2d** (total degree 2 / 3; 1 + √2 cos(W x + c) with 6 features). NL3b keeps lin2 only.
  These 2-D bases were never specified before; they are fixed here.
- CV (A-5) as v4.1. Arms: blind, reuse, L_id (τ-centre), minimax, zc, oracle for every basis; **hh_single (rank 4, 20
  restarts, mean) for the lin basis and the CV-selected basis only** (compute; HH enters only N1_acc and reported shares).
- Minimax failures (section 2.1 item 6) are counted per basis and reported; they are expected for rff6, whose identified set
  is very wide (timing, 0.2(c)).

**Population check (HOLD gate)**: unchanged from v4.1 (2·10⁶ draws, stream 20 000 + seed; population mode; CRN truth; 20
batch-means se; gate relerr ≤ max(0.01, 3·se)). Query pairs from stream 30 000 + seed. N1_pop: NL3b-lin2; N4_pop: NL3-poly2.

**Finite-n (N1):**
- n ∈ {20 000, 80 000, 320 000} nested prefixes of one stream per seed (NL3b), shared pairs and truth.
- N1_n: error at 20 000 ≤ 0.03.
- **N1_noise_not_bias** (claim only), all of: N1_pop; the 97.5th percentile of the seed-bootstrap distribution of the
  log-log slope (2 000 resamples of the 5 seeds, seed 31) ≤ −0.25; and error at 320 000 ≤ max(0.01, 3·se_320k).
  **se_320k (N-6, now defined)** = the standard deviation of the seed-bootstrap distribution (same 2 000 resamples) of the
  mean 320k error. This is the finite-n estimation noise, not the population-check se. Stated: with a 1/√n decay from 3.8 %
  the expected 320k error is ≈ 0.95 %, so the criterion is near its tolerance; it is claim-only.
- Reported: squared error on 1/n regression (intercept ≈ bias²).

Other criteria unchanged: N1_acc, N4_n (≤ 0.05), N4_acc (claim either way), N2 (NL1, NL2, NL4: CV basis ≥ lin + 5 in one
world and ≥ max(reuse, 0) + 5 in all three).

## 4. W2: evidence breadth

### 4.1 G2F, primary real-data study (`g2f_core.py`, `w42_g2f.py`, `w42_g2f_analyze.py`)

Data, licence, pairs and mapping as in v4.1 (pair 1 yield × grain moisture; pair 2 yield × plant height; unit =
environment; action = hybrid; m = standardised training mean Silk_DAP; s = LH195 tester code; filters per fold: ≥ 3
training environments, silking present; μ = leave-one-environment-out hybrid main effect within training, full training mean
for test plots; one context bin). Clarified (review §4, ambiguities):
- **Fold assignment** is defined on the sorted list of all 217 environments of `trait.csv`, so pair 1 and pair 2 share
  folds (pair 2 uses the 205 environments where both of its traits exist).
- **One factual plot:** the input plot of hybrid a in a test environment is drawn uniformly at random among a's plots there
  (pair seed); the target is the mean of all n_b plots of a′ there; R_floor = tr N_rep / n_b.
- **Oracle** PSD projection: eigenvalue clip of the full 4 × 4 Γ. **The oracle's noise** is N_or = N_rep +
  PSD-clip(t̂_0 − Γ̂_or,00 − N_rep), its own fitted unshared variance (v4.1 said N_rep; with N_rep only, the privileged
  oracle would over-trust ρ_a whenever unshared variance exceeds replicate noise, which would understate the benchmark
  ceiling; never run, so no result informed this).
- **Bootstrap with zero weight:** an environment whose location or year is not drawn has weight 0 in that resample and
  drops out; resamples with total weight 0 are discarded.
- **Shrunk reuse** exactly L_sr = Ĝ_00(Ĝ_00 + N_rep)⁻¹, Ĝ_00 = PSD-clip(m̂_0 − N_rep), m̂_0 = mean ρρᵀ over training plots.

**Bases:** primary (1, m) (A1 holds); secondary (1, m, s).

**Arms** as in the v4.1 table (PI-UN primary; KN L_id secondary; KN minimax; L_id-UN; PI-UN q = 1; shrunk reuse; reuse;
blind; zc; HH 20 restarts (mean, best-of-4, best-of-20); sec-PI-UN, sec-KN L_id, sec-L_id-UN; ec_ridge, ec × (1, m)
factorial, pi_un_ec (EC arms "not run" if the EC file cannot be downloaded); FA/BLUP oracle), plus the A4 stratified
sensitivity PI-UN (region × year-bin strata, on every 5th pair) and interval widths (every 10th pair).

**Target, metrics, splits:** as v4.1 (500 pairs per test environment; shares with absolute risks; 5 × 5 cross-fitting, fold
seeds 5100-5104, pair seeds 5200 + fold index; LOYO 8 folds, pair seeds 5400 + k; LOLO 45 folds, pair seeds 5500 + k;
cold-start on the 25 folds of pair 1, cold draw seed 5300 + fold, pair seed 5600 + fold, 200 pairs per environment).

**Confirmatory family, pair 1 (gatekeeping, unchanged):** H_G1 R(PI-UN) < R(shrunk reuse); H_G2 R(PI-UN) < R(blind); Holm
at 0.05 (one-sided); H_G3 (non-inferiority to the HH restart mean, margin 1 share point) at 0.05 only after both reject.

**Inference:** Δ = pooled mean per-pair (loss_PI-UN − loss_comparator), negative favours PI-UN; per repetition the 5 folds
are pooled; two-way (location × year) pigeonhole bootstrap, 2 000 resamples, seed 7;
p_r = (1 + #{b : Δ*_b − Δ ≤ Δ}) / (B + 1); reported p = max over the 5 repetitions. Margins (H_G3, H_NI) enter as
Δ − margin × (loss_blind − floor) per pair. Sensitivity: environment-cluster bootstrap.

**Count criteria and G_primary:** unchanged (G_R1 oracle share ≥ 10 in ≥ 20 folds, a sanity condition; G_P1 PI-UN beats SR in
≥ 20 folds and mean share gain ≥ 2; G_P2 share ≥ 5 in ≥ 20 folds).
**G_primary = G_R1 ∧ G_P1 ∧ G_P2 ∧ H_G1 ∧ H_G2**, computed exactly as pre-registered. **After the v4.2 power check it is a claim-level criterion, not a gate** (0.2(b), section 7): the pre-declared consequence of an UNWINNABLE primary and an UNWINNABLE redesign.

**Secondary criteria** (each a claim only; one-sided, unadjusted, labelled secondary): G_LOYO (6 of 8 years), G_LOLO (34 of
45 locations), G2_primary (pair 2), G_KN (KN L_id beats SR in ≥ 20 folds), G_COLD (p ≤ 0.05), G_SEC (≥ 20 folds and
p ≤ 0.05), and three new ones:
- **G_FEAT (N-5):** PI-UN (1, m) beats PI-UN q = 1 in ≥ 20 of 25 folds **and** the two-way bootstrap p ≤ 0.05. The abstract
  may say "the features help" only if G_FEAT passes; otherwise the paper says the benefit is from calibrated shrinkage.
- **G_NONINF (review §3):** R(PI-UN) < R(SR) + 0.02 (R_blind − R_floor), two-way bootstrap p ≤ 0.05. Decided before the v4.2
  power check was run (it is in the rule file).
- **G_HOMOSK (review 2a):** per fold, the unshared variance N(a) = N̂_0 + m N̂_1 + m² N̂_2 is estimated from training data
  as the factual moment coefficients minus D(Γ̂_oracle) (the oracle's unclipped free-Γ fit); the relative variation
  (max − min)/tr N̂(0) of tr N̂(a) over the 5-95 % range of m must be ≤ 0.25 in ≥ 20 of 25 folds. Claim either way; a failure
  becomes the stated limitation that the unknown-noise null space assumes equal noise across actions. Replicate noise by
  maturity tertile is reported alongside.

**Reported** (descriptive): identified-set width; τ-even null-direction contribution and empty-𝓛_id counts in (1, m, s);
symmetric-part mismatch; **the out-of-sample guarantee check** (per fold and rule: observed mean loss vs the training-side
worst case sup_𝒮 [⟨Q̄, Γ⟩ + tr((W̄ + I) N)] − tr N_rep + tr N_rep · mean(1/n_b); replaces v4.1's "asymptotic two-way-cluster
certificates", which are ill-defined because the target's unshared variance is itself unidentified under unknown noise);
the A4 diagnostic and stratified fit; solver counts.

No finite-sample certificate is claimed on G2F. Misspecification (GxE not rank-q in the basis) is stated.

### 4.2 W2-b: simulated parameter-shift cells (`w42_dm.py`)

As v4.1 (cells R-MD, R-GO, F-MD, F-GO, R-NL; disturbances; deterministic replay; folds A 8 000, B 8 000, C 4 000,
evaluation 10 000 × 3, oracle 4 000 two-action episodes; bases lin, linx, quad by 2-fold CV on fold B; seeds 0-4), with
these clarifications fixed now:
- Context H = (qpos, qvel) after the suite's reset; the episode seed seeds the task's RandomState and the parameter draw.
- Every outcome, factual or counterfactual, comes from the same replay function from the saved post-reset state.
- ρ = (y − μ(H, x)) / R_ws, μ clipped to the workspace disc, so ‖ρ‖ ≤ B = 2 deterministically.
- Known noise N = 0. Hence **shrunk reuse equals reuse** in these cells (L_sr = Ĝ_00 Ĝ_00⁺ = I); it is reported as such.
- **Share** = 100 (R_blind − R) / R_blind (floor 0: a deterministic simulator); with v4.1's oracle normalisation the oracle
  share would be 100 by construction and D1 would be vacuous.
- Unknown-noise rules (PI-UN, L_id-UN) are a sensitivity on every 10th evaluation pair.
- Criteria D1, D2, D_NL, D3_vs_hh, D3_determinism unchanged (claims only).

## 5. W3: certificate reliability (`w42_grot.py`, `w42_w3synth.py`, `w42_dm.py`, `w42_cert.py`)

Primary certificate EX-BET (δ = 0.05); secondary EX-CLT, EX-BOOT, EX-EB, EX-HOEF.
Units: GROT cells (8) × fit seeds 5-9 (basis linear in the action, A1 holds, pid = genkd by T0(a)); dm_control cells (5) ×
seeds 0-4 (the W2-b runs). Rules: L_id, centre, minimax, reuse, shrunk reuse (= reuse in GROT and dm_control, N = 0),
blind, hh_lift, zc. Synthetic: gauss, uniform, t3clip (in-model) and misspec; n ∈ {200, 1 000, 5 000, 20 000}; rules L_id
and lift; 1 000 replications; base seed 2000. Coverage event: strict, UCB ≥ measured (population) risk.
Coverage and tightness vs n: synthetic at its 4 n; dm_control at nested n_C ∈ {500, 1 000, 2 000, 4 000}; GROT at 25 / 50 /
100 % of the exchangeable fold-C points (nested prefixes of one fixed random order); the slack split into variance and range
parts is reported.

**Criteria (N-4):**
- **C1 (validity, gate)**, in-model scope **only: GROT units and the in-model synthetic worlds.** EX-BET pooled over GROT
  units × rules ≥ 0.95; every rule over GROT ≥ 0.90; every GROT cell (seeds × rules) ≥ 0.90; synthetic in-model coverage
  ≥ 0.94 in every (world, n, rule). dm_control cells are not in C1: their μ error is a deterministic function of (H, x) and
  violates E[b | H] = 0, i.e. they are outside the theorem's assumptions.
- **C1_dm (claim):** pooled EX-BET coverage at n_C = 4 000 ≥ 0.90 in each of the 4 original dm_control cells. Pass: "also
  held on the simulated cells (outside the assumptions)"; fail: "undercovers on a dm_control cell (μ error)".
- **C1_misspec (claim):** synthetic misspec coverage ≥ 0.94 in every (n, rule) **and** R-NL coverage at n_C = 4 000
  ≥ 0.90 (R-NL moved here from the C1 cell minimum).
- **C2 (tightness; a claim-level criterion after the power check, section 7; it was the FULL vs FULL_LOOSE_CERT gate):** median EX-BET UCB/measured for L_id ≤ 2.0 on the 4 original
  dm_control cells at n_C = 4 000 **and** pooled dm_control coverage there ≥ 0.90 (a tightness claim needs the bound to be
  valid where it is measured).
- C3 (claim): EX-CLT pooled over GROT units ≥ 0.93.
- **I3_adopt (restated, N-10):** I3 is the range-penalised certificate. λ minimises the standard dual objective
  ⟨λ, t̂_B⟩ + η‖λ‖ plus κ log(1/δ)/n_C · r(λ), with κ = 1 and r(λ) = B² max over the action grid of λ_max(W_λ(a)), subject to
  dual feasibility. It is one SDP, with constraints on a 21 × 21 grid and the range [lo, hi] computed on 41 × 41, in GROT and
  dm_control alike; the 41 × 41 constraint grid cost about 130 s per GROT rule (0.2(c)). It is computed for
  every rule of every GROT and dm_control unit. **I3 is adopted iff** its EX-BET coverage over GROT units is ≥ 0.95 pooled,
  ≥ 0.90 for every rule and ≥ 0.90 for every GROT cell, **and** its median UCB/measured for L_id on the 4 dm_control cells
  at n_C = 4 000 is ≤ 0.8 × the EX-BET median ratio there (C_I3_GAIN = 0.20). Claim only; it is evaluated only if C1 holds.

## 6. Thresholds adjacent to go/no-go values (disclosed, not moved)

As v4.1 section 6. New constants: G_FEAT_PASS 20/25 and G_SEC_ALPHA 0.05 (as the other secondaries); G_NI_MARGIN 2 share
points (the size of G_MEAN_GAIN; set in the rule file before the v4.2 power check ran); G_HOMOSK_PASS 20/25 with relative
variation 0.25 (no data seen on it); C_TIGHT_COVER, C_DM_CELL, C_RNL 0.90 (= C_CELL). No threshold was set or moved using any
number from section 0.2.

## 7. Decision table (`decide_v4_2.label_of`, `decide_v4_2.decide`)

**After the pre-declared consequence of the v4.2 power check (0.2(b)), the label depends on two gates only:**
theory_exact = T0 ∧ N1_pop ∧ N4_pop, and C1 (section 5, in-model scope). G_primary and C2 are claim-level criteria.

| theory_exact | C1 | Label | Venue | Paper |
|---|---|---|---|---|
| no | any | **HOLD** | none | No writing. Diagnose (T0 failure = code; population failure with T0 passing = theory or a population-only code path) |
| yes | yes | **NARROW** | a narrower venue, **not** Statistics and Computing | Theory (known-noise identification; unknown-noise bounds) + valid certificate + simulators; G2F descriptive, with the power-check finding and the failed/met primary disclosed in the abstract |
| yes | no | **THEORY_NOTE** | a short-note venue, **not** Statistics and Computing | Identification note; empirical claims dropped |

**Unreachable (pre-declared):** FULL, FULL_LOOSE_CERT, FULL_NO_FS_CERT (`decide_v4_2.UNREACHABLE`): no winnable pre-declared
real-data test exists. The venue commitment (S-10) is unchanged and therefore excludes Statistics and Computing for every
reachable label. Reversing this needs a decision by the author (section 13).

Claims and exclusions: blocks in `decide_v4_2.BLOCKS` (30 criteria). The G2F block always carries the disclosure that G2F is
descriptive and why; it reads G_primary (claim: met / "not met, as predicted"), H_G3, LOYO, LOLO, pair 2 and KN (only after a
met primary), R1, COLD, SEC, G_FEAT (no "features help" without it), G_NONINF and G_HOMOSK. The certificate block reads C2
(tightness, only after C1), C1_dm, C1_misspec, C3 and I3_adopt (only after C1). Unit test (`test_decide_v4_2.py`): every
block × all gate combinations × all values of its criteria; decide = label + blocks on 10⁵ random outcomes; monotonicity in
the gates; every criterion consequential; no claim without its criterion; the descriptive-G2F disclosure always present;
no outcome reaches a FULL label or the primary venue; the N-4 tests (dm and R-NL coverage never gate C1; a dm cell in
`bet_per_cell` is rejected; C2 fails below 0.90 dm coverage); edges of every threshold; the full 2^30 enumeration with
DECIDE_FULL=1.

## 8. Pipeline, runners and freeze manifest

Every runner exists and is hashed in `strengthen/FREEZE_MANIFEST.txt` together with this file, genkd, decide and their
tests (N-9). `w42_run_all.sh` refuses to start unless `sha256sum -c FREEZE_MANIFEST.txt` passes, and records the commit.

| part | runner | analysis |
|---|---|---|
| T0 | `test_genkd.py` | `T0.json` |
| W1 | `w42_w1_pop.py`, `w42_w1.py`, `w42_worlds.py` | `w42_analyze.py w1` |
| W3 synthetic | `w42_w3synth.py` (uses `w3_unit.design_A/g_terms/g_range`, `bounds.py`) | `w42_analyze.py w3` |
| W3 GROT | `w42_grot.py` | `w42_analyze.py w3` |
| W2-b / W3 dm_control | `w42_dm.py`, `w42_cert.py` | `w42_analyze.py sim`, `w42_analyze.py w3` |
| G2F (all variants) | `w42_g2f.py`, `g2f_core.py` | `w42_g2f_analyze.py` |
| merge | | `w42_merge.py` → `decide_v4_2.validate_summary` → `verdict.json` |

Per-unit JSON in `strengthen/out_v42/<part>/`; runners print status and timing only; a part's results are read only after
the whole part has finished.

## 9. Compute budget and run order

Re-derived from the 0.2(c) measurements (4 CPUs, single-thread processes). The EC arms add one SDP per pair (≈ +25 % on
G2F) if the EC file is available.

| part | units | CPU-s / unit (measured basis) | CPU-h | ×2 | ×4 |
|---|---|---|---|---|---|
| T0 on the frozen commit | 1 | 90 | 0.03 | 0.05 | 0.1 |
| W1 population check | 10 | 1 030 | 2.9 | 5.7 | 11.4 |
| W1 finite-n (5 worlds × 5 seeds) | 25 | 200 | 1.4 | 2.8 | 5.6 |
| W3 synthetic (4 worlds × 4 n, 1 000 reps) | 16 | ≈ 330 (go/no-go: 4 min at n ≤ 5 000) | 1.5 | 3 | 6 |
| W3 GROT (8 cells × seeds 5-9, I3 21 × 21) | 40 | 445 | 4.9 | 9.9 | 19.8 |
| dm_control (5 cells × 5 seeds) + smoke | 26 | 450 | 3.3 | 6.5 | 13 |
| G2F pair 1, 25 folds | 25 | 400 | 2.8 | 5.6 | 11.1 |
| G2F pair 2, 25 folds | 25 | 400 | 2.8 | 5.6 | 11.1 |
| G2F LOYO (8 folds, 108 500 pairs) | 8 | 265 | 0.6 | 1.2 | 2.4 |
| G2F LOLO (45 folds, 108 500 pairs) | 45 | 80 | 1.0 | 2 | 4 |
| G2F cold-start (25 folds, 200 pairs per environment) | 25 | 180 | 1.3 | 2.5 | 5 |
| bootstraps, analyses, EC download | — | — | 0.5 | 1 | 2 |
| **total** | | | **≈ 23** | **≈ 46** | **≈ 92** |

Wall time on 4 workers: about 6 h nominal, 12 h at ×2, 23 h at ×4. **Plan for one and a half days.** Code time is spent:
every runner exists (section 8).

**Cost-only rule (unchanged from v4.1, now with switches in the runners):** if the first unit of a part takes > 2× its
estimate: G2F `--pairs 200` (then 100) for all folds of all G2F analyses; dm_control `DM_NEV=4000`; GROT `I3_GRID=11` (constraint grid 21 → 11); W3
synthetic 500 replications (third argument); W1 `W1_NPAIR=150` (the population check is never reduced). Each reduction is
logged in `out_v42/DEVIATIONS.md`.

**Run order** (`w42_run_all.sh`): 0 EC download and README checksums (README licence check blocks publication, not
running); 0b manifest check and commit record; 0c optional rerun of the power check on the frozen commit (`RERUN_POWER=1`,
written to `out_v42/power_rerun/`); 1 T0; 2 W1 population check, then W1; 3 W3 synthetic, then GROT; 4
dm_control smoke, then 25 units; 5 G2F pair 1 → LOYO → LOLO → cold-start → pair 2; 6 analyses → merge (validate) →
decide_v4_2 → `verdict.json` → paper.

## 10. Venue-dependent items

**10.1 Primary target: Statistics and Computing** (the author's choice after the Machine Learning desk rejection). Its
checked requirements are in `JOURNAL_REQUIREMENTS.md` (sn-jnl `[iicol]`, `sn-mathphys-ay`, abstract 150-250 words, 4-6
keywords, Statements and Declarations, data availability with DOI 10.25739/tq5e-ak26, LLM use in Methods; APC terms to be
confirmed). The submission form is read screen by screen (the Machine Learning rejection was a missing Contribution
Information Sheet). The venue does not affect any analysis, criterion or label. **Note:** after the pre-declared
consequence of the power check (section 7), no reachable label is sent to Statistics and Computing; see section 13.

10.2-10.4 as in v4.1 (venue-neutral LaTeX until submission; references verified against publisher records; NARROW and
THEORY_NOTE never go to Statistics and Computing; pre-submission checklist; cover letter states the earlier desk rejections).

## 11. Deviations

As v4.1: a crash fix that does not change the estimand, and the cost rule, are allowed and logged; anything else (threshold,
arm, basis, split, trait pair, rule, seeds after seeing results, a different primary after confirmatory output) is a
deviation, reported in the paper with the pre-registered result first. **Recorded now, before any confirmatory run:** the change of the G2F
gate to "descriptive" is the pre-declared consequence of the v4.2 power check (0.2(b)). It is not a deviation from v4.2, but
it is a post-power-check design change relative to v4.1 and is reported as such in the paper's pre-registration section.

## 12. Changelog v4.1 → v4.2 (every round-2 item)

| ID | Round-2 item | Resolution in v4.2 |
|---|---|---|
| B-1 (partial) | Power check uses a different SR, cannot fail, evaluates at an arbitrary centre, ignores the fold count | Rewritten power check (0.2(b)): pre-registered SR (N-1), plug-in points (A2 and oracle), environment-resampling simulation of the full G2F decision including the 20/25 fold count and the two-way bootstrap (N-2); rule written to a file before the script existed; τ-centre (N-3). Result and consequence in 0.2(b) |
| B-3 (partial) | C1 gates on misspecified dm_control cells | C1 now gates on GROT + in-model synthetic only; dm coverage is the claim C1_dm; R-NL joins C1_misspec; C2 needs dm coverage ≥ 0.90 at n_C = 4 000 (N-4). Tests added |
| S-11 (partial) | W1 rff6/poly4, I3 and the dm_control MLP pipeline not measured | Measured (0.2(c)); budget in section 9 re-derived from measurements; "G2F measured, rest estimated" no longer applies |
| A-2 (partial) | zc untested | T0(j) (N-7) |
| N-1 | Power-check SR is not the pre-registered SR | `g2f_core.Fold` computes L_sr = Ĝ_00(Ĝ_00 + N_rep)⁻¹, Ĝ_00 = PSD-clip(m̂_0 − N_rep); the v4.1 table recomputed with it, old and new both reported (0.2(b) A, B). `g2f_prefreeze.py` keeps its v4.1 content as the record and is superseded by `g2f_prefreeze_v42.py` (noted in its header) |
| N-2 | Rule cannot fail; fold count ignored | New rule (file written first): UNWINNABLE iff the model-based probability P̂ of passing G_primary is < 0.10 (20 environment-bootstrap pseudo-studies of 25 folds each); WEAK if < 0.5. The rule can fail, and it did: **P̂ = 0/20 → UNWINNABLE**. The pre-declared honest redesign (minimax guarantee + non-inferiority, thresholds not lowered) was evaluated in the same run and is also UNWINNABLE (0/20). Pre-declared consequence: G2F descriptive, FULL labels unreachable (0.2(b), section 7) |
| N-3 | Centre far from the estimate | τ-centre: minimum-norm point of the η_c-ball, η_c = max(1.05 τ, τ + 1e-7(1 + ‖t̂‖), 1e-8); η kept for minimax, intervals, certificates. Reasoned deviation from "max-min eigenvalue in the τ-ball" (non-unique, unstable for ill-conditioned bases; seen in W1 smoke tests). genkd, T0(k) |
| N-4 | C1 gates on cells outside the theorem | As B-3. `criteria()`, schema (`bet_per_cell` must hold exactly the GROT cells; a dm cell there raises), tests `test_n4_*` |
| N-5 | G_primary does not test the features | G_FEAT (claim only): PI-UN (1, m) beats PI-UN q = 1 in ≥ 20/25 folds with two-way p ≤ 0.05; "features help" excluded otherwise; wired into decide, tests, enumeration (30 booleans) |
| N-6 | se_320k undefined; tolerance at the noise floor | se_320k = sd of the seed-bootstrap distribution of the mean 320k error (finite-n noise); claim-only status and the near-tolerance expectation stated (section 3) |
| N-7 | zc untested | T0(j): zc = pid zero-skew completion under A1/A2 (exact moments) and invariant to η_n |
| N-8 | optimal_inaccurate accepted silently | Counted. Accepted only as CLARABEL AlmostSolved (duality gap ≤ 5e-5) with constraint violation ≤ 1e-5 (1 + abs(value)); SCS inaccurate is never accepted; otherwise the solve fails and is counted. Failing pairs get the blind rule and are counted. Code: genkd `_solve`, the runners, T0(l) |
| N-9 | Process: runners, dry run, rule file | All runners written, smoke-tested on non-confirmatory settings, hashed in FREEZE_MANIFEST.txt; `w42_run_all.sh` checks the manifest; label-permuted dry run of the bootstrap done (0.2(g)); rule file written before the script. This session cannot commit: the hash manifest plus the first commit are the record |
| N-10 | I3_adopt not restated | Restated in section 5 (scope GROT for coverage, dm_control at n_C = 4 000 for the ratio); `C_I3_GAIN` unchanged |
| N-11 | G2(3b) wording | "d = 2" dropped; the q = 1 condition N_lb ⪯ M/2 (G2(3c)); the equal-noise assumption stated |
| N-12 | Power-check denominator | Corrected in the v4.2 check (⟨Q̄_bl, Γ⟩ + tr(N − N_rep)); the observed shares already have this form because R_blind includes the unshared variance |
| N-13 | Weights depend on selection order | Stated in section 2.1 item 1 and in genkd's header |
| Ambiguities | se_320k; centre; oracle PSD projection; zero-weight bootstrap environments; multiple plots | se_320k (N-6); centre (N-3); full 4 × 4 eigenvalue clip; zero weight drops out, all-zero resamples discarded; input = one random plot of a, target = mean of a′'s plots (section 4.1) |
| Theory 2a | Contribution 2 over-general; equal-noise assumption unstated | Contribution 2 reworded (identified risk is a known-noise object; under unknown noise the minimax rule's risk is bounded, not identified); assumption stated in G2(3b); pre-registered G_HOMOSK check on G2F training data (claim either way) |
| Theory 2b | q = 1 minimax = I/2 only conditionally | G2(3c) states the condition and the scalar formula; T0(d2) tests N_lb = c M, c ∈ {0, 0.3, 0.5, 0.6, 0.8}, and random matrix cases |
| Theory 2c | Gain over SR may be shrinkage, not features | G_FEAT (N-5) |
| §3 primary | Keep PI-UN primary; add non-inferiority as claim-only | PI-UN (1, m) kept as the pre-registered primary test and computed exactly as registered. The v4.2 power check then found it, and the pre-declared redesign, unwinnable. The pre-declared consequence applies: no real-data gate, G2F descriptive, FULL labels unreachable (section 7). KN L_id stays a secondary. G_NONINF added as a claim-only secondary (margin 2 share points), decided in the rule file before the power check ran |
| §3 caveat | Data not virgin | Section 0.3 disclosure: void W2 run scored test outcomes; the power checks used second moments of environments that are test environments in other folds |
| §4 compute | Contention not measured | v4.2 timings were taken under contention (conservative); ×2/×4 columns kept |
| Process point | Runners hashed before step 1 | FREEZE_MANIFEST.txt, `w42_run_all.sh` refuses to run on a hash mismatch |
| (new) | Oracle noise | Oracle uses its own fitted unshared variance N_or (section 4.1); reasoned |
| (new) | dm_control share normalisation | Floor 0 instead of the oracle, so D1 is not vacuous (section 4.2) |
| (new) | SR in N = 0 cells | Equals reuse in GROT and dm_control; reported as such |
| (new) | W1 2-D bases; HH scope | Fixed in section 3 |
| (new) | G2F certificate | "Asymptotic two-way-cluster certificate" replaced by the descriptive out-of-sample guarantee check (section 4.1), because the target's unshared variance is unidentified under unknown noise |
| (new) | I3 objective | The η-term of the standard dual was added to the I3 objective. Without it the SDP is unbounded when t̂ is not completable: all 8 rules failed on the quad basis in the dm_control timing run. Any λ fixed on fold B is valid, so only tightness is affected. GROT and dm_control I3 use 21 × 21 grid constraints with a 41 × 41 range check (measured cost) |
| (new) | Solver policy for inaccurate solves | The first N-8 implementation cross-checked CLARABEL against an unconverged SCS and failed T0(b)/(h). It was replaced by CLARABEL's own AlmostSolved certificate (gap ≤ 5e-5) plus a constraint-violation check. T0 passes, and the power check was rerun with the final policy |


## 13. Freeze status

**Technically ready to freeze.**
- T0 passes on the final genkd (13 tests).
- `test_decide_v4_2.py` passes, and the full 2^30 enumeration: passes (1 073 741 824 outcomes).
- Every runner the confirmatory study needs is written, smoke-tested on non-confirmatory settings, and hashed in
  `FREEZE_MANIFEST.txt` with this file, the rule file, genkd, decide, their tests, the imported `cwk` modules and the data
  file.
- The power check uses a rule that can fail. It was written before the script, and it was applied mechanically.
- The budget is re-derived from measurements.
- Every round-2 item is resolved or rejected with a reason (section 12).

**Code provenance of the power check.** The recorded run (`g2f_prefreeze_v42.json`) used genkd without the `tau_fallback`
branch (section 2.1 item 6), which was added afterwards for W1 bases. That branch runs only when the completability SDP fails;
the power-check run recorded 0 failures, so the frozen genkd reproduces it. `g2f_core.py` changed afterwards only in the EC
branch (an input-path override and missing-covariate filling), which the power check does not execute (light mode). Rerunning `g2f_prefreeze_v42.py` on the frozen
commit (≈ 22 min on 4 CPUs) is the stronger check. It is optional and listed as run-order step 0c.

**What freezing commits to.** By the pre-declared consequence of the power check, the reachable labels are HOLD, NARROW and
THEORY_NOTE. The S-10 venue commitment keeps all of them away from Statistics and Computing. The author asked for
Statistics and Computing and could not be consulted, so this file does not choose between the following; it records them
for the author:
1. **Freeze as is** and send the outcome to a narrower venue. This is the most defensible option.
2. **Revoke the S-10 commitment** for this paper and send a NARROW-type paper to Statistics and Computing. This is a
   disclosed deviation from v4.1. Its risk is the one the Machine Learning editor named: limited evidence of broader
   applicability.
3. **Do not freeze yet.** Design a real-data study in which the features can carry cross-action structure that factual
   second moments identify (for example genomic or pedigree features of the hybrids, or another data set), and give it its
   own power check under the same rule. On G2F with basis (1, m), the oracle itself gains only about 1 share point over
   shrunk reuse (0.2(b)).

Recommendation (not a decision): option 3 if Statistics and Computing remains the target; otherwise option 1.

**Open items that do not block a freeze** (they affect no analysis): the EC file download and the README licence check (run
order step 0); reference verification before `refs.bib`.

**Freezing means** committing this file; `FREEZE_MANIFEST.txt`; `out_v42_prefreeze/` (rule file, power-check JSONs and logs,
T0 log, enumeration log, permuted dry-run size); every script listed in the manifest; and `g2f_prefreeze.py` with its
superseded header. Then record the commit hash at the top of `out_v42/DEVIATIONS.md`; `w42_run_all.sh` does this itself.
