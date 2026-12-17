# Adversarial statistical review, round 3: PREREG_v4_2 and the two UNWINNABLE verdicts

Reviewer role: independent, adversarial, before any confirmatory run. Repo HEAD 8f4fff1, working tree clean before and after (this file is the only write).

**Verdict: ANOTHER ROUND (short).** No analysis result has to be redone. Two items are blocking for a freeze, and both take under an hour: the manifest does not cover every input of the run (B-1), and §0.2/§0.3 of the pre-registration state that no rule was scored on observed outcomes, which v5 (commit 8f4fff1, after the freeze text) has made false (B-2). A third blocker is a decision, not code: the author has not chosen among the §13 options, and `decide_v4_2.VENUE` hard-codes the venue in a hashed file (B-3).

**Both UNWINNABLE verdicts are sound.** I found no bug or design choice that makes PI-UN look worse than it should. My own re-run on a split I chose gives the same picture (section B). The defects I did find in the power-check machinery (S-2, S-3) bias *toward* PI-UN, so correcting them can only lower P̂.

## 0. What I read and ran

Read: REVIEW_prereg_v4_1.md; PREREG_v4_2.md (all); FREEZE_MANIFEST.txt, make_manifest.sh, w42_run_all.sh; genkd.py (all); decide_v4_2.py (all); g2f_core.py (all); g2f_prefreeze_v42.py (all); w42_g2f.py, w42_g2f_analyze.py, w42_merge.py, w42_cert.py; w42_w1.py, w42_w1_pop.py, w42_worlds.py; the evaluation half of w42_dm.py; w42_analyze.py (W1/sim/W3 aggregation); `POWER_RULE_v42_written_before_running.txt`, `g2f_prefreeze_v42.json` and `_run1` JSON, logs, `perm_dryrun_size.json`; v5: `RULE_written_before_running.txt`, `RULE_SHA256.txt`, `NOGO.md`, summary, posthoc diagnostic, `g2f_core_v5.py`, `g2f_prefreeze_v5.py`, and the v5 JSON. I did not read w42_w3synth.py, w42_grot.py or the first 100 lines of w42_dm.py line by line (interfaces and the aggregation code only), nor the proofs.

Run by me:
- `python3 -m pytest -q strengthen/scripts/test_genkd.py strengthen/scripts/test_decide_v4_2.py`: **41 passed, 1 skipped (the 2^30 enumeration), 100 s.** The three CLARABEL "inaccurate" warnings are the ones T0 already reports.
- `sha256sum -c FREEZE_MANIFEST.txt`: **45 of 45 files OK** (the manifest was generated after the last edit of every listed file).
- **Full re-run of `g2f_prefreeze_v42.py` on the frozen code** (4 processes, 1 244 s, output to my scratchpad): verdict UNWINNABLE, P̂ = 0/20, redesign 0/20, and **every numeric field of the JSON equals the recorded `g2f_prefreeze_v42.json`** (0 differences above 1e-6, timings excluded). This closes the provenance worry in M-1.
- Every number in §0.2(b) tables (A), (B), (C) that I spot-checked reproduces from the JSON (medians, folds, p-values; the "means" row 46.3 / 46.1 / 46.2 / 45.8 / 47.1 and sd 10.9 / 16.7 are means over the 20 studies, medians are 47.2 / 47.0 / 47.1 / 47.3 / 48.2).
- My own independent look at the realised-loss question (section B2). It used the 173 fold-0 training environments only, my own split seed, my own implementation of the feature-free ceiling. It is one more look at outcomes of environments that are test environments in other folds. It fed nothing back into the design; disclose it if you want a complete ledger.

## A. Round-2 items: is the fix really there?

| Item | Status | Evidence |
|---|---|---|
| **B-1** power check could not fail | **RESOLVED** | Rule written to a file first (`POWER_RULE_v42_written_before_running.txt`; ordering is mtime-only, see S-1). Rule can fail and did: P̂ = 0/20. Part C resamples environments (`g2f_prefreeze_v42.py:248-275`), refits every rule with the confirmatory `g2f_core.Fold` (`:184-228`), applies the real thresholds and the real two-way bootstrap (`:278-330`). Reproduced bit-for-bit by my re-run. Caveat S-2. |
| **B-3** C1 gates misspecified cells | **RESOLVED** | `decide_v4_2.py:246-247` (C1 = GROT and in-model synthetic only), `:248` (C1_dm), `:249` (C1_misspec incl. R-NL), `:250` (C2 needs dm coverage). `validate_summary` raises if a dm cell is in `bet_per_cell` (`:163-165`). Tests `test_decide_v4_2.py:387, 404`. |
| **N-1** SR ≠ pre-registered SR | **RESOLVED** | `g2f_core.py:161-165` is exactly Ĝ00 = PSD-clip(m̂0 − N_rep), L_sr = Ĝ00(Ĝ00 + N_rep)⁻¹; the confirmatory runner uses `F.rules` (`g2f_core.py:234`). Old SR kept as `shrunk_reuse_old` for the table. |
| **N-2** rule cannot fail; fold count ignored | **RESOLVED** | See B-1. Fold count, 20/25, mean ≥ 2 and p ≤ α are all inside `decide_study` (`g2f_prefreeze_v42.py:278-330`). |
| **N-3** arbitrary centre | **RESOLVED, reasoned deviation accepted** | `genkd.py:248-260` (η vs η_c), `:314-345` (min-norm point of the η_c-ball, retries counted). T0(k) `test_genkd.py:307`. The min-norm point is one arbitrary member of an unidentified class, which is harmless because L_id's risk is invariant on it (T0(b), T0(h)) and every other use is "reported". |
| **N-4** | **RESOLVED** | as B-3. |
| **N-5** G_FEAT | **RESOLVED** | `decide_v4_2.py:202-203`, block text `:339-345`; runner `w42_g2f_analyze.py:118-119` computes `folds_beats_q1` and `p_q1` from the same bootstrap. |
| **N-6** se_320k | **RESOLVED (weak)** | `w42_analyze.py:66` defines it. It is the bootstrap sd of the mean of 5 seeds (126 distinct resamples), so it is biased low and the 0.01 floor in `pop_tol` dominates anyway. Claim-only; see M-3. |
| **N-7** zc untested | **RESOLVED** | T0(j) `test_genkd.py:283`. |
| **N-8** silent inaccurate solves | **RESOLVED** | `genkd.py:55-87` (CLARABEL AlmostSolved accepted only with violation ≤ 1e-5(1 + |v|), SCS inaccurate never accepted, counts in `STATS`, written to every unit JSON). T0(l): 21 506 solves, 73 inaccurate, 0 failures. The gap check is delegated to CLARABEL's status (≤ 5e-5) rather than computed; acceptable. My re-run's PI-UN(1, m) rule differs from I/2 by ≤ 0.04 entrywise, so solver tolerance cannot matter for these verdicts. |
| **N-9** process | **PARTIAL** | Runners written and hashed: yes. Dry run: yes (`perm_dryrun_size.json`), but see M-4. **"Commit the rule file first (a hash is a stronger timestamp than an mtime)": not done.** The first commit containing the rule file (04f2ab0, 17:34) also contains the result JSON; for v5 the same (8f4fff1). See S-1. |
| **N-10** I3 restated | **RESOLVED** | PREREG §5; `decide_v4_2.py:251-254`. |
| **N-11** G2(3b)/(3c) wording | **RESOLVED** | PREREG lines 266-284; T0(d2) `test_genkd.py:201`. |
| **N-12** denominator | **RESOLVED** | `g2f_prefreeze_v42.py:141` (⟨Q̄_bl, Γ⟩ + tr(N − N_rep)); runner side `w42_g2f.py:138` (floor = tr N_rep / n_b per pair). |
| **N-13** weights | **RESOLVED** | PREREG §2.1 item 1, genkd header. |
| Ambiguities (oracle PSD clip, zero-weight bootstrap, one plot, se_320k) | **RESOLVED** | `g2f_core.py:oracle_gamma` (full 4 × 4 clip), `w42_g2f_analyze.py:42` (`ok` drops zero-weight resamples), `g2f_core.py:sample_pairs`. |
| Theory 2a/2b/2c | **RESOLVED** | as above; my round-2 numbers for N_lb ⪯ M/2 hold on G2F (M̂0 − 2N_rep = [[0.297, 0.160], [0.160, 0.715]] ≻ 0, computed from the JSON). |
| §0.3 "not virgin" sentence | **RESOLVED for v4.2, now incomplete** (B-2) | PREREG lines 208-221. |

Other checks that passed:
- **Runner vs spec (G2F).** Fold assignment `g2f_core.py:cf_test_envs` (permutation % 5 on the sorted 217 environments, seed 5100 + rep); pair seeds 5200 + K, 5400 + K, 5500 + K, 5600 + K; cold seed 5300 + K; HH margin 0.01; NI margin 0.02; G_HOMOSK from `het`; p = max over the 5 repetitions; every loss is ‖ρ_b − Lρ_a‖² with the input one random plot of a and the target the mean of a′'s plots; share = 100 (blind − L)/(blind − floor). Signs are right: Δ = loss(PI-UN) − loss(comparator), p = (1 + #{Δ* − Δ ≤ Δ})/(B + 1), small when PI-UN is better.
- **Training-only fits.** `g2f_core.Fold` standardises, filters hybrids, fits m, μ, N_rep, models, SR and the oracle on training environments only; test plots enter only through the one input plot and the target mean. I found no train/test leak in the confirmatory path.
- **Decision code.** `label_of` is a function of two gates, `UNREACHABLE` labels cannot be produced, `gatekeep` and `holm` are right, NaN p-values do not reject, `validate_summary` fails loudly, `criteria` matches the spec thresholds. The 2^30 enumeration log is consistent with the hashed `decide_v4_2.py` (mtime 15:40, enumeration finished 17:30).
- **Run script refusal.** `w42_run_all.sh:12`: `sha256sum -c ... --quiet || { ...; exit 1; }` under `set -euo pipefail`; it does refuse on a mismatch or a missing file. It does not detect an unlisted file (B-1) or an unclean tree (M-2).

## A2. New problems

### BLOCKING

**B-1. The manifest does not hash every input of the run.** A freeze should make a silent change of an input impossible.
- `results/cwk/data/*.npz` (the 24 GROT collection/population/development arrays, 2 GB, gitignored: `.gitignore:233`). They are loaded by `experiments/paper_common.py:48-77` and gate C1 (label) through 40 GROT units. §0.3 relies on "the evaluation population is the one the W3 go/no-go used". Nothing proves it. They are neither in the manifest nor in git, so a regenerated array (different numpy/torch) would pass the check.
- `results/cwk/CALIBRATION.json`, read by `cwk/cells.py:41-47` with `except Exception: return default`. If the file is missing or unreadable the GROT cells silently take other parameters. It is in git but not in the manifest.
- The upstream simulator repository `/home/user/cwm_upstream` (commit 5c84bba, `cwk/upstream.py:8`), overridable by the environment variable `CWM_UPSTREAM`. Present and at the right commit now (I checked `git rev-parse`), but not hashed and not recorded.
- Package versions on which T0 tolerances and the "inaccurate" counts depend: numpy 2.5.3, scipy 1.18.1, cvxpy 1.9.4, clarabel 0.11.1, scs 3.3.2, torch 2.15.0+cpu, scikit-learn 1.9.1, mujoco 3.11.0 / dm_control (installed). Not recorded.
- The recorded power-check output (`out_v42_prefreeze/g2f_prefreeze_v42.json`, logs, `decide_full_enum.log`, `T0_full.log`) is not hashed; only the rule file is.
- *Fix (about 30 min):* add to `make_manifest.sh`: `sha256sum results/cwk/data/GROT_*.npz results/cwk/CALIBRATION.json`, the `git rev-parse HEAD` of `/home/user/cwm_upstream` plus a `git status --porcelain` empty check, `python3 -m pip freeze` (or the versions above) written to a hashed `ENV_VERSIONS.txt`, and the output JSONs and logs of `out_v42_prefreeze/`. Make the `_cal` fallback raise instead of returning a default. In `w42_run_all.sh` add `[ -z "$(git status --porcelain)" ]` and a check that `$CWM_UPSTREAM` is unset or equals the recorded path.

**B-2. PREREG_v4_2 §0.2/§0.3 is no longer true, and the freeze text omits the v5 look.**
- PREREG lines 35 and 215: "No rule was scored against an unpermuted / an observed confirmatory test outcome." The v5 go/no-go (commit 8f4fff1, after the v4.2 commit) computed **realised** losses ‖ρ_b − Lρ_a‖² of PI-UN(1, m), SR, PI-UN q = 1 and blind on pseudo-test environments (`g2f_prefreeze_v5.py:132-146`, mode `real` in `decide_study`). Those are the fold-0 training environments, i.e. test environments of the other folds (about 80 % of all 217), 40 pairs each. The v5 summary reports PI-UN(1, m) − SR in this REAL mode (median +0.10 share points, unresampled study −0.3). That is scoring the pre-registered primary on observed outcomes, even if it is the unlabelled-fold side.
- v5 also read genotype PC structure and its association with hybrid mean silking before its rule (NOGO "Disclosures" lists it, v4.2 does not).
- Consequence for the paper: the G2F secondary p-values and the claims G_NONINF, G_FEAT, G_HOMOSK are no longer from untouched outcomes, and a referee who reads the repository history will find this.
- *Fix:* add a §0.2(i) "v5 go/no-go (after this text was drafted)" listing the REAL-mode realised losses, the genotype-only exploration and the NO-GO conclusion; change lines 35 and 215; regenerate the manifest (PREREG is hashed). Update §13: option 3 has now been tried and returned UNWINNABLE.

**B-3. Venue decision is open and structurally locked.** `decide_v4_2.py:77-79` writes "NOT the primary target venue (Statistics and Computing)" into `VENUE`, a hashed file; PREREG §10 and §13 say the author "could not be consulted". Freezing as is commits to a narrower venue; taking option 2 after the freeze requires editing a hashed file (a visible deviation). The venue string has no analytical content.
- *Fix:* the author decides before freezing. Recommended: delete the venue coupling from `decide_v4_2` (keep the label), record the venue as a human decision in §10 and in `DEVIATIONS.md`, regenerate the manifest. See section C.

### SERIOUS

**S-1. "Rule written before results" rests on file mtimes only.**
- I checked consistency, and it holds. v4.2: rule 14:56:30, first smoke JSON 14:59:17, recorded JSON 16:05:20; v5: rule 17:42:08 (`RULE_SHA256.txt` 17:42:08, 4 ms later), `g2f_core_v5.py` 17:43:00, smoke 17:44:22, result JSON 18:32:36; the logged 2 880 s run time puts the start at about 17:44:36, after the script's last edit at 17:44:10. Nothing contradicts the narrative.
- But `git log` shows the first commit containing either rule file is the one containing its own result (04f2ab0 at 17:34; 8f4fff1 at 18:37). The hash file was written by the same hand at the same moment as the rule. Round 2 asked for a commit first (N-9); the text says "this session cannot commit", yet both commits exist. An mtime can be set with `touch`.
- I cannot upgrade this to verified. The right statement is "consistent with file times, not independently anchored".
- *Fix:* say that in §0.2(b) and in the v5 NOGO; for any further rule, `git commit` (and push, or `git tag`) the rule file alone before the script exists.

**S-2. Resampled pseudo-studies contain duplicate environments that leak and break clustering. Direction: favours PI-UN; cannot flip the verdict.**
- `g2f_prefreeze_v42.py:248-262` (and `g2f_prefreeze_v5.py` the same) copy a resampled environment e as `e#0`, `e#1`, … into the *training* set as separate environments.
- (a) `g2f_core.py:102-112` computes the leave-one-environment-out hybrid mean excluding only `e#0`'s own rows, so it includes the exact copy `e#1`: the training residual contains its own outcome, so training ρ is under-dispersed relative to test ρ.
- (b) `g2f_core.py:130, 155`: duplicates are separate clusters, so the cluster-robust covariance, and hence η_n, is understated.
- Evidence of the bias: median PI-UN − SR gain is +0.16 in the 20 resampled studies against −0.91 in the unresampled study 0 (fold sd 10.9 against 5.8 as well).
- Both effects make PI-UN (almost I/2) relatively better and SR (calibrated to the understated second moments) relatively worse. P̂ is therefore an over-estimate. The conclusion is unchanged (the unresampled study already fails: 7/25 folds, p = 0.73).
- *Fix:* for informational completeness, resample test environments only and keep one copy of each training environment, or merge copies before fitting. Mention in §0.2(b).

**S-3. η_n uses environment clusters although §0.2(g) shows environment-cluster inference is anti-conservative on G2F.** `g2f_core.py:130, 155` pass `env_code` as the cluster; §0.2(g) reports that an environment-cluster bootstrap over-rejects about 5× because location effects dominate (sd_loc 0.20 against sd_env 0.13). Hence the "95 % identified set" radius, the interval widths, and the G_GUAR-type bound reported on G2F are not 95 % statements. This does not affect any gate (G2F is descriptive; a smaller set only favours PI-UN). *Fix:* use location (or two-way) clusters for η_n in G2F, or say in the paper that η_n is a heuristic radius there.

**S-4. After the redesign no empirical gate remains; the label is close to certain.**
- Label = T0 ∧ N1_pop ∧ N4_pop (software and algebra self-consistency under common random numbers) and C1 (certificate coverage in simulations the authors designed). NARROW is then almost the only outcome: the W3 go/no-go already covered 280/280.
- C1's pooled and per-rule coverage mixes rules whose bound is trivially met (blind, reuse = shrunk reuse in N = 0 cells, hh_lift) (`w42_analyze.py:131-135`); per-rule ≥ 0.90 lets a rule miscover twice the nominal 5 %; GROT units are 5 fit seeds on one fixed evaluation population per cell, so the 40 units per rule are not independent draws (§0.3).
- Not a defect in the logic; it means the label carries little evidence. *Fix:* say so in §7; decouple venue from label (B-3); report coverage per non-trivial rule and treat the pooled number as descriptive.

### MINOR

**M-1. Recorded JSON was produced by older script versions.** `g2f_prefreeze_v42.py` (mtime 16:36), `genkd.py` (16:17), `g2f_core.py` (16:37) are all newer than the JSON (16:05:20). The text discloses genkd and g2f_core; it does not mention the script. **Closed by my re-run: identical output.** Run step 0c yourself before freezing and add the JSON to the manifest.

**M-2. `w42_run_all.sh`.** Step 0 (EC download, README checksums) is a comment, not code; the EC file is optional, unhashed and its path overridable (`g2f_core.py:20`), so EC arms may exist for some folds and not others. No clean-tree check. The manifest does not protect `w42_run_all.sh`'s own caller. *Fix:* see B-1; hash the EC file when fetched and fail if it appears mid-run.

**M-3. N1_noise_not_bias.** Slope check uses the 0.975 bootstrap quantile (`w42_analyze.py:67`, two-sided 95 %), the decide comment says one-sided 95 %. Bootstrap of 5 seeds is coarse. Claim-only; the 320k tolerance is the 0.01 floor.

**M-4. The permuted dry run checks the bootstrap on a synthetic additive Gaussian/t3 null** with variance components taken from permuted-label loss differences (PREREG 0.2(g)); it does not reproduce the heterogeneous, skewed paired differences of the real fold (my check: per-fold PI-UN − SR ranges from −7.3 to +5.6 share points). One-sided size 0.030 at 0.025 with 1 000 simulations (Monte Carlo se 0.005) is compatible with nominal. "The two-way bootstrap holds its size" is a statement about that null. Eight year-clusters is small. Since G2F no longer gates, this is low risk.

**M-5. §6 vs §0.2(b):** line 469 says G_HOMOSK was set with "no data seen on it"; line 128 reports the quantity on training environments (0.58, threshold 0.25). Its failure is known. Likewise G_primary, G_FEAT and G_NONINF are pre-known fails (P̂ = 0 each). Label them as such so a reader does not take the pre-registered claims as tests that could have gone either way.

**M-6. P̂ resolution.** "UNWINNABLE iff P̂ < 0.10" with 20 pseudo-studies means 0/20 is compatible with P up to about 0.14. Say "P < 0.15".

**M-7. §13 wording.** "Technically ready to freeze" should read "ready after B-1 to B-3".

## B. Audit of the two UNWINNABLE verdicts

### B1. Is there a bug or design choice that makes PI-UN look worse than it should?

I went through each hypothesis in the brief.

| Hypothesis | Finding |
|---|---|
| Wrong comparator | SR is the pre-registered Ĝ00(Ĝ00 + N_rep)⁻¹ (`g2f_core.py:161-165`); it assumes all non-replicate variance is shared (A2). That makes it near-optimal when A2 roughly holds (oracle: unshared trace 0.23 against shared 1.2). It is a strong comparator, not a wrong one. |
| Loss scale / standardisation | Both traits are divided by the training sd (`g2f_core.py:Fold`), the loss is the unweighted sum over the two traits, identical for every arm. Nothing arm-specific. |
| Test/train mix-up | None in `g2f_core.Fold`, the runner or the power check, except the duplicate-copy leak S-2, which flatters PI-UN. |
| Noise estimate | N_rep is the pooled within (environment, hybrid) deviation with dof weights (`g2f_core.py:131-141`), unbiased. N_lb = N_rep is the only honest lower bound. |
| Solver tolerance | 73 of 21 506 solves inaccurate, all accepted by a feasibility check; rerunning with the older solver policy changed nothing at 1e-6 (the two JSONs agree to 7 digits in medians). PI-UN(1, m) is within 0.04 of I/2 entrywise in my re-run. |
| Sign error | None found in Δ, p, share, G_GUAR (checked in the confirmatory and power-check code). |
| Pseudo-study resampling destroying structure | It does, mildly (S-2), in PI-UN's favour. Unresampled study 0 gives −0.91 (v4.2) and −1.35 / −2.99 (v5 MODEL / REAL) with 7 / 10 / 4 of 25 folds. |
| η choice making PI-UN conservative | Not the cause. With basis (1, m) and unknown noise, ker D contains (−E00 ⊗ Z, Z) for every symmetric Z, so Γ00 and N′ are not separately identified **even at η = 0**: the set contains Γ00 = 0, and the q = 1 minimax is I/2 by T0(d)/(d2). PI-UN(1, m) can differ from I/2 only through the m-dependence, which the data lack (oracle m-block traces 0.006 and 0.035). No choice of η could let it beat an A2-assuming rule. The only way for a factual-only rule to beat SR is an extra identifying assumption. |

So PI-UN(1, m) ≈ I/2 by theory, and SR > I/2 whenever A2 is roughly right. The verdict is about the data and the comparator, not a defect.

### B2. My own re-run

On the 173 fold-0 training environments (the 44 fold-0 test environments untouched), **my own** random 5-fold split of those environments (seed 424242), `g2f_core.Fold(light=True)` for the fit, 60 pairs per pseudo-test environment (10 380 pairs), realised losses, shares against blind with the same floor:

| rule | pooled share | minus SR |
|---|---|---|
| blind | 0 | |
| reuse | 41.3 | −14.1 |
| **shrunk reuse (SR)** | **55.5** | 0 |
| I/2 | 53.0 | −2.4 |
| **PI-UN (1, m)** | **53.3** | **−2.15** (two-way bootstrap se 3.1) |
| privileged oracle (1, m) | 56.8 | +1.33 (se 1.4) |
| **my own feature-free best constant L\*** (cross-hybrid LS, no features) | 57.1 | **+1.64** (se 1.1) |

Per fold, PI-UN − SR is −5.6, −1.1, −0.1, −7.3, +5.6. PI-UN beats SR in 1 of 5 folds. Mean |L_PI-UN − I/2| is 0.02-0.04 per entry. This agrees with the authors' numbers (MODEL and REAL) and shows that the pre-registered G_P1 (mean gain ≥ 2 and ≥ 20/25 folds) is out of reach of any factual-only rule, and nearly of the privileged oracle on random splits. Two caveats for fairness:
- The oracle's gain over SR is about 1-1.6 in resampled studies but 2.2-3.1 in the unresampled study 0 (v5 JSON), so "the ceiling is below 2" is too crisp; "around 2, with a fold-to-fold sd of 5" is accurate.
- Fold-to-fold heterogeneity of the PI-UN − SR difference is ±6 points, so an NI margin of 2 is not testable with 217 environments: my bootstrap se of the pooled difference is 3.1. The v4.2 and v5 H_NI failures (p ≥ 0.19 / 0.22) are a power fact, not a bug.

### B3. Were the rules written before the results?

See S-1: consistent with file times (all of them checked), not independently anchored. The two rules are written in the right order relative to every output file; the v5 rule includes a logged edit (SR placebo replaced by the q = 1 placebo) made before any code. I found nothing that suggests a rule edited after the result, and nothing that could prove it was not.

### B4. Defects that could flip a verdict

**None found.** S-2 and S-3 favour PI-UN, so removing them lowers P̂. Where the NOGO text over-reaches:
- "No S&C-worthy confirmatory real-data design exists" holds for a *superiority or non-inferiority* primary on G2F that a factual-only rule must win. It does not hold for every real-data claim (section C).
- "Weather / soil / EC covariates: not applicable" is untested rather than inapplicable (EC arms are in v4.2, never run because the EC file is absent). It is unlikely to help: SR uses the factual plot of the same environment, which dominates an EC-predicted environment effect.
- P(G_alt) = 0 is a statement about margin 2 with se about 3.

## C. Is there an honest design left for a Statistics and Computing submission?

**Not a superiority claim on G2F, and none that I can pre-register honestly on this data:** every G2F environment has been used in a pre-freeze look (v4.2 part C, v5 REAL); the mechanism (no cross-hybrid structure beyond a common effect, an unidentified shared/unshared split under unknown noise) does not depend on the features tried.

**What remains honest (my recommendation: take 1 + 2 together):**
1. **Re-scope to a computational/identification paper** and revoke S-10 as a disclosed deviation (B-3). S&C does not require a real-data win; it asks for a method, an algorithm, software, evidence of correctness and a real-data illustration. Content: the kernel-of-D theory, the SDP bounds, the certificate, the genkd software with T0 and the failable population checks, W1/W3/dm_control (where N = 0 is known, so the known-noise identified-risk rule is the right object). The venue choice after seeing UNWINNABLE must be stated as post hoc.
2. **Present G2F as a pre-specified negative/descriptive case study**, stating what was found: PI-UN (1, m), PI-UN with genomic features, SR and the oracle are within 1-3 share points; the identified set contains "no shared disturbance"; the rule is calibrated shrinkage; A2-assuming rules are near the ceiling because unshared variance is about 20 % of non-replicate variance. That is a real finding about when factual second moments identify transport.
3. **A failable, informative real-data validity test that is not a superiority test**: the coverage of the *known-noise* identified-risk interval (A2 interval) for the realised transported loss on G2F. It can fail (A2 fails whenever unshared variance is positive, and §0.2(b) says it is) and its failure is informative (it quantifies the A2 violation and shows why the unknown-noise bound is the only valid statement). It needs its own written-first rule, a failability check on training data, and a commit before running, and it must not be picked *because* its outcome is known; state that its likely failure is the point.
4. **A new dataset** is the only route to a real-data superiority claim, and only if factual second moments vary strongly along the features (so ker D does not swallow Γ00) and A2 is plausible. None is in hand (MIT push unusable, Omnipush offline, IHDP/ACIC d = 1). A new dataset needs its own rule file, committed first, with a ceiling analysis (oracle minus SR on training data) before any threshold such as "+2 points" is chosen; the "+2 points and 20/25 folds" thresholds were set in v4 without a ceiling analysis, which is the root cause of both UNWINNABLE verdicts.
5. **Not viable:** a non-inferiority margin that the data can pass (it would be chosen because it passes; the real margin needed is about 6 points); a fold-stability gate (already seen twice, NOGO table); more PCs or kinship features (the mechanism predicts failure and the rule forbids a second primary).

**Risk I cannot remove:** an editor may repeat the Machine Learning editor's "limited evidence of broader applicability". The real-data section would be a negative benchmark. Whether S&C accepts that is a judgement about the paper's computational contribution, not about statistics.

## D. Action list before freezing

1. B-1: extend the manifest (npz, CALIBRATION.json, upstream commit, package versions, output JSONs); make `_cal` raise; clean-tree and upstream check in the run script; regenerate.
2. B-2: add the v5 look to §0.2/§0.3, fix lines 35 and 215, update §13; regenerate.
3. B-3: author decides the venue; remove the venue coupling from `decide_v4_2.py` if option 2; regenerate and rerun both test files.
4. S-1: state "consistent with file times, not anchored"; commit rule files first from now on.
5. S-2, S-3: note in §0.2(b) (direction: favours PI-UN; no effect on the verdict) or fix and rerun the 22-minute check.
6. M-1 to M-7: wording and one script edit each.

After 1-3 the freeze is reasonable; none of 1-6 needs a new confirmatory run.
