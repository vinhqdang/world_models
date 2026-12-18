# REVIEW_r5: results audit of paper_sc/main.tex and online_resource_1.tex after the confirmatory run

Scope: main.tex (967 lines), online_resource_1.tex (230 lines), main.pdf text, figures fig5-fig8 (PNG), against
strengthen/out_v44/{verdict.json, summary*.json, DEVIATIONS.md, T0.json, logs}, strengthen/out_v42/{summary_*.json, per-unit files
in dm/, grot/, w1/, w3s/}, out_v44/scale/*.json, PREREG_v4_4.md, decide_v4_4.py, plot_sc_results.py, git history. About 190 numbers
were checked, including every number in the abstract, introduction and conclusion. Several were recomputed from per-unit files.
No file other than this one was written; nothing was committed.

## VERDICT: MAJOR

Almost all numbers trace to the outputs. The failures are concentrated in three places:

1. The dm_control certificate rows (text, Table 4, Fig. 6 and OR1 Table S2) use the wrong unit and attribute failures to the wrong rule.
2. The abstract and introduction overclaim or omit the pre-known / post hoc status of the real-data results.
3. Several claimed items from verdict.json are missing from the prose, or are stated without the caveat the verdict requires.

None of this needs new computation. It is text and table repair. Apart from item 1, the numerical content of Sections 5.2-5.4, 5.6 and 5.7 is correct.

---

## BLOCKER

### F1. dm_control certificate coverage: wrong unit, wrong rule, wrong variant row (Section 5.5, Table 4, OR1 Table S2)

Locations: main.tex L597 ("pooled coverage is 0.969 (31 of 32 units)"; "cell F-GO covers 0.875"; "on R-NL it is 0.800 at n_C=2000"), L606 (Table 4 caption: "dm_control rows: L_id at n_C=4000 (the last row is the range-penalised variant)"), L616-621 (Table 4 rows), OR1 L122 (Table S2 caption "for L_id") and L143, L146.

What the numbers actually are. `summary_w3x.json: dm_cover_4000, dm_cover_by_cell, rnl_cover` are computed by `w42_analyze.py::dm_cov`. That function averages over every certified rule in the unit (8 rules: L_id, centre, minimax, reuse, shrunk_reuse, blind, hh_lift, zc). It does not average over L_id alone. I recomputed from `out_v42/dm/*.json`:

- 0.96875 = **155 of 160 (unit, rule) pairs** (4 cells x 5 seeds x 8 rules). It is not "31 of 32 units". Nothing in the data has 32 units.
- F-GO 0.875 = 35 of 40 pairs. The 5 failures are minimax (seeds 0, 1, 3), reuse (seed 1) and shrunk_reuse (seed 1). **L_id covers 5 of 5 seeds in F-GO** and 20 of 20 on the four non-NL cells. Fig. 6 shows this correctly (dm row L_id = 1.0, minimax = 0.85).
- R-NL "0.800 at n_C=2000" is also across 8 rules (32 of 40). L_id on R-NL is 5 of 5 at 2000 and 0 of 5 at 4000. The 0.000 at 4000 is right for L_id.
- Table 4 row "dm_control, variant, pooled: 1.000 / 1.20". The 1.20 is the dm median ratio (`i3.median_ratio_lid`, 20 units, correct). The **1.000 is the GROT pooled coverage** of the variant (`i3.pooled`, computed from the GROT cov list). On dm_control the variant covers 155 of 160 = 0.969, the same as the base certificate. I recomputed this from `cert[*].i3.bet`.
- The Table 4 rows R-MD, R-GO, F-MD, F-GO mix an all-rule coverage with the L_id-only median ratio in one row, while the caption says L_id. Row "pooled (32)" is wrong as above.

Required correction:

- Say either "coverage over the eight rules x 20 units (160 certificates)" with F-GO = 35/40, or recompute per rule.
- State that the five F-GO misses are minimax and reuse certificates, not L_id.
- Move the variant coverage 1.000 to a GROT row, and report 0.969 for the variant on dm_control.
- Correct "31 of 32 units".
- Correct OR1 S2 to match.

The verdict claim "certificate undercovers on at least one simulated dm_control cell" stays true across rules. The paper's causal gloss "where the mean-model error violates E[b|H]=0" is the verdict's wording but is untested. Add "presumably".

Also L595-597 reads as if L_id undercovers at F-GO. Because the misses are in minimax/reuse, "the certificate is valid but loose" (not_claimed) should not be paired with "L_id undercovers" anywhere.

---

## MAJOR

### F2. Intro/abstract overclaim a pre-transport diagnostic and omit its descriptive, post hoc status (L115, L135, L716, L745, abstract L105)

- L115: "a diagnostic that tells the analyst, before transport is attempted, when factual data cannot help". verdict.json lists the ceiling as "descriptive", derived from pre-freeze looks, with min tr Gamma_00 = 0 "a post hoc v5 diagnostic". L716 itself says the diagnostic "was not pre-registered as a method". The introduction promises a tool; the evidence is one descriptive look at one data set. Replace with a descriptive statement ("and a descriptive ceiling diagnostic on the case study").
- L135: "a descriptive ceiling computed from training data before any transport shows little headroom". This is wrong for the confirmatory number. The 1.7 share points (L716, L745) is the mean over 25 folds of `oracle_share - sr_share`, both realised shares on test pairs (`summary.json g2f.pair1.folds`; recomputed 1.69, range -0.68 to 4.08). It is not a training-side quantity. Only the pre-freeze 0.8-1.3 / 2.2-3.1 numbers are called training-side by the verdict. L716 mixes the two without saying which is which.
- L745: "These diagnostics ... can be computed before transport is attempted" is not true of the 1.7. State: "The pre-freeze headroom estimates (0.8-1.3 share points) were computed before transport. The confirmatory 1.7 uses realised fold shares."
- Abstract: "a descriptive ceiling shows little headroom". Keep "descriptive". Add that the numbers are post hoc / from pre-freeze looks, or drop "ceiling".

### F3. "Pre-known fail" is not disclosed where the superiority failure is first announced (abstract L105, intro L135, discussion L745)

verdict.json: G2F superiority is "a pre-known fail: power check 0 of 20 pseudo-studies". Abstract, introduction and conclusion all say only "the pre-registered superiority criterion ... was not met". A reader will take this as a real test outcome. Section 5.7 (L659, L665) and Table 5 do disclose it. Add "(a pre-known fail: 0 of 20 pseudo-studies passed in a pre-freeze power check)" to the abstract in a few words, and a clause to L135 and L745. The abstract has about 2 spare words, so trim elsewhere.

### F4. Abstract understates the certificate result and its failures (L105)

verdict claims include "certificate undercovers ... validity is conditional on the model": misspecified-loading coverage 0.915 / 0.005 / 0.000 at n = 1 000 / 5 000 / 20 000, and R-NL L_id 0 of 5 at n_C = 4 000. The abstract says "only population and certificate claims are made" and "a betting construction turns it into a finite-sample certificate whose validity does not depend on the identified set". Nothing states that empirical coverage held only in model and failed under misspecification. "Only population and certificate claims" also omits the scalability claim. Suggested sentence: "Coverage held on the in-model simulations and failed when the loading left the fitted basis."

Also, the TRU sentence "Realised losses there exceed the known-noise prediction" lacks the verdict's two qualifiers: the excess is not attributed to unshared variance (misfit not excluded), and known-noise identified-risk statements are not supported on these data.

### F5. Claimed items in verdict.json that are not stated in prose (Section 5.7)

- "G2F: the known-noise identified-risk rule beats shrunk reuse in at least 20 of 25 folds (descriptive; valid only under A2, which the TRU test examines)". It appears only in Table 5 as "G_KN_secondary: 23 of 25 folds", with no subject. A reader cannot tell what is counted. Add a sentence: K-N L_id beats shrunk reuse in 23 of 25 folds (mean share 54.6 vs 53.9), descriptive, and valid only under A2, which TRU rejects (`summary.json g2f.pair1.kn_beats_sr_folds = 23`).
- "G2F: A1-failing basis (1,m,s) does not beat shrunk reuse (reported)". The prose is silent. Table 4/5 only show G_SEC "0 of 25 folds; p = 0.95" and the arm means 47.3 / 49.4 / 46.2. Add a sentence.
- Table 5 rows G_LOYO "2 of 8 years" and G_LOLO "25 of 45 locations" do not say what is counted. They count PI-UN share > shrunk-reuse share, with no 2-point margin (`decide_v4_4.py` L365-366). Say so.

### F6. Parameter-shift cells: exact zeros hide that L_id equals the blind rule (L629, Table 6, Fig. 7, OR1 S6)

For F-MD and R-NL, cross-validation chose the quadratic basis in all 5 seeds (`out_v42/dm/*.json: best = 'quad'`). A1 fails, so L_id = {0}, which is the blind rule: share 0.0 with sd 0.0. R-MD and F-GO chose quad in 1 and 2 of 5 seeds. L629 reports "0.0 (0.0)" and "average 16.8 points above a single restart" without saying that two of five cells are the blind rule by construction. The same applies to NL1/NL4 "0.0 %" cross-validated shares in 5.3. Add one sentence.

L629 also leads with the positive comparison. L_id is below blind on F-GO (-10.6) and below the oracle everywhere; the paper gives both, but the "16.8 points above a single restart" is an average that includes the blind-collapsed cells. Under "reported without claims" this is acceptable once the clause above is added. The data also show that the minimax rule and the zero-skew completion are better than L_id on R-MD, R-GO, F-MD (minimax: 14.8, 19.0, 9.7 vs L_id 9.7, 15.3, 0.0; `summary` per-seed shares). A referee reading Fig. 7 will ask why the paper's own rule loses to its minimax rule. Either mention it or add the minimax arm.

---

## MINOR

### F7. Run record: "Five starts" but four are described; Code availability omits the run commit (L547, L759, OR1 L84)

- Section 5.1, OR1 and DEVIATIONS.md describe starts 1, 2, 4 and 5 and an intervening container replacement. The "third start" is never described. DEVIATIONS item 3 is the container replacement, not a start. Either say "the third start is the replacement/rebuild" or renumber "four starts". The caller says five; text is consistent with DEVIATIONS but a reader will ask.
- Section 5.1 L547 and OR1 are mutually identical and agree with DEVIATIONS.md (commit c595767, manifest passed, 230 entries, 24 regenerated GROT arrays, 4 CPUs). Checked: manifest has 230 entries; `git diff --name-only d2cef6f c595767` lists only paper_sc/, scripts/{fastsdp,bench_fastsdp,plot_sc_results,restore_env,test_fastsdp}.py, out_v42/out_v44 partial outputs and aborted_v44_start4/, none in the manifest.
- **Code availability (L759)** says only that "the confirmatory run is bound" to d2cef6f. It must also say the run was started from c595767, which differs from d2cef6f only outside the manifest, and that partial outputs were committed periodically during the run (the repository history has about 20 such commits).
- Repo inconsistency (not the paper): `strengthen/aborted_v44_start4/README.md` says the fourth start was "at the frozen commit d2cef6f"; DEVIATIONS and the paper say 844860e. Fix the README.
- "no analysis output was read" (L547): the aborted archive contains `summary_w1.json` and `summary_w1pop.json` (the latter byte-identical after reformatting to the final one). Reword to "no result was inspected; the summaries were written automatically".

### F8. KNCOV pair-2 count differs from verdict.json and the coverage rule is not stated (L728, OR1 Table S5 L193)

Paper (and OR1 S5): pair 2 blind interval covers 24 folds, one above. verdict.json `KNCOV_counts_pair2`: covered kn_lid / shrunk_reuse / blind = 25 / 25 / 25, lid_above 0. The registered counter (`decide_v4_4.py::kncov_event`) widens each interval by 1.96 se of the realised loss. The paper's 24/1 uses the raw interval (raw: blind 24, 1 above, consistent with `summary_kncov.json`). The mean width 0.79 is also the raw width. State which definition is used. Preferably report the registered (widened) counts and note that raw width plus widening is wider. As written, the text contradicts the decision file's counts for pair 2.

### F9. Table/figure naming, unreferenced figures (Figs 5-7), internal keys in the prose

- Figs 5, 6 and 7 are never cited in the text (`\ref{fig:finite-n}`, `\ref{fig:coverage}`, `\ref{fig:dm}`: 0 occurrences). Cite them in 5.3, 5.5 and 5.6.
- Table 4 uses `pi_lsym`, `pi_centre`, `pi_minimax`, `zc`; the text says L_id, L_c, L_o, zero-skew; Fig. 6 says L_id, centre, minimax, zero-skew. Use one set.
- Code keys appear in prose: FINITE_N, N1_n, N1_noise_not_bias, C1_strict, H_G1, G_HOMOSK, `kn_lid`, etc. S&C readers will find this mechanical. Define each criterion once in words and keep the keys in OR1.
- "v4.2", "v5", "genomic basis in v5" (L659) are internal version labels with no definition in the paper.
- "G2F" is used without being defined (first use L659). The Table 5 row G_primary "PI-UN beats shrunk reuse in 6 of 25 folds" has a requirement of "gain >= 2", which is a different count from the 6 (0 folds with gain >= 2). Say "0 of 25 folds with gain >= 2".

### F10. Pair 2 uses 205 environments (L657)

PREREG_v4_4 L256: pair 2 uses the 205 environments with both traits. The text says 217 environments and does not distinguish. One clause.

### F11. Fig. 8 legend vs text; Fig. 5 tolerance line

- Fig. 8 legend reads "PI-UN (unknown noise, q = 1)". PI-UN is the basis (1, m) rule (q = 2); the q = 1 rule is a separate arm (`pi_un_q1`, mean 51.70 vs 51.67). `plot_sc_results.py` L338 plots `un_share`, i.e. PI-UN. Fix the legend. The caption does not mention that the right panel also shows a PI-UN - shrunk reuse histogram.
- Fig. 5 draws "pop. tol. NL3b 1.55 %" next to the n = 320 000 point. The tolerance used for N1_noise_not_bias at 320 000 is pop_tol(se_320k) = max(1 %, 3 x 0.27 %) = 1.0 % (the text L559 says 1.0 %). The 1.55 % is the N1_pop tolerance. Label the lines separately or draw 1.0 %.

### F12. Section 5.2 worlds sentence (L554)

"five two-dimensional worlds with smooth nonlinear loadings and known noise are built so that the assumptions hold" is not true of NL1, NL2, NL4 (nonlinear loading outside the linear basis; used for finite-n/CV only). Only NL3b (linear basis) and NL3 (quadratic) enter the population check. Rephrase: "two of five worlds are used for the population check". This is the verdict's "worlds built so that A1/A2 hold" claim; it applies only to those two.

### F13. Section 5.3 cross-reference (L558)

"The comparisons with the zero-skew completion, Hildreth-Houck restarts and cross-validated bases are reported in Online Resource 1 without claims". OR1 has no table of those comparisons (only the definitions in S3). The numbers are in 5.3 itself. Fix the sentence or add a table.

### F14. TRU paragraph does not state that the direction of the effect was seen before freeze (L724-730)

"a look at realised losses during protocol review" is listed among the pre-known looks (L663), but the TRU paragraph and the label A2_EXCESS_DETECTED are presented without it. The abstract does say the environments had been seen. Add one clause: the sign of the excess was visible in that look; the pre-registered part is the test and its margin.

---

## NIT

- N1. L595: the sentence "The gain-rotation units are five fit seeds times eight cells ..." appears twice in the same paragraph (also at L594). "every gain-rotation cell covered at least 1.000" is tautological; say "all".
- N2. L595: "median ratio ... at most 2.37 for every non-trivial rule (criterion 3)" refers to GROT only, but Table 4 lists dm rows R-GO 3.17 right below. Say "on the gain-rotation units".
- N3. Header comments L6-20 (RESULT placeholders, "blinded", label variants, FIG_ stubs) are stale. Delete before submission. L8-9 still say the benchmark "is run only after the confirmatory run" (fine, but stale wording).
- N4. L597 "described as valid but loose there" sits next to a sentence on undercoverage. "valid" should be "valid under the model assumptions".
- N5. Colour: Fig. 6 colours green = centre rule, Fig. 7 green = HH single; the plot_sc_results.py docstring claims "same arm, same colour in every figure". In Fig. 7 the blind reference (light blue) is close to the oracle blue.
- N6. Fig. 7 axis text and panel titles use internal labels ("D1 threshold", "identification cells (D1-D3)", "D_NL"), which are not defined in the main text. Figure is "reported without claims" yet draws a pass threshold.
- N7. Fig. 8, right panel: x-range extends to 10 with no data above 5; the legend sits tightly above the dashed histogram; "+2 registered" label overlaps the dashed outline.
- N8. Tight abstract: 248 words by a LaTeX-stripped count (limit 250). Any addition from F2-F4 needs equal cuts. Candidate cuts: "(a spectrahedron)", "closed-form when that dimension is one", "for estimated moments the reduction brackets the statistical programs".
- N9. L554 "estimated 2-8 % probability" is correct to PREREG L418 ("0.2 % to 8.5 %"). OK, but say "probability of a false failure".

---

## Substance for S&C (referee view)

1. **Contribution.** The identification theory, the computation (null space, SDPs, fibre reduction) and the betting certificate are a clear contribution to computational statistics. The empirical section does not currently carry weight for any of them: the finite-n gate failed (8.1 % error at n = 20 000, slope bound -0.16 versus -0.25 required), the certificate is conservative (ratio about 2), and the only real data set returns a negative result. I recommend the abstract and the discussion say plainly that the contribution is theoretical and computational, with empirical checks of correctness (population check, exact tests, scalability) and of conditional certificate coverage.
2. **The failed finite-n gate needs one paragraph of diagnosis.** At n = 20 000 the NL3b error is 8.1 % (3.1 % at 320 000), and the slope CI does not exclude a slow rate. Proposition 3(c) (rate eta^{1/2} when C2' fails) is the likely mechanism, and kerD has dimension 3 in NL3b (`kerD_dim: 3`). A sentence tying the result to that proposition, or saying that it is untested, would help.
3. **Coverage 1.000 with median ratio about 2.** The GROT coverage is 40 correlated units per rule with every bound conservative. Such coverage says the bound is valid on these designs, not that it is calibrated. The paper states "not independent draws"; add that 1.000 is the expected result for a conservative bound.
4. **Negative case study framing is acceptable** once F2-F5 are fixed. Strengths: pre-known fails and the post hoc interpretation are disclosed in Section 5.7, and "Scope" says what is not concluded. The TRU result is the main positive finding of the case study. It says the known-noise statement (A2) fails on these data, and the unknown-noise rule collapses to shrinkage. The paper should say in the discussion that on the one real data set tried, neither rule offers a gain over calibrated shrinkage, and the main object of the paper (known-noise identified risk) is not supported there.
5. **Writing.** Section 5 reads as a ledger: code names, "pre-known fail", "reported without claims" and "descriptive" recur about ten times. Group the disclosures once at the start of 5.7 and Section 5.1 and drop the repetition from captions. The 5.7 results paragraph lists about 15 numbers in a row; move the secondary ones to the table.

---

## Numbers verified as correct (source in brackets)

- Abstract: 248 words (stripped count). Intro: "3.2 times" = 6.40 / 2.00. Fig. 1 caption values 2.00/1.60/6.40 and 0.80/0.64/2.56, Example 1 (recomputed).
- Section 5.1: 230 manifest entries and 24 GROT arrays (FREEZE_MANIFEST_v4_4.txt); Python 3.11.18, NumPy 2.4.6, SciPy 1.17.1, CVXPY 1.9.4, Clarabel 0.11.1, SCS 3.3.2 (ENV_VERSIONS.txt); CPU 2.30 vs 2.10 GHz, nproc 1 / 4 CPUs (DEVIATIONS.md, ENV_CPU.txt); commits c595767, d2cef6f, 844860e, dece9cb exist and match the roles in the text; EC arms not run.
- 5.2: 14 tests, 66.1 s, OK (logs/T0.log); NL3b signed -0.29 %, se 0.52 %, mean abs 0.75 %, tolerance 1.55 %; NL3 +0.02 %, se 0.05 % (summary_w1pop.json, verdict N1_pop_tol); "2-8 %" (PREREG L418).
- 5.3: 8.1 / 6.6 / 3.1 %; se 0.27 %; slope CI -0.163, point -0.350; shares 97.2 / 89.5 / 97.2 / 59.0 (reuse, recomputed from w1/NL3b_s*.json); NL3-poly2 2.2 %, 0.0, 78.0; NL1/NL2/NL4 cv 0.0/0.1/0.0, lin -1.9/86.6/85.7, reuse -11.4/80.8/62.7; 1.0 % tolerance = max(0.01, 3 x 0.00267). Oracle not computed on NL3b (not in w1 files).
- 5.4: 51 cells, failure 0 everywhere; 1062 pairs (51 x 2 replicates x 10 for the P10 cells + sweeps), all valid, dual gap in [-1e-5, 1e-3]; median gap -3.9e-10, range -3.1e-8 to 2.3e-7 (recomputed from out_v44/scale); SCS 559/560 and 559 truth-in; 28.6 s at n = 64; Table 3 values (0.008 ... 28.61); log-log slope 3.1; set-up 25-30 s (d16q4 cells 25.1-30.1 s); sweep 0.86 / 4.2 / 14.9 s.
- 5.5 (GROT/synthetic/asymptotic): pooled 1.000, per-rule and per-cell 1.000; median ratios 1.90 / 2.20 / 1.17 / 2.37; synthetic min 0.999 (uniform, n = 20 000); one g-exceedance (t3clip, n = 200, L_id, 1 of 1000 reps; `w3s/t3clip_n200.json`), zero on GROT and dm; misspec L_id 0.915 / 0.005 / 0.000; asymptotic pooled 0.925; dm median ratio 2.54, per-cell ratios 1.43 / 3.17 / 2.76 / 1.10; variant ratio 1.20.
- 5.6: Table 6 and OR1 S6 (all means and seed sd recomputed from out_v42/dm/*.json: 19.2, 9.7, -57.8, -16.6, -17.7 (23.3), etc.); mean difference to single restart 16.75; "3 of 4 cells" sd statement.
- 5.7: all primary numbers: 51.7 (45.8-56.6), 53.9 (44.1-62.5), 55.6 (48.1-62.3), gain -2.23, 6/25 folds, 0 folds by >= 2, p = 0.80 / 0.0010 / 0.78, Holm-adjusted 0.0020, oracle >= 10 in 25/25; pair 2 54.8 / 59.5, 3/25; Table 4 all 32 means; fold ranges; Table 5 outcomes (G_LOYO 2/8, G_LOLO 25/45 (threshold 34 = ceil(0.75 x 45)), G_KN 23, G_COLD 0.80, G_SEC 0 and 0.95, G_FEAT 9 and 0.75, G_NONINF 0.61, G_HOMOSK 1/25, G_R1 25/25); homoskedasticity 0.58 (fold 0), mean 0.52, range 0.16-0.89, 24 of 25 above 0.25; headroom 1.7 (-0.7 to 4.1); TRU 0.134, se 0.030 / 0.042, lower 0.065, CI [0.052, 0.216], blind -0.009 (0.237), pair 2 0.132 / 0.030 / 0.083; KNCOV pair-1 25/25/25, width 0.79, implied tr U median 0.19 (pair 2: 0.20, OR1 S5); "excess of about 0.28" and "width about 0.8" as in verdict.
- Conclusion: 1.000 / 0.999 / 28.6 s / 1.7 as above.
- OR1: Tables S1, S3 (all 32 entries), S4 pair 1, S5 (TRU), S6 match the summaries. S4 pair 2 blind 24/1/0 is see F8; S2 is see F1. OR1 "158 units, 48 + 3 sweep Clarabel cells, 28 SCS cells" matches out_v44/scale (102 Clarabel + 56 SCS units).
- Verdict label strings COMP_POP_ONLY/A2_EXCESS_DETECTED used consistently; no residual label variants, no "placeholder"/"planned"/"will" text in the body apart from the allowed FAST_speedup box (main L591, OR1 L50) and the Zenodo todo; no undefined references in main.pdf.
