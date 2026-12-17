# Adversarial statistical review, round 4: PREREG_v4_3 (HEAD 9423e1d)

Reviewer role: independent, adversarial, before any confirmatory run. This file is the only write; nothing committed or pushed.

**Verdict: ANOTHER ROUND (short, under two hours, no analysis to redo).** All seven round-3 blockers/serious items are fixed in substance and the KNCOV process claim checks out. One item blocks a freeze: the pre-registered decision function emits claims that contradict the label table in PREREG §7 (N-1). Two further items should be fixed in the same pass: the freeze commit is not yet what §13 says it is (N-2), and two of the three label gates cannot fail in practice and the text does not say so (N-3).

## 0. What I ran and read

Read: REVIEW_prereg_v4_2.md; PREREG_v4_3.md (all); FREEZE_MANIFEST_v4_3.txt; make_manifest_v4_3.sh; w43_run_all.sh; decide_v4_3.py (all); the head, tail and test list of test_decide_v4_3.py; w43_kncov.py, w43_kncov_synth.py, w43_merge.py, w43_analyze_extra.py (all); KNCOV_RULE_v43.txt; kncov_synth.log and verdict JSON; `git show 9423e1d -- cwk`; the NOGO.md correction; the erratum banner on PREREG_v4_2.md; `w42_w1_pop.py`; `out_v5_gonogo/g2f_prefreeze_v5_summary.txt`.

Run:
- `python3 -m pytest -q test_decide_v4_3.py test_genkd.py`: **36 passed** (23 + 13), 118 s, single thread.
- `sha256sum -c strengthen/FREEZE_MANIFEST_v4_3.txt`: **143/143 OK**. `git status --porcelain`: clean. `git ls-remote origin`: main = 9423e1d.
- `W43_CHECK_ONLY=1 bash strengthen/scripts/w43_run_all.sh`: "all refusal checks passed (EC arms: not_run)", exit 0.
- **Re-ran synthetic KNCOV study B_00 with the final `w43_kncov.py`** (1 process, 387 s): every numeric field equals the recorded JSON (max abs difference 0, criteria identical). This closes the "script edited at 19:27, after the first output at 19:21" worry empirically, not just by the disclosure.
- Recomputed per-scenario centre-based implied tr U from the 30 JSONs: means A 0.018, B 0.180, C 0.061 match PREREG §4.3; the quoted [min, max] over studies do not (N-9).
- Exercised `decide` on a THEORY_NOTE outcome (N-1).

## A. Round-3 items: are they fixed?

| Item | Status | Evidence |
|---|---|---|
| B-1 manifest | **FIXED** | `make_manifest_v4_3.sh:21-54` lists 24 GROT arrays (`:51`, count check `:56-57`), CALIBRATION.json (`:50`), v4.2 and v5 recorded outputs (`:21-23`), ENV_VERSIONS and UPSTREAM_PIN (`:24-25`), all runners, modules, `cwk/*.py` (19 of 19) and `experiments/paper_common.py`. `_cal` now raises (`git show 9423e1d -- cwk`: `OSError/ValueError → RuntimeError`); every `_cal` call site sees an existing file with the key set, so behaviour is unchanged. `w43_run_all.sh:34-47` refuses on dirty tree, manifest failure, foreign `CWM_UPSTREAM`, upstream commit or dirt, package drift (live `pip freeze` equals ENV_VERSIONS: passed), unhashed EC file. End-of-run manifest re-check at `:96`. Residual gaps in N-2, N-5, M-3. |
| B-2 v5 look disclosed | **FIXED** | PREREG §0.2(i) (lines 67-78), §0.2(j), §0.3 (lines 96-108), G_HOMOSK correction (§6), erratum banner on PREREG_v4_2.md (verified in the diff), NOGO.md correction section (verified). The REAL-mode numbers match the v5 summary file (PI-UN(B5) − SR −1.84 median, oracle − SR +0.79). |
| B-3 venue | **FIXED** | `decide_v4_3.py:98` `VENUE_NOTE` constant; no label coupling; S-10 revocation recorded as a post hoc deviation (§11.1) with its reason. |
| S-1 anchoring | **FIXED for KNCOV; stated as unanchored for v4.2/v5** | §0.2(b), NOGO correction. See A1 below. |
| S-2 duplicate environments | **DISCLOSED, not rerun** (acceptable: direction favours PI-UN, unresampled study already fails). §0.2(b). |
| S-3 η_n heuristic | **DISCLOSED** (§2); KNCOV uses two-way/location clusters. |
| S-4 label evidence | **PARTIAL** | C1 restricted to non-trivial rules (`decide_v4_3.py:~331-334`), FINITE_N promoted. But see N-1, N-3: label semantics are inconsistent and two of three gates are near-certain passes. |
| M-1 .. M-7 | **FIXED** (wording and hashes). M-6 "P < 0.15" present; M-3 percentile wording present. |
| NOGO over-reach | **FIXED** (correction appended, scope statement `G2F_SCOPE` in decide). |

### A1. Was the KNCOV rule committed alone, before its script?

- `git show --stat b4e3e71`: one file, `strengthen/out_v43_prefreeze/KNCOV_RULE_v43.txt`, 106 lines, 19:12:09 UTC.
- `git log --follow` for `w43_kncov.py`: first (and only) commit is 9423e1d, 20:17:18. The file also appears nowhere else in history, so no script predates the rule in git.
- File times are consistent: rule mtime 19:12:05 (4 s before the commit); `w43_kncov_synth.py` 19:13:57; first synthetic output A_00.json 19:21:24; `w43_kncov.py` last edit 19:27:27 (disclosed "output naming only"; my B_00 re-run shows the final script reproduces the recorded numbers exactly).
- The tree copy of the rule is byte-identical to b4e3e71 (`git diff` empty; SHA-256 `97b386e5…28f5` equals the value in PREREG §4.3).
- Limits, which should be stated once in §0.2(k): git proves the rule *commit* precedes the script's *commit*, not the script's creation; "pushed alone" rests on commit order, not on the remote's push log. This is the best available anchor and is adequate.

### A2. Did "NOT ADOPTED" follow the rule exactly?

Yes. Rule §5: adopt iff (i) A: valid and pass in ≥ 8/10, (ii) B: valid, not pass, above in ≥ 8/10, (iii) valid ≥ 8/10 in A and B. Verdict JSON: (i) 10, (ii) 0, (iii) 10 and 10, so not adopted. `kncov_synth_verdict.json` is produced by `w43_kncov_synth.verdict()` which implements exactly this; `decide_v4_3.KNCOV_ADOPTED = False` and a test pins it to the recorded JSON. No threshold, Z, radius or rule changed; the extra reported quantity (centre-based implied tr U) is disclosed as deviation 5. My spot recomputation of the table matches except the study ranges (N-9).

## B. New problems before freeze

### BLOCKING

**N-1. Claims contradict the label table; the pre-registered decision function would emit them.**
PREREG §7 says COMP_NO_CERT is "without the certificate claims", COMP_POP_ONLY is "population-level identification claims only (no finite-n accuracy claim)", THEORY_NOTE is "empirical claims dropped". But `decide` concatenates **every block for every non-HOLD label** (`decide_v4_3.py:~567-576`), and `_blk_cert` (`:~517-545`), `_blk_w1_acc` and `_blk_sim` emit their positive claims regardless of the gates.
- Evidence: I ran `decide` with C1_strict False, FINITE_N False, theory_exact True (the example summary with `bet_pooled_nt = 0.5`, `relerr_n20k = 0.2`). Label `THEORY_NOTE/CASE_DESCRIPTIVE`, **29 claims**, including "A1-failing basis … identified risk within 5 % at n = 20 000", "certificate coverage also held on the simulated dm_control cells", "certificate coverage held in the misspecified-loading world", "asymptotic exchangeable certificate approximately calibrated", all D-cell and G2F claims.
- The unit test checks "decide = label + blocks", "no claim without its criterion" and monotonicity of the *label*; it never checks label-versus-claims consistency, so 36 green tests do not catch this.
- Why it blocks: the decision function is hashed and cannot be corrected after the first run without a visible deviation; the label is what the paper's scope will follow.
- *Fix:* gate the blocks by label. `_blk_cert` claims (including C1_dm, C1_misspec, C3_clt) only if C1_strict; `_blk_finite`, `N1_n`/`N4_n` claims only if FINITE_N; for THEORY_NOTE emit only `_blk_core` and the case-study disclosure. Add a test "no claim mentioning a gate-dependent topic under a label that excludes it" (e.g. enumerate gates × block outputs and assert the exclusion list contains it instead). Regenerate the manifest.

### SERIOUS

**N-2. The freeze commit is not what §13 describes; a clean clone fails the manifest.**
- `git ls-files --error-unmatch` shows **7 listed `.log` files and `strengthen/ext/g2f/trait.csv` are untracked** (gitignored `*.log`): `out_v42_prefreeze/{ABORTED_first_run_unread,T0_full,decide_full_enum,g2f_prefreeze_v42,g2f_prefreeze_v42_run1_prev_solver_policy}.log`, `out_v5_gonogo/g2f_prefreeze_v5.log`, `out_v43_prefreeze/kncov_synth.log`. §13 says they "must be added with `git add -f`"; 9423e1d did not. (It is a to-do, not a defect, but the freeze has not happened until it is done.)
- `trait.csv` is hashed but not tracked and §13 lists only the GROT arrays as "stay local". State trait.csv as local-only (DOI download) and keep its hash.
- `w43_run_all.sh:32` (`git status --porcelain`) cannot see ignored files, so the "clean tree" check does not cover them; the manifest covers their content, but a clean clone would fail `sha256sum -c` at the missing files with the message "manifest failure", which is correct but not informative.
- *Fix:* `git add -f` the 7 logs; amend §13 to name trait.csv; after the freeze commit, run `W43_CHECK_ONLY=1` once from a fresh clone with the GROT arrays and trait.csv copied in (this is the only test of the "clean clone verifies" claim).

**N-3. Two of three label gates are near-certain passes, and the text does not say so.** §6 lists pre-known *fails*; it does not list pre-known passes, so a reader takes the label as a three-way test.
- **theory_exact** = T0 ∧ N1_pop ∧ N4_pop. T0 passes today (13 tests). N1_pop has been run at full size: `out_v42_timing/w1pop/NL3b_s950.json` records relerr 0.0074, se 0.0029 against the tolerance max(0.01, 3 se) = 0.01. The pop check compares the code with a Monte Carlo truth using the **same random draws** (`w42_w1_pop.py` steps 3-4, common random numbers) in a world built so that A1/A2 hold; it tests the code against its own model. Probability of failing on seeds 10-14: a few per cent, essentially a bug detector. (N4_pop, NL3-poly2, has no full-size record I could find; unknown.)
- **C1_strict**: the W3 go/no-go covered 280/280 on the same fixed GROT evaluation populations (only the 5 fit seeds are new), and the certificate is loose (median ratio 1.74), so coverage is easy. Failing needs at least 3 misses in some cell's about 20 (unit, rule) pairs. A vacuous bound would pass the gate too.
- **FINITE_N** is the only gate with real uncertainty: the seen error is 3.8 % at n = 20 000 vs the 3 % threshold, and the rescue route needs the 320 000 error ≤ 0.01 (3.8 %/4 ≈ 0.95 %, plus population bias about 0.6 %), plus a 3-point slope bound from 5 seeds. It shares N1_pop with theory_exact, so the gates are not independent.
- Consequence: the label evidence is FINITE_N alone, plus a bug detector. §7's "does the label carry evidence" paragraph is honest about no real-data gate, but not about this.
- *Fix (text, no code):* add a "pre-known passes" row set to §6 (theory_exact, C1_strict, with the numbers above) and say in §7 that the label is mostly descriptive of the software state. Optional code: add a vacuity guard to C1 (e.g. C2's median ratio ≤ C_TIGHT or report "valid but loose" as a label qualifier).

**N-4. Claims list in §1 and the decide text over-reach on G2F.**
- §1 item 5 lists as "claimed as new … a negative real-data case study (G2F), pre-specified: … SR near the privileged-oracle ceiling (oracle − SR about 1 share point …); the identified set contains 'no shared disturbance'". The ceiling numbers come from pre-freeze looks (model-based power check, v5 REAL, the reviewer's re-run), and "min tr Γ_00 = 0 over the identified set" is the v5 **post hoc** diagnostic. Only the *design* is pre-specified; the interpretation is post hoc. The confirmatory run's own tests of the ceiling are R1_oracle (≥ 10 points) and the descriptive arms.
- Item 3 claims "measured coverage and tightness" of the certificate; tightness (C2) is a claim-only criterion and a failed one in the go/no-go sense (median ratio 1.74 against a factor-2 bound is OK, but it is not a gate).
- Items 1-2 (theorems) are gated only by T0 and the population check; §13 still lists "the proofs' internal review pass" as open and non-blocking. For a paper whose headline contributions are the kernel-of-D theory and the identification ⇒ SDP bound ⇒ certificate chain, an unreviewed proof is the largest uncovered risk, and it is not covered by any gate.
- *Fix:* reword "pre-specified" to "pre-specified design, post hoc interpretation" where the numbers come from looks; complete the proof review before the freeze or make it a declared limitation in §13.

**N-5. KNCOV claim text misleads when valid ∧ pass.** `_blk_kncov` (`decide_v4_3.py:~468-473`) says "A2 is not contradicted at this resolution (contrary to the pre-registered expectation)" with the tag "the pre-freeze synthetic check did not support adopting". The synthetic check showed more than that: the test covers 25/25 folds in 10/10 studies even at G2F-sized A2 violation (B), so a "pass" carries **no information**; §6 says so ("likely pass (no power)"), the decide text does not. Writing "A2 is not contradicted" into the paper from a test with no power is a false negative statement. *Fix:* when not adopted, replace the three outcome sentences by a single one: "interval coverage is not informative about A2 on G2F-sized violations (interval width about 0.8 loss units vs excess about 0.28)", and report the centre-based implied tr U as the descriptive quantity. (Positive: §4.3 does state this itself.)

### MINOR

**N-6. Stale output reuse.** Runners skip an existing unit JSON (`w42_g2f.py:42`, `w42_grot.py:83`, `w43_kncov.py` "exists") and the cleanliness check excludes `out_v42/` and `out_v43/` (`w43_run_all.sh:32`). Neither directory exists now, so no current risk. Add `[ -z "$(ls -A $O2 $O 2>/dev/null)" ] || die` (or an explicit RESUME flag logged to DEVIATIONS.md).

**N-7. Run-script refusal logic.** It does refuse correctly on every case I could test without editing the tree (it passes now, and the code paths for dirty tree, upstream commit, upstream dirt, `CWM_UPSTREAM`, package drift, unhashed EC file, unpushed commit are straightforward). I did not provoke the negative paths (that would modify files). Weak points: the `origin/main` check uses the local remote-tracking ref (stale ref accepted); upstream dirtiness ignores gitignored files; the T0 gate prints "HOLD (diagnose)" and `exit 1`, so a failure leaves no verdict.json (acceptable, but then the label HOLD is not a recorded output; write `{"decision":"HOLD"}` to `out_v43/verdict.json`).

**N-8. Manifest completeness.** Complete for the files imported by the runners (I checked the import closure: genkd, bounds, w3_unit, w42_*, w43_*, decide, cwk/*, paper_common, g2f_core are all listed). Not hashed: BLAS/LAPACK build and CPU model (numpy/scipy results can differ at 1e-12, which matters for CLARABEL "AlmostSolved" counts but not for any gate), the Python binary itself (version string only), `.gitignore`. Record `numpy.show_config()` and the CPU model in ENV_VERSIONS.txt for the paper's reproducibility statement; low value for the freeze.

**N-9. §4.3 table ranges.** The "centre-based implied tr U, mean [min, max] over studies" column: my means match (0.018, 0.180, 0.061); my per-study ranges (A [0.011, 0.027], B [0.169, 0.194], C [0.055, 0.066]) differ from the text (A [−0.005, 0.047], B [0.151, 0.213], C [0.029, 0.086]). Either the table aggregates differently (per fold? pooled reuse loss?) or a transcription slip. State the definition or correct the numbers. It does not change the verdict.

**N-10. FINITE_N / theory_exact share N1_pop,** and the slope bound uses a 5-seed bootstrap (126 distinct resamples). §3 says so. Fine.

**N-11. KNCOV claims "failable on real data".** Under the non-adoption result it is not; §4.3 says so, but the heading of §4.3 still reads "failable real-data validity test". Rename to "real-data interval check (descriptive; no power against a G2F-sized violation)".

### Do the claimed contributions match what the gates test?

| Claimed | Tested by | Gate? |
|---|---|---|
| 1, 2 theory | T0 (exact-arithmetic identities), N1_pop, N4_pop; proofs not reviewed | theory_exact (near-certain pass) |
| 3 certificate validity | GROT coverage (non-trivial rules), synthetic coverage | C1_strict (near-certain pass; certificate loose, 1.74) |
| 3 certificate tightness | C2 | claim only |
| 4 software + finite-n | T0, FINITE_N | FINITE_N (real) |
| 5 G2F negative case | descriptive arms; interpretation post hoc | none |

The gates test software and certificate-coverage self-consistency; they do not test the paper's main empirical claim (transport is identified or useful on real data), which is by design absent.

## C. Venue viability and what would strengthen it

**Honest assessment.** With no real-data gate, this is a computational/identification paper with synthetic and self-built simulator evidence plus one negative real-data case study. Statistics and Computing accepts methods with software and demonstrated computation; it does not require a real-data win. The defensible pitch is "when are cross-action counterfactual second moments identified from factual data, how to bound and certify the risk, and an honest negative application". The weaknesses an editor or referee will raise:
1. d = 2 traits and small bases: the SDP is tiny, so "computation" is thin.
2. The only real data are negative and every environment has been looked at before the freeze (disclosed).
3. The simulators are the authors' own; the certificate is loose (ratio 1.74) and validity is shown on fixed evaluation populations.
4. Utility: the minimax rule under unknown noise is I/2 (q = 1) and shrunk reuse is about the oracle on G2F; a referee will ask what the method is for.
My estimate: a credible submission, but desk-rejection risk remains substantial (the earlier Machine Learning desk rejection used "limited evidence of broader applicability", which applies again). It becomes defensible if the paper is sold as theory + software + a diagnostic, not as a method that wins.

**What would most strengthen it, ranked by value / effort (none needs a new G2F outcome look):**

| # | Action | Value | Effort | Notes |
|---|---|---|---|---|
| 1 | **Finish the proof review of G1-G5** before the freeze and list which statements are classical (duality, minimax) vs new | High | 1-2 days | The contributions are theorems; at present no gate covers them. |
| 2 | **Reframe the G2F negative result as a method: a pre-transport "ceiling / identifiability diagnostic"** (oracle − SR on training data, min tr Γ_00 over the identified set, A2-excess estimate = centre-based implied tr U) | High | Low (already computed) | Turns "it did not win" into "here is how to know in advance, and the identified set contains no shared disturbance"; it is the lesson of two UNWINNABLE verdicts. |
| 3 | **Scalability study of the SDP and L_id on synthetic problems**: time and failure rate vs d (2 to 20), basis size r, number of query pairs, solver (CLARABEL vs SCS); exploit the product reduction; report the 73/21 506 inaccurate solves | High for S&C | 2-4 days, synthetic only | Directly answers "computational contribution is d = 2". No outcome data; run after the freeze, not gated. |
| 4 | **Package genkd** (pip-installable, documented API, T0 as CI, a vignette that regenerates a paper figure, Zenodo DOI, pinned environment) | Medium-high | 2-3 days | S&C weighs software; also makes the reproducibility story (manifest, upstream pin) concrete. |
| 5 | **Powered A2-violation test with its own rule**: cluster-bootstrap CI for the centre-based implied tr U (it recovered U in the synthetic check: 0.18 vs about 0.16) with a fresh synthetic size/power check (new seeds), rule committed alone first, run only inside the confirmatory run | Medium-high | 1-2 days | It gives the only failable, informative real-data statement ("known-noise intervals mis-state risk by tr U = x, CI") and it follows the rule-first discipline. Must be committed before the freeze run; do not tune on the seen synthetic JSONs. |
| 6 | **Second public dataset with a ceiling analysis first** | High if headroom exists, otherwise a second negative | 1-3 weeks | Requirements: multi-environment, multi-action (genotype/treatment) data with replicate plots and varying factual second moments along features; candidates are other multi-environment crop trials (wheat/barley/soy multi-site trials) or other multi-environment panels. Procedure: licence check; rule file committed alone; compute oracle − SR and min tr Γ_00 on **training data only**; pre-register a margin below the measured ceiling before any test-environment outcome; analyse only if headroom exists. This is the only route to a real-data superiority claim and would avoid the root cause of both UNWINNABLE verdicts (thresholds set without a ceiling analysis). |
| 7 | Vacuity guard for the certificate (tightness qualifier in the label, a naive-bound comparator) | Medium | Low | Prevents "valid but vacuous" from passing C1. |
| 8 | More simulator worlds / misspecification sweeps | Low-medium | Medium | Already broad; marginal. |

Not worth doing: another G2F feature or margin design (the mechanism predicts failure), more PCs/kinship, a non-inferiority margin chosen because it passes.

## D. Action list before freezing

1. **N-1** gate the blocks by label in `decide_v4_3.py`; add the consistency test; rerun both test files; regenerate the manifest. (BLOCKING)
2. **N-2** `git add -f` the 7 logs; amend §13 for trait.csv; after the freeze commit, verify from a fresh clone. (SERIOUS)
3. **N-3** add pre-known passes to §6 and the "label evidence" statement to §7. (SERIOUS, text only)
4. **N-4, N-5** reword §1 item 5, item 3, and the KNCOV non-adopted claim text; decide the proof-review status. (SERIOUS, text)
5. **N-6 to N-11** one-line edits; N-9 table ranges.
6. Consider item 5 of section C (powered tr U test) now, since after the freeze its rule can no longer be added without a deviation.

After 1-4 the freeze is reasonable; no confirmatory run or G2F outcome look is needed for any item.
