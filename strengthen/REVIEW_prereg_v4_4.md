# Adversarial statistical review, round 5: PREREG_v4_4 (HEAD 8b216de)

Reviewer role: independent, adversarial, before any confirmatory run. This file is the only write. Nothing was committed,
pushed or staged (`git status --porcelain` empty, `git diff --cached` empty after all runs). Scratch work (synthetic W3
replications) lived in the session scratchpad, not in the repository.

**VERDICT: ANOTHER ROUND (short, text-only, about one hour, no analysis to redo).** No blocking item. All round-4 items and
all proof-review code fixes are genuinely implemented, the TRU process claim checks out, and the freeze tooling works. Two
SERIOUS items are one-line edits to hashed strings in `decide_v4_4.py`: the expected G2F outcome makes the decision function
print two contradictory claims (S-1), and one label shows a case suffix whose claim family is dropped (S-2). They must be fixed
before the freeze because the file is hashed. Everything else is MINOR. After S-1 and S-2 plus a re-run of the two test files
and the manifest, the pre-registration is FREEZE-READY.

## 0. What I ran and read

Read: REVIEW_prereg_v4_3.md, PROOF_REVIEW.md, PREREG_v4_4.md (all), FREEZE_MANIFEST_v4_4.txt, FREEZE_LOCAL_ONLY_v4_4.txt,
make_manifest_v4_4.sh, freeze_v4_4.sh, w44_run_all.sh, decide_v4_4.py (all), test_decide_v4_4.py (head, claim tables, proof-fix
test), w44_tru.py, w44_tru_synth.py, w44_w1_pop.py, w44_scale.py, w44_analyze_extra.py, w44_merge.py, TRU_RULE_v44.txt,
tru_synth verdict and all 50 study JSONs, the w1pop pilots, scale timing log; diffs of genkd.py, bounds.py, w42_cert.py,
w42_dm.py, w42_grot.py, w42_w3synth.py, w42_w1.py, w42_g2f.py, w43_kncov.py in 8b216de.

Run:
- `python3 -m pytest -q test_decide_v4_4.py test_genkd.py` (OMP/OPENBLAS 1 thread): **47 passed** (33 + 14), 109 s.
- `sha256sum -c strengthen/FREEZE_MANIFEST_v4_4.txt`: **229 / 229 OK**. `git status --porcelain`: clean.
- `bash strengthen/scripts/freeze_v4_4.sh` (check mode): 194 tracked with matching index content, 25 local-only
  (24 GROT arrays + trait.csv), **10 "TO STAGE"** = the 7 logs of N-2 plus `out_v44_prefreeze/{tru_synth,w1pop_pilot,
  scale_timing}.log`; "freeze check: FAILED" is the designed check-mode outcome until `--stage` is run. Matches PREREG §13 item 2.
- `W44_CHECK_ONLY=1 bash strengthen/scripts/w44_run_all.sh`: "all refusal checks passed (EC arms: not_run)", exit 0 (this
  includes the pip-freeze, BLAS-build, upstream pin and `git ls-remote` ancestry checks).
- **Re-ran synthetic TRU study B_03 (seed 4703) with the final scripts** (1 process, about 2.5 min): T = 0.15162933, se =
  0.00549714, TRU_reject True, mean kappa identical; **max abs difference 0.0** against the recorded JSON. This closes the
  disclosed deviation 11.7 (genkd and w43_kncov were edited while the TRU check ran) empirically.
- Recounted the 50 TRU study JSONs: A 0/20 rejections (T − 1.645 se between −0.0154 and −0.0034), B 20/20 (0.131 to 0.158),
  C 8/10, equal to the verdict file; adoption rule (≤ 1 and ≥ 16) applied correctly.
- Recomputed the KNCOV per-study ranges (N-9) from the 30 v4.3 synthetic JSONs: A 0.018 [0.011, 0.027], B 0.180 [0.169, 0.194],
  C 0.061 [0.055, 0.066]. They reproduce.
- Applied `w42_cert.dual_at(..., Eh=...)` to a small genkd model (known and unknown noise): min eig(D*λ − Q) = 9e-16 ≥ 0 and
  λ_0 − W ≻ 0 after repair, so the repair gives exact dual feasibility to machine precision.
- Ran `w42_w3synth.py` copies (output redirected to scratch) for gauss / uniform / t3clip at n = 200 and 1 000, 1 000
  replications (gauss n = 200: 200 replications): `coverage_exc` (BET) = 1.000 everywhere except t3clip n = 200 L_id 0.999
  (1 replication with a g exceedance). The new exceedance convention cannot make the synthetic C1 term fail.
  The refusal-on-existing-output works (my second gauss n = 200 call exited with "REFUSED").
- Exercised `decide` on hand-built outcomes (THEORY_NOTE, COMP_POP_ONLY, COMP_NO_CERT via the vacuity guard, expected G2F
  outcome) and read the emitted claims (S-1, S-2 below).

## A. Verification

### A1. Round-4 items

| Item | Status | Evidence |
|---|---|---|
| N-1 claims follow the label | **FIXED** | `decide_v4_4.py:121-122` ALLOWED, `:123` FAMILY_EXCL, `:677-700` `decide` emits a block only if its family is allowed, else one fixed exclusion (R keeps `R_DISCLOSURE`, `:670`). Hand run: THEORY_NOTE (gates 0.5 / 0.2 example) gives 5 claims (3 core + 2 disclosure), the reviewer's old 29-claim case is gone; POP_ONLY has no finite-n or sim claims; NO_CERT (vacuity 3.5) has no certificate claim. Test enumerates blocks × gates × own criteria against an independent table (`EXPECTED_FAMILIES`, `test_decide_v4_4.py:~25-100`). One label inconsistency remains (S-2). |
| N-2 freeze commit | **FIXED in tooling, not yet executed** | `freeze_v4_4.sh` stages exactly the non-local manifest paths with `git add -f`, compares the **index blob** hash with the manifest, requires LOCAL_ONLY paths to be untracked, ignored and present. trait.csv is in `FREEZE_LOCAL_ONLY_v4_4.txt` with the DOI and hash. Differs from my round-4 suggestion (a real fresh-clone check); M-1. |
| N-3 pre-known passes | **FIXED (text)** | PREREG §6 table and §7 paragraph; C1 vacuity guard `decide_v4_4.py:93, :423`; independent-truth population check `w44_w1_pop.py:62-68`. See B3 for what the gates actually test. |
| N-4 over-reach | **FIXED** | §1 item 5 and `G2F_CASE` say "pre-specified design, post hoc interpretation"; proof gate `:376`; C2 stated claim-level. Two wording leftovers (M-4, M-5). |
| N-5 KNCOV text | **FIXED** | `KNCOV_TEXT` (`:147`), one sentence, no statement about A2; "A2 is not contradicted" is never emitted (tested). |
| N-6 stale outputs | **FIXED** | REFUSED in `w42_g2f.py:46`, `w42_grot.py:85`, `w42_dm.py:50`, `w42_w1.py:42`, `w42_w3synth.py:67`, `w43_kncov.py:208`, `w44_scale.py:186`, `w44_tru.py:177`, `w44_w1_pop.py:50`; run script refuses non-empty `out_v42/out_v43/out_v44` (`w44_run_all.sh:30-34`). I exercised the refusal in `w42_w3synth.py`. |
| N-7 run script | **FIXED** | `git ls-remote` (`:56-60`), `hold()` writes `verdict.json = HOLD` (`:67`, used for T0 and decide-test failure), upstream `--ignored=no` (`:48`). I did not provoke the negative paths (would modify files). |
| N-8 BLAS / CPU | **FIXED** | `ENV_BUILD.txt`, `ENV_CPU.txt`, refusal at `w44_run_all.sh:52`, CPU logged at `:65`. Check passed. |
| N-9 ranges | **FIXED** | reproduced (above). |
| N-10, N-11 | **FIXED** | §3 sentence; §4.3 heading. |
| Section C | #1 proof review done; #2 ceiling diagnostic (descriptive, `G2F_CEILING`); #3 SC study implemented; #5 TRU implemented with rule first; #7 vacuity guard. #4 (package) and #6 (second dataset) not done, as expected; not freeze items. |

### A2. Proof-review code fixes (file:line)

| Fix | Implemented | Check |
|---|---|---|
| 3.10 `lid_constraints` general RHS tr(V X Vᵀ) | `genkd.py:464-472` | T0(m) `test_genkd.py:364` passes (14/14). |
| 3.8 exact dual feasibility in the dm_control certificate | `w42_cert.py:32-52` `repair_dual`, `:55-71` `dual_at(Eh=)`; used at `w42_dm.py:~303` (`Eh=Ah[:, 0]`) and for I3 at `:320` | my numerical check: min eig 9e-16 ≥ 0. GROT and synthetic already used `pid.feasible_Y` (PROOF_REVIEW says so). |
| 3.12 grid `hi` | `g_exceed` counted in `w42_grot.py:260,262`, `w42_w3synth.py:106,114-115`, `w42_dm.py:314,324`, `w42_cert.py:74`; consumed as non-coverage in `w44_analyze_extra.py:66,68,89-90,99` | GROT go/no-go: hi/measured median 379 and exceedance 0.0000, so the convention costs nothing (smoke s99: 0 exceedances in 3277 points per rule). |
| 3.12 "hedged" rename and validity wording | `bounds.py:48-52` | text check only. |
| 3.12 wording "valid conditional on ‖ρ‖ ≤ B" | `CERT_ASSUMPTIONS` constant, `decide_v4_4.py` | text. |
| 3.11, 3.9, 3.3, per-bin remark | G2(3c) and G2(3b) statements corrected in PREREG §2.1; the rest is manuscript text, listed as open in §13 | see S-3. |

`test_proof_fixes_present` checks these by string presence only. The substantive checks are T0(m) (passes) and mine for the
dual repair. Adding a numerical test of `repair_dual` (about 15 lines, like my check) would make the gate evidence functional (M-6).

### A3. TRU process

- `git show --stat 79861113`: one file, `strengthen/out_v44_prefreeze/TRU_RULE_v44.txt`, 99 lines, 20:33:42 UTC. The tree copy is
  byte-identical (SHA-256 `eea39e49…c243` equals the value cited in PREREG).
- `git log --follow` for `w44_tru.py` and `w44_tru_synth.py`: first and only commit 8b216de. File mtimes: script 20:34:27,
  synth driver 20:34:41, first output A_00.json 20:38:37; so rule commit < script < outputs. Same limit as KNCOV (commit order,
  not the remote push log); stated in PREREG header.
- Adoption applied mechanically: verdict JSON and my recount agree (size 0/20 ≤ 1, power 20/20 ≥ 16); `TRU_ADOPTED = True`
  (`decide_v4_4.py:75`) is pinned to the verdict by `test_decide_v4_4.py:189-191`.
- The implementation matches the rule text: kappa with CR1 factor G/(G−1) and location clusters, e_p = (loss − π − κ)/2, bootstrap
  se = max(se_loc, se_2w), B = 1 999, seed 4321, reject iff T − 1.645 se > 0.03. The two-way cells are (location, year) with product
  multiplicities. Reproduced B_03 exactly.

## B. New problems before freeze

### BLOCKING

None.

### SERIOUS

**S-1. The expected G2F outcome prints two contradictory claims.**
`_blk_tru` (`decide_v4_4.py:645-650`) says, when TRU rejects (the pre-registered expectation), that "known-noise
identified-risk statements do not transfer to G2F **and only the unknown-noise (bounded, not identified) statements are valid
there**". `_blk_g2f` (`:628-632`) says, when G_HOMOSK fails (also pre-known, 0.58 > 0.25), that "the unknown-noise rule's
guarantee is **conditional on an assumption the data contradict**". Both are emitted together in the expected outcome (I
confirmed with `decide` on the example). The second is the correct one: the unknown-noise null space assumes equal noise across
actions. Related over-reach: a TRU rejection says realised reuse loss exceeds the A2 prediction by more than 2Δ after the
main-effect correction. It does not isolate unshared variance, because the test also absorbs any other misfit of the (1, m)
model, year effects, hybrid × location interaction in μ̂, or error of the centre Γ_c (rule §4 lists some of these). The
synthetic generator contains only U.
*Fix (string edit):* TRU_reject claim: "TRU: realised reuse loss on G2F exceeds the A2 centre prediction, corrected for
main-effect error, by more than 2 × 0.03 (one-sided 95 %, ...); A2 (known-noise identification) is not supported on G2F;
the excess is attributable to unshared variance only if nothing else in the model is misspecified (not tested); this does not
validate unknown-noise statements either (see G_HOMOSK)". Update the exclusion sentence accordingly; the existing claim-need
test (`("exceeds the margin 0.03", "TRU_reject")`) needs the new key phrase.

**S-2. A label can advertise a case result whose claim family is dropped.**
`label_of` appends the TRU case label to every non-HOLD core label, including THEORY_NOTE, where family R is excluded (the
claims say "TRU ... dropped by the label THEORY_NOTE"). Hand run: `THEORY_NOTE/A2_EXCESS_DETECTED` with 0 TRU claims. Same class
of defect as round-4 N-1 at the label level.
*Fix:* for THEORY_NOTE return `THEORY_NOTE/CASE_DROPPED` (or the plain core label), adjust `all_labels` and the label table in
`test_decide_v4_4.py` (`expected_label`) and PREREG §7. Five-line change.

### MINOR

**M-1. Fresh-clone verification is by index hash, not by clone** (PREREG §12 N-2). The index-blob comparison is sound, but add one
real step after the freeze commit: clone to a temp dir, copy in trait.csv and the 24 GROT arrays, run `W44_CHECK_ONLY=1` from
there (the script `cd`s to `/home/user/world_models`, so it needs a path variable or a bind; today it only works on this path).
At minimum record that the run is bound to this absolute path.

**M-2. Population-check tolerance: possible 2-8 % noise HOLD, and signed-error cancellation.** From the three NL3b pilots the
per-seed signed error is +0.018, −0.011, −0.013 (sd 0.016) while the batch-mean `se_signed` is 0.008-0.012 (z-scores 2.2, 0.9,
1.6; the batch se does not include the pair-set variance, since batches share the 300 pairs). With 5 seeds the tolerance is
max(0.01, 3·√(Σse²)/5) ≈ 0.0123 and the mean of 5 has sd 0.004 (if se is right), 0.0054 (sd 0.012) or 0.0072 (sd 0.016), i.e. a
false failure probability of 0.2 %, 2 % or 8.5 %. PREREG says "a few per cent", which is the middle case. A failure is a HOLD
and cannot be repaired without a deviation. Also, a mean of signed pair errors lets pair-level errors of opposite sign cancel
(the v4.2 absolute metric could not); the absolute relerr is only reported. The switch itself is defensible (absolute error
carries Monte Carlo noise; pilot 0.015 would have failed 0.0105 on noise) and fully disclosed (§0.3, §3, §6, §11.6), and it was made
before any confirmatory seed, so it does not tilt confirmatory outcomes.
*Fix (optional, at freeze):* tolerance 3·max(batch se, sd of the 5 per-seed signed errors / √5)·(t-correction), or raise the
floor to 0.015; add a second condition "mean absolute relerr ≤ 0.04" (about 2.5× the pilot 0.015; it only catches gross
errors). If left, write the 2-8 % range in §6 instead of "a few per cent".

**M-3. Several gates and claims pass by construction; all but one are disclosed.**
- `theory_proof_ok` is the hard-coded constant `PROOF_FIXES_APPLIED = True` plus a verdict string (`decide_v4_4.py:110, :376`).
  §6 says "pass (known now)". See S-3-style wording in M-4.
- N4_pop (NL3-poly2): relerr 0.0016, signed 0.0011 against a 0.01 floor; the rule is I/2 and risk constant; near-tautological.
  §6 says "far inside". Fine.
- C1_strict: pre-known pass (disclosed). I confirmed the new exceedance channel is empty in synthetic worlds.
- SC_valid: the truth lies in S_η by construction (E is generated with norm η/2); SC_dual is strong duality; SC_time =
  120 s is 3.2× the seen 37 s. §4.5 says they are "numerical checks expected to pass"; the claim sentences in `_blk_scale` do not
  say "by construction". Add "(the truth lies in the identified set by construction; this checks solver accuracy)" to the
  SC_valid sentence.
- TRU_reject is the expected outcome (see B2).
Only FINITE_N (and N1_pop at the 2-8 % level) can move the label for a real reason. §7 says so already.

**M-4. `theory_proof_ok` wording versus the open manuscript fixes.** §2.3 says the gate is "PROOFS-FIXED and **every fix is
applied**"; §13 lists the manuscript fixes (Appendix C false sentence, G2(3c), G5 theorem, stable(c)) as open and non-blocking.
`_blk_core` then emits "corrections are listed in the paper". Either say "code and PREREG fixes applied; manuscript fixes are an
author task before submission" in §2.3 and the comment at `decide_v4_4.py:106-110`, or do the manuscript fixes first.

**M-5. `G2F_CASE` says both designs were "found unwinnable by power checks whose rules were fixed before they ran".**
PREREG §0.2(b), (i) say the anchor is file times only (v4.2 rule and result in the same first commit) and that v5 REAL scored
rules on observed training-environment outcomes (so it is a look at outcomes, not only a power check). Change to "by pre-freeze
power checks (rule files written before their scripts; anchored by file times; the v5 check also scored observed outcomes of
training environments)".

**M-6. Proof-fix test is string-presence.** Add a numerical test of `repair_dual` (random small model, assert min eig ≥ 0) and a
test that `lid_constraints` off support agrees with a brute-force kernel computation (T0(m) already covers the latter).

**M-7. Dropping claims across families.** F contains the dm_control simulated-cell claims (`_blk_sim`) and W1 accuracy, so a
failed NL3b finite-n gate removes unrelated simulator results; THEORY_NOTE also removes the SC scalability claims, which do not
depend on any gate. This is conservative and pre-registered, so it is not a defect, but it is a design choice the author should
make knowingly (and FINITE_N is more likely to fail than pass: seen 3.8 % vs 3 %, and the 320k rescue needs ≤ 1 % against an
expected 0.95 % + 0.6 % ≈ 1.6 %; §6 calls it "genuinely uncertain", I would say "more likely fail").

**M-8. κ and Δ, SC_TIME_MAX, C_VAC (the post-pilot design choices).** All four are disclosed with their reasons (§0.3, §4.4, §4.5, §5,
§6, §11), made before any confirmatory output, and none tilts a confirmatory outcome in the direction of passing a hard gate:
- κ and Δ: κ was written because of the seen scenario-A bias (0.018); Δ = 0.03 was chosen knowing it. The new-seed check shows
  A's T has sd 0.003 and max 0.004 while the rejection cut is T > 0.03 + 1.645·0.005 ≈ 0.038, so Δ is far above what the
  generator needs; the larger Δ makes rejection harder, i.e. it works against the expected outcome. Defensible.
- C_VAC = 3.0 sits 55-70 % above the seen medians (1.74-1.93) and below the empirical-Bernstein medians (3.46, 3.92); it is a
  gross-vacuity filter, not a test. zc was seen only on a smoke unit (1.80). Defensible; disclosed as "near-certain pass".
- SC_TIME_MAX = 120 s from timings (37 s). Disclosed as set from them. Defensible for a claim-only item.
- Population metric: see M-2.

**M-9. Compute text.** §9 sums to 25.6 CPU-h (my addition of the listed parts: 0.03 + 3.1 + 1.4 + 1.5 + 4.9 + 3.3 + 8.5 + 0.3 + 0.1 + 2 + 0.5).
See B4. "One and a half days" is 3-4× the likely wall time.

**M-10. Hard-coded absolute paths** (`/home/user/world_models` in all runners, tests, `ROOT` in the test file). Fine for this
machine; the paper's reproducibility statement should say so.

**M-11. Failed dm_control certificates are skipped, not counted, in C1_dm.** `w44_analyze_extra.py:99-100` filters `"by_n" in e`;
a failed certificate (`failed=True`) drops out of the denominator instead of counting as a miss. GROT is not affected (`ucb`
always present). Count a failure as not covered (C1_dm is claim-level, so low stakes).

## B1. Label → claim mapping by hand

| Outcome | Label | Claims emitted | Correct? |
|---|---|---|---|
| all gates pass, example summary | COMP_FULL/A2_EXCESS_DETECTED | all families | yes |
| C1_strict false (median ratio 3.5 for zc) | COMP_NO_CERT/... | T, F, X, R; one exclusion sentence for C | yes |
| FINITE_N false (relerr 0.2, slope bound 0) | COMP_POP_ONLY/... | T, C, X, R; F excluded (sim cells included) | yes (M-7) |
| both false | THEORY_NOTE/A2_EXCESS_DETECTED | 3 core + 2 disclosure; four exclusions | claims yes, **label suffix no (S-2)** |
| expected G2F outcome: G_primary, G_FEAT, G_NONINF, G_HOMOSK false; TRU rejects | any COMP label | contains both TRU "only unknown-noise valid" and HOMOSK "assumption contradicted" | **no (S-1)** |
| TRU_ADOPTED False | CASE_DESCRIPTIVE | TRU sentence says "no test statement" | yes |
Every claim has its own criterion (tested); the 2^37 factorisation argument in the test docstring is correct because each
block reads only gates and its own keys (guarded mapping).

## B2. TRU as a gate: is 0/20 size evidence adequate?

Within the generator, yes by a wide margin: A's T has sd 0.003 and a rejection needs about 0.038, so the Clopper-Pearson bound
(0.17) is far looser than the real separation. It is **not adequate evidence for the real-data meaning** of a rejection, for
three reasons. (i) The generator is the one the test was designed on (κ and Δ from seen studies of the same generator); it has
about 63 environments per hybrid, no year effects in μ, no hybrid × location interaction, no nonlinearity in m; real hybrids
can have 3 training environments (rule §4). (ii) The outcome is pre-stated as "reject" and G2F environments have all been
looked at (v4.2 model-based tr(N_or − N_rep) = 0.23 raw came from training-environment outcomes), so a rejection is the likely
result for any misfit, not a discriminating test. (iii) It only moves the case suffix of the label, which is why I do not call
this blocking. A cheap strengthening that reads no G2F outcome: a semi-synthetic null where outcomes are simulated on the real
hybrid × environment incidence (3-environment hybrids, real location/year structure) with U = 0, and a second with
year-level main-effect error, then check size with the final script. Not required for the freeze; the claim wording in S-1
is the necessary fix.

## B3. What the gates test (updated)

| Gate | Real uncertainty | Notes |
|---|---|---|
| theory_exact | low (2-8 % noise failure, M-2) | T0 deterministic; N4_pop near-tautological |
| theory_proof_ok | none | constant |
| C1_strict | low | pre-known pass; exceedance and vacuity terms checked |
| FINITE_N | **high; more likely fail than pass** | only real quality gate |
| TRU_reject | low (case suffix only) | see B2 |
The label is mostly descriptive of software and certificate state, as PREREG §7 says.

## B4. Compute on 4 CPUs

Per-part single-thread CPU-h from §9, which I rechecked against the pilot and timing logs (population units 860-940 s under
4-process contention ×10 = 2.5 h, listed 3.1; TRU synthetic 130-190 s per 25 folds; SC n = 64 units about 400 s each, 8 units,
plus smaller cells: about 1.3 h, listed 2): **≈ 25.6 CPU-h total**. On 4 workers the ideal wall time is 6.4 h; waves
(10 population units = 3 waves of about 15 min; 16 W3 units; 25 dm units; sequential G2F stages each ending in a barrier;
SC tail of n = 64 units) add 25-50 %, so **plan about 8-10 h wall**, not "one and a half days". Memory is not binding (GROT
arrays about 2 GB are read per unit). The T0 (110 s) and decide-test (25 s) steps and the end-of-run manifest check add
about 3 min.

## C. Answer

**ANOTHER ROUND (short):** apply S-1 and S-2 (two string / label edits in `decide_v4_4.py`, the matching test and §7 lines),
re-run `test_decide_v4_4.py` and `test_genkd.py`, regenerate the manifest, and run `freeze_v4_4.sh --stage`; with only the MINOR
items left (M-1 to M-11, fixable at freeze) the pre-registration is **FREEZE-READY**.

## D. Action list

1. S-1: rewrite the TRU_reject claim and exclusion sentence; update `CLAIM_NEEDS` key phrase. (SERIOUS)
2. S-2: THEORY_NOTE case suffix; update `all_labels`, `expected_label`, PREREG §7. (SERIOUS)
3. M-2: choose: keep and rewrite "a few per cent" as 2-8 %, or widen the tolerance and add the mean-absolute guard. M-4, M-5, M-3
   (SC_valid sentence): one-sentence wording edits. M-11: count failed dm certificates as misses.
4. After the edits: tests, `make_manifest_v4_4.sh`, `freeze_v4_4.sh --stage` (must print "freeze check: OK"), commit, push,
   `git ls-remote`, `W44_CHECK_ONLY=1` once more (M-1: ideally from a fresh clone).
