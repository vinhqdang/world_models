# REVIEW_r4: verification of the R3 fixes (paper_sc/main.tex, fastsdp.py, test_fastsdp.py, bench_fastsdp.py)

Scope: main.tex/main.pdf (30 pp., compiled after the last edit; log read), online_resource_1.tex, cover_letter_draft.txt, README_internal.md, the three scripts. Ran once: `OMP_NUM_THREADS=1 nice -n 19 pytest -q test_fastsdp.py` -> **20 passed, 10.5 s** (one Clarabel "inaccurate" warning in test_nbar16). Not read: out_v42/v43/v44. Nothing but this file was written.

## VERDICT: ACCEPTABLE-PENDING-RESULTS. Only nits remain (N1-N7). Both R3 blockers are resolved and I found no new inconsistency of substance.

## 1. R3 item audit

| item | status | evidence |
|---|---|---|
| R3-1 (MAJOR) | **Closed (option 2+3)** | See 2. |
| R3-2 | **Closed** | See 3. |
| R3-3 | Closed | main.tex L504: "valid upper bound for S_eta at every iteration whatever the multiplier is (Lemma 8 and weak duality); the multiplier only sets its tightness"; lower end "bounds the fibre program from below, and the program over S_eta only when r_c <= eta". |
| R3-4 | Closed | L504: d^2 x d^2 system formed at O(d^2(p+d) n^2) per pair + eigendecomposition of order d^2; per-iteration O(n^3 + p n^2) (+O(d^2 n^2)); memory O(n^2) / O(d^2 n^2). Matches `minimax_mf` (d^2 `Aadj` calls, `AAt`, `eigh`). |
| R3-5 | Closed | `TestMatrixFreeEdges`: no-Slater (`test_mf_no_slater`, `lower_exact` False, upper ends valid), p0=1 (Example 1 closed form + lin1 vs pencil), drift ValueError in mf, memory-estimate test. `test_matrix_free_against_conic` docstring (L403-404) says 1e-7 cannot see the shift. |
| R3-6 | Closed | p. 25: Appendix C heading with Table C1 on the same page; p. 26: Appendix D with "Table D1" (numbering fixed). |
| R3-7 | Closed | grep "Danskin": none left. L888 "conic duality, KKT at the maximiser of f"; proof of Prop. 13 (p. 23) cites Karush-Kuhn-Tucker. |
| R3-9 | Closed | Cost paragraph: "If that block were factored densely ... O(n^6) ...; we have not measured how the solver's sparse factorisation behaves". |
| R3-10 | Closed | L478: "The left inequality needs r_c <= eta; the right-hand one holds whether or not ...". |
| R2-12 | Still an author decision | Methods L575 and Declarations L733 say AI "support the writing"; cover letter flags it. If code, proofs or analysis were assisted, say so. |
| R2-14 | Open by design | `\todo` hash/DOI; cover letter "[fill]". |

## 2. R3-1 in detail

- **Memory formula (`setup_memory_bytes`)**: correct against `genkd.kerD_basis` and `FibreSDP.__init__`. Terms: the symmetric basis N n^2; the columns list plus the stacked A (2RC, R = p d^2 because D returns r=p moments of d x d, C = N + Nd when unknown); full SVD (U: R^2, Vt: C^2); the p0 basis pairs; then B list + Bmat (2 p0 m^2). p0 = C - p Nd matches the p0 formula, which the test checks against `FibreSDP.p0`. The result is the max of the two stages. Values reproduced: 0.37 GB at n=64 (d=32,q=2), 1.54 GB at 96. It is a lower bound (numpy's SVD copies A, and LAPACK workspace is not counted; the docstring and paper say "float64 arrays only, before solver overhead"). With the SVD copy the n=96 worst cell is about 1.8 GB, still under 2 GiB, but the margin is thin (N6).
- **Cap enforced in bench**: yes. `MAX_N = 96` filters the grid; each cell then re-checks `setup_memory_bytes` against `SETUP_MEM_BUDGET` before `problem()` and records a skip. `test_setup_memory_estimate` asserts that the largest grid size is 96 and that every cell with n<=96 is below the budget and every larger one above it. The cap is therefore real, not only prose. The matrix-free path is run only for n<=96 as well.
- **"256" / "matrix-free" claims scoped**: grep "256" in main.tex, OR1, cover letter and the scripts leaves only the memory-estimate sentences (main.tex L506, OR1 L49, README L136/154). 4.5 now says "The iterations ... can also avoid any system of order n^2" and has the paragraph "The set-up is not matrix-free". Memory O(n^2) is scoped to iterations. 5.4, the FAST box, OR1, Limitations (L698) and the cover letter all say n<=96 and that the set-up is dense. `fastsdp.py` docstring says the same.
- **Minor residue**: N1, N2 below.

## 3. R3-2 in detail

- **Lower end vs unshifted S_0**: `__init__` computes `margin_true = lambda_min(S_0 + X_int)` (unshifted). If it exceeds `slater_tol`, `_Rref` = Cholesky inverses of S_0 + X_int, `lower_exact=True`. `_shrink` uses `_Rref` with X - X_int, so every returned `Xf = X_int + t (X - X_int)` satisfies S_0 + Xf >= 0 for the TRUE S_0, up to the (1-1e-12) factor. The value uses the unshifted centre (`const = <C, G_c> + ...`), so the bracket refers to the true fibre. The otherwise-branch (no Slater, or margin <= shift) sets `lower_exact=False` and uses factors at S_0s (+X_int). Returned flags: `support_mf`, `interval_mf`, `minimax_mf` (and the p0=0 case: `lmin0 >= 0`). I found no path in which a lower end is called exact while built from shifted factors.
- **Does the test catch the old bug?** Yes, by construction. `test_mf_lower_end_unshifted` bisects the centre along ker D to lambda_min(Gamma_c) = -1e-3 (same fibre, shift >= 5e-4, asserted), asserts `slater and lower_exact and inner_valid`, then asserts lambda_min(S_0 + X) >= -1e-10(1+max|S_0|) for the unshifted S_0 at `X_lo`, `X_hi` and the minimax point, plus containment in the generic interval. The old code shrinks only to the shifted set, so its boundary points have lambda_min(S_0 + X) ~ -shift ~ -1e-3, far below the 1e-10 tolerance. The README records that this was checked by hand (1.0e-3 violation with shifted factors, +2e-13 with the fix). I did not re-run the mutation (CPU budget); the argument and the recorded check agree. Paper L504 and L616 report the same two numbers.
- Paper text (L504) states the shift, when the lower end is exact, and the O(sigma^{1/2}) error otherwise.

## 4. Consistency scan

- Numbers: 20 tests / "about 9 s" (observed 8.8 s in README, 10.5 s here under load; fine); 67%; 3.2x; p0 + m_lambda; 0.4/1.5 GB; 96; OR1 grid d<=16 for the pre-registered cells and d<=32 for the exploratory ones: consistent across main, OR1, cover letter, README.
- Cross-refs: 0 undefined references, no "??" in the PDF text; Algorithm 3 cost line matches `solve_pairs` (3 solves with a rule, 1 without, 0 for p0=1).
- Log: 149 Underfull \hbox (59 at badness 10000), 0 Overfull, 30 Underfull \vbox, plus font-shape warnings for rsfs and hyperref bookmark-level notices. The 10000s sit in two-column displays/inline-math paragraphs (L348, L242-252, L64-75 preamble, L801-830 appendix proofs) and 28 "\output active" ones. I rendered pp. 11-12, 23-26: no visibly loose or ragged line, no margin overrun; the proof pages are dense but justified. Not an issue for review; the copy editor will see the rest.
- No mention of the assistant/vendor in any of the checked files (grep clean).

## 5. Nits (none blocks)

- **N1 (numbers, wording).** main.tex L506, OR1 L49, `setup_memory_bytes` use, README, and the `fastsdp.py` docstring: "4.5-5.9 GB at n=128, 25 GB at 192, 71 GB at 256 (largest over the benchmark cells of each size)". The grid has no cell at 192 or 256 (d<=32, q<=4), and at n=128 its only cell (d=32,q=4) gives 3.6-4.5 GB. The quoted figures come from hypothetical d=64 designs (4.8-5.9 GB at (64,2); 22-24.5 at (64,3); 58-71 at (64,4)). Say "for designs of that size, e.g. d=64" instead of "benchmark cells". Same in 5.4: "4.5 GB or more from n=128" is 3.6 GB for a poly/known cell; use "about 4 GB".
- **N2 (wording, conic path).** The paper states the S_0 shift only in the matrix-free paragraph. The conic path (Alg. 3, Prop. 13) also works on S_0 + sigma I; its inner bounds hold up to sigma (docstring says so). One clause in 4.5 or after Prop. 13 would do.
- **N3 (README).** R2-8 row (L136) still says "bench extended: d up to 64 (nbar <= 256)". The R3-1 row corrects it, but a reader of the log sees a stale line. Add "(superseded, see R3-1)".
- **N4 (README/AI statement).** R2-12 still pending as an author decision (see table).
- **N5 (tests).** `test_mf_no_slater` checks the lower end to 1e-5 of the point value. That is consistent with the sigma^{1/2} claim but does not test it separately. Fine.
- **N6 (estimate margin).** The 1.54 GB estimate at n=96 omits the SVD's internal copy of A and LAPACK workspace (about 0.25 GB each for the worst cell); the 2 GiB budget leaves about 20% slack on the counted arrays only. Consider a budget of 1.5 GiB with a "x1.3 for copies" factor, or state that the cap is a heuristic. The paper already says "before solver overhead".
- **N7 (Danskin in README).** README R2-3/R2-4 rows still say "Danskin"; the paper has KKT. Cosmetic.

## 6. Bottom line

R3-1 (scoping, estimate, enforced cap) and R3-2 (exact lower end plus a test that fails on the old behaviour) are both done and verified in code, tests and text. The remaining items are wording and bookkeeping. Once the benchmark and the blinded RESULT boxes are filled (and the hash/DOI and AI-statement decisions are made), nothing in the method or the computational claims should block submission.
