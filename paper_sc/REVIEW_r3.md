# REVIEW_r3: paper_sc/main.tex (Statistics and Computing, two-column draft, results blinded)

Scope: main.tex (28 pp. in [iicol]), main.pdf pages rendered with pdftoppm, online_resource_1.tex, cover_letter_draft.txt, README_internal.md, `fastsdp.py`, `bench_fastsdp.py`, `test_fastsdp.py`. The tests were run once (OMP_NUM_THREADS=1, nice 19): 15 passed in 9.3 s; one Clarabel "solution may be inaccurate" warning in `test_nbar16`, harmless. Nothing under out_v44/ or out_v42/ was read. Nothing but this file was written.

## VERDICT: MINOR for the manuscript. One item (R3-1) blocks the benchmark and the text about it. After R3-1 to R3-4 the paper is ACCEPTABLE-PENDING-RESULTS.

The R2 theory items are closed. The Danskin/envelope argument and the three-solves count are correct. The matrix-free brackets are valid up to the shift of S_0, which the paper does not state. The matrix-free set-up is not matrix-free, so the benchmark as designed cannot reach n̄ = 256 and the "memory O(n̄²)" sentence is false for the module.

---

## 1. R2 resolution audit (location evidence)

| R2 item | Status | Evidence |
|---|---|---|
| R2-1 overclaim | Closed | Abstract: "At the identified set ... reduce to one spectrahedron in dim ker D coordinates ... for estimated moments the reduction brackets". Intro L141: "inner bounds ... and a valid outer certificate", "roughly halves". Conclusion: "At exact moments all of these are programs...". Limitations: "exact only at η=0". "low-dimensional" appears only as "only for small bases". |
| R2-2 cost | Closed | Cost paragraph in 4.5: p_0 + m_λ = n̄(n̄+1)/2, Clarabel block of order n̄(n̄+1)/2, "no speed-up claim before the benchmark". "Compilation once" is gone; "both solvers compile ... once per model". |
| R2-3 programs per pair | Closed (code + paper) | `interval_cert` reuses the hi dual. `minimax` takes Θ from the QP's dual. `solve_pairs` makes 3 conic solves for p_0>1 and 0 for p_0=1. Alg. 3 cost line agrees. See 2.3. |
| R2-4 Prop. 13 | Closed | (3) states the Slater hypothesis. The singular counterexample Γ_0=diag(I_2,0) follows the proposition. (4) has "for the unrepaired λ ... after the repair up to its cost". `inner_valid` is reported. |
| R2-5 p_0=1 | Closed | Pencil (B_1,S_0): `sla.eigh`, F=[-1/e_max,-1/e_min], dual t v vᵀ. No bisection. Alg. 3 step 1 and step 4 match. |
| R2-6 tests | Closed | 15 tests, run. Example 1, clip formula, singular point-identified case, primal sampling, n̄=16, `solve_pairs`, drift, `inner_valid=False`, p_0=0, matrix-free. Two gaps remain: see R3-5. |
| R2-7 notation | Closed | 𝒵, ζ, Ψ_π, 𝔅_k, υ, e_min/e_max are in the PDF. Table D2 lists them. |
| R2-8 evidence | Open by design (benchmark not run) | The matrix-free path exists and is described. The benchmark cannot run as designed: R3-1. |
| R2-9 | Closed | L547: 67%. |
| R2-10 prose | Closed | A scan for stock phrases found nothing. Intro and Discussion read plainly. |
| R2-11 cross-refs | Closed | OR1 says Algorithm 2 and Algorithm 3. 0 undefined references ("??" count 0). L424 introduces `fastsdp`. |
| R2-12 AI statement | Author decision, open | Methods (L572) and Declarations (L728) agree with each other. Neither says whether code, proof checking or analysis was assisted; the cover letter flags it. Do not leave it as "writing" if code and proofs were assisted. |
| R2-13 | Closed | The cover letter has no venue-commitment sentence. |
| R2-14 | Open (\todo) | The post-freeze commit hash is to be filled at submission. |
| R2-15 | Closed | "feasible to rounding error, with a relative margin" at L611 and after Lemma 8. |
| R2-16 | Closed | `info` carries `dual_res`, `slater`, `degenerate`, `inner_valid`, `source`. `kappa` is renamed to `p0`, with the alias kept. The S_0 shift is in the docstring. |
| R2-17 | Closed | [iicol] is on. wackernagel2003 has its edition. |

---

## 2. Audit of the matrix-free path and the minimax certificate

### 2.1 Are the brackets certified?

**Upper end: yes, to rounding error, for every iterate.** `dual_bound` forms a least-squares λ from the ADMM multiplier, then `_repair` adds γ·E_π[h]·I with γ ≥ −λ_min of the Φ-whitened slack. That gives exact feasibility for (eq:dual) whatever Θ is. Weak duality plus the W-norm term then bounds max over S_η. Θ only decides tightness. The paper says, "Its multiplier is PSD by construction, so the repaired certificate built from it is a valid upper bound at every iteration". Validity does not come from the PSD property. As written, a reader will think it does. See R3-3.

**Lower end: valid for the shifted fibre, not for the fibre.** The construction is correct: X is the iterate projected onto ker D, and t is the largest step with S_0s + X_int + t(X − X_int) ⪰ 0 from blockwise Cholesky factors at X_int. The margin of X_int is recomputed exactly, and the `(1-1e-12)` factor is applied. But everything is relative to **S_0s = S_0 + shift·I**, not S_0. The shift is `max(0,−λ_min(S_0))(1+1e-6)+1e-14·scale`. It is nonzero whenever the solver centre is infeasible at 1e-9, which is the usual case for a Clarabel centre. So the "feasible fibre point" satisfies S_0 + X ⪰ −shift·I only.

- For a regular fibre the effect on the value is O(shift).
- Where the fibre is nearly degenerate it is O(√shift) (the fibre width ~ r_c^{1/2}, which the test of the singular case observes). A lower bound that is "certified" to 1e-6 can then be wrong in the 5th digit.
- The docstring says "up to the shift". The paper says nothing. The tests (tolerance 1e-7) would not see it.
- A fix is easy. When `slater_margin > shift`, take the Cholesky factors at S_0 + X_int (unshifted) in `_shrink`, so the returned point is feasible for the true fibre with margin. If `slater_margin ≤ shift`, report `lower_exact=False`.

**Lower end for S_η.** The lower value is a bound on the fibre problem. It bounds the S_η problem only when `inner_valid` (r_c ≤ η). The sentence in 4.5, "the iterate projected onto the fibre and shrunk towards the Slater point is a feasible point, whose value is a lower bound", leaves this out. The Prop. 13(4) caveat is two paragraphs earlier and a reader of 4.5 alone would miss it.

**Counterexamples.** I found none to the upper bound. For the lower bound the only failure is the shift above, and the no-Slater case. With no Slater point, X_int=0 and the Cholesky is of S_0s, which can be near-singular. The shifted-set caveat applies in full, and no test covers a matrix-free run with `slater=False`.

**Interval ends.** In `interval_mf` the pairing (inner, outer) = (−m_in, −m_out) is right: lo_outer ≤ min over S_η ≤ lo_inner. The N_fix constants are consistent between `const` and `dual_bound`.

### 2.2 Minimax in the matrix-free path

The lower end is f at a feasible fibre point, from a line search on the concave quadratic f(x_r + t Δ) over [0, t_max]. That is a valid lower bound on max_F f = min_L max_{S_c} R. The upper end is the repaired certificate of the rule built from the current affine iterate Y−S_0. Any rule gives a valid upper bound on min_L max_{S_η} R, so it is certified. The bracket stored in `best` is from one check, so lower and upper belong to the same iterate. All of this is correct.

One cost is not stated. `minimax_mf` forms d² matrices of order n̄ (the `basis` loop with `Aadj`) and an eigendecomposition of a d²×d² matrix. That is O(d² p n̄²) work per pair before any iteration, not a "d²×d² system" only.

### 2.3 Danskin/envelope and the 3-solves claim

**Envelope argument: correct, and it needs exactly the hypothesis the proof uses.** I checked ∇f(x°)=ζ(L°) directly.

- f_k = c_k − 2⟨L°, V X_k Uᵀ⟩.
- ζ_k(L°) = c_k − 2⟨L°, V X_k Uᵀ⟩ + tr(L° U X_k Uᵀ L°ᵀ) + tr(L° Z_k L°ᵀ).
- The last two terms cancel because U X_k Uᵀ + Z_k = 0 on supp P_A (M constant).
- So x° maximises ζ(L°)ᵀx over F, with value ζ(L°)ᵀx°, by first-order optimality of the concave f. The QP's dual matrix is a support dual for ζ(L°). `minimax` uses h = g·x and Θ from `con.dual_value`.
- "Danskin" in the proof (L839) is correct, since the minimiser is unique (M ≻ 0). The word is an overstatement of what is needed. Plain KKT of the QP plus the displayed identity gives the same. The status table (L879) says "conic duality, Danskin"; "KKT" would be exact.
- The hypotheses M ≻ 0 and unique minimiser are not stated at the point of use.

**3 solves per pair: correct.** For p_0>1 these are `minimax` (1: the dual is reused for the certificate of L°) and `interval_cert` (2: hi with its dual, lo). With p_0=1 there are none (closed forms; the minimax cert uses `support(g)`). "Three instead of four" in the Cost paragraph is right against Algorithm 2 (lo, hi, cert, minimax). If a user passes no rule, `solve_pairs` makes one solve; the Alg. 3 cost line says "three" without that qualifier. This is trivial.

### 2.4 Does the paper describe the matrix-free path accurately?

Mostly, and it makes no speed claim. Four statements need change:

(a) "Memory is O(n̄²)" and "The fibre programs can also be solved without any system of order n̄²" are true of the iteration. They are false of the module. `FibreSDP.__init__` calls `gk.kerD_basis()`, which builds `sym_basis(n̄)` (n̄(n̄+1)/2 dense n̄×n̄ matrices) and a dense SVD of a matrix with n̄(n̄+1)/2 columns. It then stores `self.B` (p_0 matrices) and `Bmat` (n̄² × p_0). At n̄=256 that is about 33k basis matrices, which is about 17 GB for the symmetric basis alone, and an SVD with a 33k×33k `Vt` (about 8.6 GB). See R3-1.

(b) The lower-end statement lacks the shift and the r_c ≤ η qualification (2.1).

(c) "stops when the bracket is narrow (for η>0, when the residuals are small ...)" matches `_admm`. But the stopping test can also end on a wide bracket whenever the residuals are small, for η=0 too. The paper reports the gap, so this is fine as long as the gap is always reported.

(d) The per-pair setup cost of the minimax path (2.2) is not mentioned.

---

## 3. Layout (two-column), rendered at 45 and 80 dpi

- Page 1: the title and abstract block is clean. The abstract red box is expected.
- Figures 1–2 (p. 2–3), Table 1, Fig. 3 (p. 4), Fig. 4 (p. 7): placed, no overflow, floats near their first reference.
- Algorithms 1–2 (p. 9–10), Algorithm 3 (p. 11), Algorithm 4 (p. 13): fit the 84 mm column. Wrapped lines are acceptable. The p. 11 display in Proposition 13(4) is broken correctly.
- The RESULT boxes (p. 15–17) fill the column; they are placeholders.
- **R3-6 (layout):** the headings "Appendix C Status of the results" and "Appendix D Notation" sit at the foot of p. 24 and in front of the references, while Table C1 and Table D2 are on p. 25. The tables float away from their headings. Table labels read "C1" and "D2", and the first table of Appendix D is numbered 2. A referee will not mind. The copy-editor will: use `[!t]`/`[H]` or move the status table to the Online Resource.
- No overfull box was visible. `main.log` is not in the folder, so I could not grep for hbadness. Count them at the next compile.

---

## 4. Fresh read

- **R3-7 (table L879):** "conic duality, Danskin" → "conic duality, KKT at the maximiser of f".
- **R3-8 (5.4, L611):** one paragraph does five jobs (design, baseline, tests, agreement numbers, closed forms). The agreement numbers appear here only (R2-11 asked for that, good). Consider splitting it into "Design" and "Checks" paragraphs. Fine as is for a first submission.
- **R3-9 (4.5, "Cost"):** "about O(n̄⁶) operations" per iteration for the PSD block of order n̄(n̄+1)/2 is a dense factorisation count. Clarabel's cone is of order n̄, not n̄(n̄+1)/2. State "if the lifted block were treated densely" or drop the exponent. It is an unsupported number as written.
- **R3-10 (Prop. 13(4)):** the display sits between the sentence "If r_c ≤ η, then S_c ⊂ S_η ..." and the sentence "The right-hand inequality holds whether or not r_c ≤ η". A reader will take the left inequality to need r_c ≤ η, which is right, but it is said once and far away. Put "(the left inequality needs r_c ≤ η)" after the display.
- The notation, cross-references and the numbers I checked (67%, 3.2×, p_0+m_λ, 15 tests/about 8 s) are consistent. Test time on this run was 9.3 s with 15 tests; "about 8 s" is fine.
- The cover letter matches the paper (matrix-free, certified brackets, exploratory benchmark). Its "[fill]" items are tracked.

---

## 5. Anything MAJOR independent of the results?

Not in the theory or the statistics. One thing a referee who ran the code would flag, and the editor will see in the benchmark description:

**R3-1 [MAJOR, code vs. claim, blocks the benchmark] `fastsdp.py` `FibreSDP.__init__`, `bench_fastsdp.py`, main.tex 4.5 and 5.4, OR1.** The matrix-free path is the paper's only route past n̄=64, but its set-up is not matrix-free.

- `problem()` calls `m.set()`, which solves the completability SDP in an n̄×n̄ PSD variable. At n̄ ≥ 128 this is the generic program that the design says does not run (generic only to 64).
- `m.centre()` is a second generic SDP.
- `gk.kerD_basis()` is the dense SVD above.
- So the cells with n̄ in {96, 128, 192, 256} will fail or exhaust memory in set-up, before any matrix-free iteration, and the "(matrix-free, all n̄)" row of the design cannot be filled.

Fix (pick one, before running anything):
1. Build the matrix-free set-up: p_0 from the rank of the p×p Gram matrix (p_0 = N − rank D, no basis); the centre by projecting the truth, or an ADMM least-squares/projection step with `proj_ker`; `self.B`/`Bmat` only for p_0 = 1 or n̄ ≤ 64; no `sym_basis` list.
2. Or restrict the design to what the set-up can do (say n̄ ≤ 96, where the generic SDP still runs), drop "up to n̄ = 256" from 5.4, the FAST_speedup box and OR1, and delete "Memory is O(n̄²)" in favour of "memory of the iteration".
3. In either case state in 4.5 what the set-up costs, so the claim "without any system of order n̄²" is scoped to the iteration.

Without this the paper promises a scaling law that its own script cannot produce.

---

## 6. Numbered action list

**MAJOR**
- **R3-1** [code vs. claim] above. Fix before the benchmark is run, and make 4.5, 5.4, the box and OR1 agree with whichever option is chosen.

**MINOR**
- **R3-2** [certification] 4.5 (matrix-free paragraph) and `_shrink`. The lower end is feasible for S_0 + shift·I, not S_0; the effect can be O(√shift) near degeneracy. Fix: use the unshifted S_0 + X_int when `slater_margin > shift`, otherwise return `lower_exact=False`; say in the paper "feasible up to the stated shift" or that it holds exactly. Add a test: the returned X has λ_min(S_0 + X) ≥ 0 for the unshifted S_0 (`info["X"]` is available).
- **R3-3** [wording] 4.5: "Its multiplier is PSD by construction, so the repaired certificate built from it is a valid upper bound" → "The repaired certificate is a valid upper bound at every iteration whatever the multiplier is (Lemma 8); the multiplier only sets its tightness." Add "(for S_η when r_c ≤ η)" after "whose value is a lower bound".
- **R3-4** [wording] 4.5: add the per-pair cost of the matrix-free minimax step, O(d² p n̄²) set-up plus a d²×d² eigendecomposition, next to "d²×d² system per pair".
- **R3-5** [tests] `test_fastsdp.py::test_matrix_free_against_conic`. Add a matrix-free run in the no-Slater case (singular Γ_0) and for p_0=1. The present test covers neither. State in the test that the 1e-7 tolerance would not detect a shift effect.
- **R3-6** [layout] Appendix C/D headings away from their tables; table numbering C1/D2.
- **R3-7** [wording] L879: "Danskin" → "KKT".
- **R3-9** [numbers] 4.5 Cost: the "O(n̄⁶)" per iteration is not a measured or cited figure for Clarabel; qualify or drop.
- **R3-10** [wording] Prop. 13(4): say where the left inequality needs r_c ≤ η.

**Author decision**
- **R2-12 (still open)** AI statement: decide the scope (code, proofs, benchmark, drafting) and make Methods, Declarations and the cover letter match.
- **R2-14** fill the post-freeze commit hash and the archive DOI.

## Bottom line

The structure, the proofs of Proposition 13, the 3-solve count and the envelope step all check. The remaining weakness is what the paper says about the matrix-free path. The upper end is certified; the lower end is certified for a slightly shifted fibre, and the set-up cannot reach n̄ = 256. Do R3-1 first. If it is fixed and the benchmark is run, the paper is ACCEPTABLE-PENDING-RESULTS.
