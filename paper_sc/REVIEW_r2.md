# REVIEW_r2: paper_sc/main.tex (Statistics and Computing draft, results blinded)

Reviewer role: demanding S&C referee and copy editor, round 2.
Read: `main.tex` (all 881 lines), `REVIEW_r1.md`, `README_internal.md`, `cover_letter_draft.txt`, `online_resource_1.tex`, `refs.bib` (new entries), `strengthen/scripts/fastsdp.py`, `test_fastsdp.py`, the header of `bench_fastsdp.py`, and the parts of `genkd.py` that the fibre solver calls (`_get`, `interval`, `certificate`, `minimax`).
Looked at `main.pdf` page 5 (Fig. 3) as an image and at its extracted text (38 pages, current with `main.tex`: no `??`, Algorithm numbers 1-4 as in the source).
Ran once: `OMP_NUM_THREADS=1 python3 -m pytest -q strengthen/scripts/test_fastsdp.py` gave 5 passed in 1.4 s. The printed worst differences (lo 2.1e-7, hi 1.5e-7, certificate 9.0e-9, minimax value 7.9e-8, minimax-rule entries 2.6e-5, minimax certificate 9.9e-9) match the numbers in Sect. 5.4.
Nothing was compiled. `out_v44/` and `out_v42/` were not opened. Crossref was queried for 10 DOIs (DOI strings only).

## VERDICT: MINOR (ACCEPTABLE-PENDING-RESULTS once items R2-1 to R2-9 are done)

Round 1 is resolved for every MAJOR except the computational one (M1), which is half resolved: the solver exists and Prop. 13 is correct, but (a) the paper's claims about it are stronger than what the proposition and the code give, (b) one stated source of speed-up is false against the baseline code, and (c) the speed-up itself is still a red box. None of this needs new science. The first four items below are text corrections that decide whether an S&C referee reads Section 4.5 as a contribution or as an overclaim.

---

## 1. Round-1 resolution audit (task 1)

Status key: R = resolved (evidence given), P = partly, O = open.

| r1 item | status | evidence / remaining |
|---|---|---|
| A1/M1 computational contribution | **P** | Intro L141 states it in one sentence; Sect. 4.5, Prop. 13, Alg. 3, `fastsdp.py`, 5 tests; placeholder `FAST_speedup`. Still open: no number, n̄ ≤ 64, no external competitor, and three claims in the text are wrong or overstated (items R2-1, R2-2, R2-3). |
| A2/M2 lead with non-obvious results | R | Necessity, union and misfit are in App. A (L695-724); Sect. 3 keeps Thm 2-3, Cor 4, Props 5-6. |
| A3/M3 decide the claim | R | Intro L123 last sentence ("identification and certification theory ..., software ..., and a diagnostic"); cover letter says the same. |
| A4/M4 literatures | R | Sect. 1.1 (L149-155), 15 new references, Table 1 has the statistical-matching and DRO rows. Table rows match README. |
| B1/M5 intro | R, with a style residue | Pivot paragraph, "Three things are new" (L141), evidence in two sentences, roadmap deleted, Pearl clarification at L125. Residue in section 3 below. |
| B2/M6 Sections 6-7 as record | R | Sect. 5 is one paragraph per study; thresholds in OR1. 5.5 (L576) is still one dense paragraph. |
| B3 section count | R | 6 sections + App. A-D. |
| B4/M7 figures | R for concept figures; P for results | Fig. 3 pipeline present and legible at column width (page 5 image). Fig. 2 stacked, large fonts. `FIG_*` boxes for Figs. 5-8 exist, still placeholders. Files are fig1..fig4 = Fig. 1..4. Captions start "Fig." and have no final full stop. |
| B5/M10 prose | **P** | The listed sentences are gone ("four literatures", "answers are stated", roadmap, "offer as the lesson", process sentences in the abstract). New templated patterns are listed in section 3. The triad "which rules ... how large ... what bound" survives in the Conclusion (L660). |
| C1 Thm 15(4) | R | L387: "we do not claim that the exponent is attained for the value". |
| C2 Prop 8 | R | L703: "each satisfying A1 and A2"; L709 unknown-noise version. |
| C3 Thm 12 conic | R | Thm 9 title and epigraph text (L345-353); Gaussian clause restricted to η = 0 (L353, proof L773). |
| C4 validity vs η | R | "What validity rests on" (L506), proof of Thm 15 last sentence, intro L141. The baseline-λ comparison is deferred to the benchmark (placeholder). |
| C5 A known | R | L484 "H_π known", L506, Limitations L654. |
| C6 A4 and PI-UN in G2F | R | "Assumptions on these data" L606. |
| C7 notation | **P** | Most collisions removed (Δ*, P_0, Φ_π, Υ, ω, N_un, UCB, g_lo/g_hi, β̄, e_+, c_X). The new fibre section and the A→H_π rename introduce new ones (R2-7). |
| C8 nits | R | inf ∅ = 1 (L488, L500); Alg. 4 bet formula (L498) matches the WSR fixed-n plug-in; Alg. 1 norm and η scaling (L405-406); "3.2 times" (L125). |
| C9 ε* todo | R | Breakdown paragraph L724 ends without the sentence. |
| D algorithms | R | Solver policy in 5.1 (L535); one-line cost per box; folds in Fig. 3 and L471. |
| E abstract / compliance | R | Abstract recounted: 206 words (my script), README's variants ≤ 226. 6 keywords. Declarations before the references. |
| E1/M8 AI statement | **O (author decision)** | Methods sentence (L533) is now the neutral form. But L689 still says "All research ideas are the author's own", L688 "carried out all parts of the work", and README itself says code, proof checking and the fibre solver may need declaring. If a tool assisted any of those, the Declarations are inaccurate. Needs the author's decision, not an edit by me (R2-12). |
| E2/H disclosures | R | Rejection sentence and venue bullet are only in `cover_letter_draft.txt`. See R2-13 on how much of that the letter should say. |
| F references | R | eldar2005 DOI (L106), manski2003 series (L199), ville1939 series and number (L254), Clarabel journal version (L281-286; Crossref confirms Math. Program. Comput. 18(4):1279-1361, 21 May 2026), g2f2023data with publisher (L297-304). balestriero2026cwm: I could not re-verify (arXiv API returned nothing); keep the README note. |
| G1-G6 variants | R | Variants present for intro, 5.1, 5.3-5.7, Limitations, Conclusion, last sentence. Header (L11-19) lists CASE_DESCRIPTIVE as unreachable and HOLD as no manuscript. A2 clause is in abstract and conclusion together. COMP_FULL wording is "met the pre-registered coverage criteria". |
| m10 [iicol] | O (known) | Not switched; README says so. Must be done before submission; Table 1 (5 columns of `\parbox{1.55cm}`) and Alg. 3-4 are the risk at 84 mm. |
| n1-n5 | R | all. |

---

## 2. Audit of the fibre-reduced solver (task 2)

### 2.1 Proposition 13, claim by claim

I re-derived each part. Notation as in the paper.

**(1) Risk affine on the fibre.** Correct. By (eq:risk), R = ⟨Q_L,Γ⟩ + ⟨L^T L,N⟩, linear in (Γ,N), and (Γ(x),N(x)) is affine in x, so g_k = ⟨Q_L,X_k⟩ + ⟨L^T L,Z_k⟩. The range [R_c − h_F(−g), R_c + h_F(g)] holds whether or not x = 0 is in F. Code `g_of` matches (it drops the ⟨L^T L,Z_k⟩ term under A2, where Z_k = 0).

**(2) M(a) constant on the fibre.** Correct, and needs exactly A4's "executed action in supp P_A": U X_k U^T + Z_k = Σ_l h_l(a) D_l(X_k,Z_k) = 0 on the support (proof of Thm 3, repeated at L796). The proposition's hypothesis line (L436) lists "A0, A3 and A4", so this is covered, but part (2) should say "for a executed in the support" because (1) and (4) do not need it and a reader will try an off-support pair. The code raises `ValueError` (the `drift` test), which is the right behaviour and is untested (T-6 below). Then min_L R = tr VΓV^T − ‖VΓU^T‖²_M (norm tr(X M^{-1} X^T)), concave in x, so max_F f is a concave quadratic over a compact convex set, Sion applies, and the minimax rule is the best linear predictor at x°. All correct. Code `minimax`, p_0 = 1 branch: stationary point (c − 2 a·b)/(2 a·a) clipped to [x_lo, x_hi]. Verified by hand.

**(3) Dual certificate.** The derivation is correct *given* a dual matrix. Stationarity of g^T x + ⟨Z, S_0 + Σ x_k B_k⟩ gives ⟨Z,B_k⟩ = −g_k, so (Q_L + Z_Γ, L^T L + Z_N) ⟂ ker D, hence lies in the range of the adjoint {(D*_Γ λ, λ_0)}, and Z ⪰ 0 gives the two feasibility inequalities. I also checked the identity behind the gap in (4): R_c + h_F(g) = ⟨λ, D(Γ_c,N_c)⟩ − ⟨Z_N, N_fix⟩ and ⟨λ, D(Γ_c,N_c) − D(0,N_fix)⟩ + tr(L N_fix L^T) is the same number because λ_0 = L^T L + Z_N. Both under unknown and known noise.
*Gap in the statement:* existence of Z requires a Slater point of the fibre LMI (some x with Γ(x) ≻ 0, and N(x) ≻ N_lb without A2). The proposition says "if Z is a dual matrix", which is vacuous when none exists, and the algorithm silently assumes one does. Counterexample (all of A0-A4, A1, A2 hold): d = 2, φ = (1,a) on a support with two or more points, N_0 ≻ 0 known, Γ_0 = diag(I_2, 0). Then m(a) = I + N_0 for every a, the identified set is the single point Γ_0 (Γ_11 = 0 forces Γ_01 = 0), ker D is the line spanned by X = [[0,J],[J^T,0]], F = {0}, h_F ≡ 0. For any L with non-zero skew part and a ≠ a', g(L) ≠ 0, but a dual optimum has ⟨Z,S_0⟩ = 0, so Z is supported on ker Γ_0, so Z_01 = 0 and ⟨Z,B⟩ = 0 ≠ −g. No dual matrix exists. This is exactly the point-identified case of Prop. 6(a) with (C2') failing. The generic dual of Thm 7 is not affected in value (an infimum, not claimed attained), but its minimisers diverge there too (this is the η^{1/2} phenomenon of Prop. 6(c)). The code hides the problem by the shift `S0s = S0 + shift·I`; F becomes a slightly fattened set and Z has norm of order g/√shift. The certificate stays valid after the repair, but it is loose, silently.
Fix: add "and F contains a point with Γ(x) ≻ 0 (for instance Γ_c ≻ 0)" to (3), and a sentence on what Algorithm 3 does otherwise (shift, report the gap, which the code already returns in `info["gap"]`).

**(4) η > 0.** The chain S_c ⊂ S_η (every fibre point has moments D(Γ_c,N_c), at W-distance r_c ≤ η from t̂), inner ≤ outer by weak duality, and the gap ⟨λ, t̂ − D(Γ_c,N_c)⟩ + η‖λ‖_{W^{-1}} ≤ (r_c + η)‖λ‖_{W^{-1}} by Cauchy-Schwarz between ‖·‖_W and ‖·‖_{W^{-1}}, are all correct. Two corrections:
- "If η = 0 and t̂ = m ... both inequalities are equalities" (L445): the right inequality is an equality only for the unrepaired λ, i.e. when γ = 0 and the dual is attained. Say "before the repair" or "up to the repair cost".
- r_c ≤ η is a hypothesis that Algorithm 1 does not guarantee: η = max(1.05ϑ, η_n, 10^{-8}) while the centre is taken in S_{η_c} with η_c = max(1.05ϑ, ϑ + 10^{-7}(1 + ‖t̂‖), 10^{-8}), possibly doubled up to five times (L407-408). So r_c can exceed η, and then the "inner" claim is false. The code has `inner_valid` for this; Algorithm 3 and the Proposition should say that the solver reports whether r_c ≤ η, and that the outer bound is valid either way. Also, `S0s` is shifted (about 1e-9 relative), so even when r_c ≤ η the code's F is slightly larger than the paper's F; harmless but "inner" is then true only up to that shift.

**Complexity ratio.** The algebra is right: p_0 = q(q−1)d(d−1)/4 (τ-odd dimension), m_λ = q(q+1)d(d+1)/4, p_0 + m_λ = n̄(n̄+1)/2 (checked: q = d = 2 gives 1 + 9 = 10), ratio 9 at q = d = 2, 45/21 ≈ 2.1 at q = 4, d = 8, and 1.9 at q = 4, d = 16. Three consequences the text does not draw:
1. As q and d grow, p_0 ≈ n̄²/4 and the PSD variable has ≈ n̄²/2 entries. The fibre is *not* low-dimensional; it halves the variable count. The abstract's "one low-dimensional spectrahedron" and "replaces the n̄(n̄+1)/2-dimensional PSD variable" (L104, L141) are true only for small q, d (p_0 = 1 at q = d = 2; 3 at q = 3, d = 2 or q = 2, d = 3).
2. The Schur-complement count O(m n̄³ + m² n̄² + m³) (L467) describes a dense-Schur interior-point code (SDPT3/SeDuMi type). The software in the paper is Clarabel via CVXPY, whose PSD cone carries a dense Hessian block of size (n̄(n̄+1)/2)², so the per-iteration cost is governed by the cone dimension for both formulations, and the p_0-versus-m_λ ratio need not show up in wall-clock at all. Say that the ratio is a flop count for a Schur-complement solver, not a prediction for Clarabel.
3. Parametrising the equality constraints D(Γ,N) = t̂ by the null space of D is the textbook "eliminate equality constraints" step. The paper's real new content in Prop. 13 is (1)-(2): risk affine on the fibre, M constant, so the minimax SDP becomes a concave QP over the fibre, and the dual certificate falls out of the support problem. Say that, and cite the elimination step as standard.

### 2.2 Does the code match the algorithm and the claims?

Matches: fibre through the centre, F by bisection for p_0 = 1, compiled parametrised programs in x otherwise, g(L), interval, dual matrix, least-squares recovery of λ from a matrix factored once, repair (Lemma 8) with both conditions under unknown noise, minimax by clipping for p_0 = 1, concave QP otherwise, `inner_valid`, `gap` reported. The repair is the part that carries validity, and it is applied to every certificate (`certificate`, `naive_certificate`). Good design: whatever Z comes back, the least-squares step projects onto the range of D* and the repair restores feasibility, so validity does not depend on solver accuracy.

Mismatches and defects:
- **(code-1) Programs per pair.** L467 says "three programs per pair instead of four"; Alg. 3's cost line says "two conic programs" for p_0 > 1. In `solve_pairs`, for p_0 > 1, `interval` makes two support solves, `certificate` makes a third (same g as `hi`: duplicate), `minimax` makes one QP solve, and its certificate of L_o makes a fourth support solve: five conic solves. The saving is available: by the envelope theorem ∇f(x°) = g(L_o), so the dual matrix of the QP's LMI at x° *is* the support dual for g(L_o), and the fourth solve can be dropped; reuse the `hi` solve for the certificate of L and the count is three (hi, lo, minimax). Either change the code or say "four" in the text.
- **(code-2) "Compilation once per model instead of per pair" is not an advantage over the baseline.** `genkd` already builds its sup, cert and minimax problems once with `cp.Parameter`s (`_get(key, build)`, cached in `self._cache`; `genkd.py` L267-270, L375, L429, L454). The sentence in L467 ("The larger gains come from elsewhere: three programs per pair instead of four, compilation once per model instead of per pair, ...") therefore credits the fibre solver with something the generic one already has. After code-1 the remaining real gains are: no conic solve at p_0 = 1, one fewer solve per pair, a smaller variable count. Rewrite the paragraph.
- **(code-3) p_0 = 1 is "closed form" only after a scalar root-find; and it can be made fully closed form.** F = {x : S_0 + xB ⪰ 0}. When S_0 ≻ 0 (the shifted `S0s` is), put M̃ = S_0^{-1/2} B S_0^{-1/2}: then x_+ = −1/μ_min(M̃), x_− = −1/μ_max(M̃), and the null vector at an endpoint is z = S_0^{-1/2} w with w the extreme eigenvector, with z^T B z = μ (right sign automatically). This needs one eigendecomposition per model instead of two bisections, and it removes the next defect.
- **(code-4) Multiplicity at an endpoint.** `support()` for p_0 = 1 takes `z = V[:,0]`, the smallest eigenvector of S_0s + x_± B. If that eigenvalue is multiple (it is in the paper's own Example 1: Γ(x) has eigenvalues 1 ± x, each double, so the endpoints x = ±1 have a two-dimensional null space), eigh returns an arbitrary vector in the eigenspace, and z^T B z can have the wrong sign for a non-isotropic Γ_s; then `max(t,0)` gives Z = 0, ⟨Z,B⟩ = 0 ≠ −g, and the certificate is valid (repair) but loose. In Example 1 every null vector gives z^T B z = −2|w|², so it works there by symmetry; no test covers a case where it does not. The eigenvalue formula in code-3 removes the issue.
- **(code-5) Cost claim.** `_lam_from` multiplies a dense (n̄² + d²) × m_λ pseudo-inverse per pair: O(n̄² m_λ), which is O(n̄⁴) when m_λ ≈ n̄²/4. Alg. 3's cost line (L463: "O(p_0 d n̄² + n̄³)") omits it, and "p_0 d n̄²" overstates the g(L) step (⟨Q_L,X_k⟩ is O(n̄²) per k). Under A1 and A2 the recovery is a projection (Lemma 8: Y ← Π_+ Y), O(n̄²); use it, or state the true cost. Set-up also stores an n̄² × m_λ dense matrix and takes its pinv (SVD).
- **(code-6) "Exactly feasible" is real-arithmetic language.** `repair` takes γ·(1 + 10^{-12}) + 10^{-15}; if the computed λ_min is ≥ 0 and γ = 0 there is no margin at all, and the relative slack is relative to γ, not to ‖Y‖. The theorem-level validity (Thm 15) is for exact feasibility. In L467 and L572 write "feasible to rounding error, with a relative margin" or add a rigorous margin (γ += c·ε_mach·n̄·‖Y‖). The same remark applies to the genkd repair.
- **(code-7) Stale labels.** `fastsdp.py` docstring (L1): "Section 4, Algorithm 4"; the fibre solver is Algorithm 3 in Sect. 4.5. `online_resource_1.tex` L86 says "Algorithm 2 and Algorithm 4"; should be 2 and 3 (the PDF repeats it). Also the code calls p_0 `kappa`; the paper uses κ for the stability constant. Rename in the docstring at least.
- **(code-8) Silent degradations.** When `den ≈ 0` in `support()` the code sets t = 0 (Z = 0) without a flag; the user sees only a large `gap`. Return a flag in `info`.

### 2.3 Are the tests adequate?

For the claims in Sect. 5.4 as written (agreement on four configurations with n̄ ≤ 6, sandwich in the relaxed case, L_id point interval, naive certificate valid and looser) they are correct and fast, and the numbers reported in the paper equal the numbers printed. They are not adequate for a solver that Algorithm 3 and the abstract present as general:
- **T-1.** Every instance has Γ_0 = BB^T + 0.05 I, so F always has an interior and endpoints are generic and simple. Nothing tests (code-4), the Slater counterexample above, or point identification with singular Γ_0 (Prop. 6(a)); these are the cases the paper's own Sect. 3.3 is about.
- **T-2.** No independent closed form: the only reference is `genkd`, which is itself solver-based. Add Example 1 (d = 2, φ = (1,a), N = 0): F = [−1,1], reuse/symmetric/World-B risks 2.0/1.6/6.4 at a = −0.5, a' = 0.5, minimax L = L_sym with value 1.6, interval for L_sym + ℓJ, and the Thm 10(5) clip formula for random d = 2, q = 2 instances.
- **T-3.** Two random pairs per configuration, one relaxed instance per configuration, only known noise in the relaxed test, no relaxed test for unknown noise or poly2. Run ≥ 30 pairs per configuration; it costs seconds.
- **T-4.** No primal property test: sample feasible x in F (shrink random directions toward the centre), assert g(L)^T x lies in the computed interval and f(x) ≤ the minimax value; this does not depend on any other solver.
- **T-5.** d is fixed at 2, n̄ ≤ 6. Add d = 3 and q = 2 (p_0 = 3, tests the `A` matrix with d² = 9 rows) and one n̄ = 16 instance (conditioning, bisection tolerance, the pinv).
- **T-6.** Untested: `solve_pairs`; the `drift` ValueError for an off-support executed action; `inner_valid = False` (r_c > η) and what is returned then; the kappa = 0 branch; the shift when the centre is infeasible at 1e-9.
- **T-7.** Tolerances are loose: TOL = 2e-4 against observed 2e-7, and 5e-3 for the rule against 2.6e-5. Tighten to 1e-5 and 1e-3; they will not flake, and they will then catch regressions. The paper quotes "below 2×10^{-4}" (L467), which is the test threshold, not the observed value, and sits next to the observed values in L572; give the observed values only.
- **T-8.** The test file is described in OR1 as outside T0; fine, but the paper's Code availability says the confirmatory run is bound to `d2cef6f` while `fastsdp.py` and its tests are post-freeze; give the commit that contains them.

---

## 3. Fresh read (task 3)

### 3.1 Overclaims that need an edit now (not prose polish)

- **Abstract L104:** "All per-pair programs reduce to one low-dimensional spectrahedron shared by every query, which is closed-form in the smallest case." Three problems. (i) "low-dimensional": see 2.1; (ii) for η > 0 the reduction gives inner bounds on the S_η interval and a valid outer certificate, not the S_η program (Prop. 13(4)); the Limitations paragraph (L654: "The fibre solver gives inner bounds for η > 0") admits it but the abstract, intro and conclusion do not; (iii) "closed-form in the smallest case" is q = d = 2 (p_0 = 1) after a scalar root-find. Suggested: "At the identified set (exact moments) every per-pair program reduces to a fixed spectrahedron in dim ker D coordinates shared by all queries; it is closed-form when that dimension is one, and it brackets the statistical relaxation otherwise."
- **Intro L141:** "all of them, for every query pair and every rule, reduce to one fixed spectrahedron ... which replaces the n̄(n̄+1)/2-dimensional PSD variable". Same corrections; the "all of them" is only at η = 0 or with the bracketing meaning.
- **Conclusion L660:** "Each of these is a conic program over one spectrahedron of dimension dim ker D, and the certificate remains valid when the set is estimated badly." The first clause is again η = 0; the second is true (weak duality) and is the paper's best sentence.
- **Cost paragraph L467:** "compilation once per model instead of per pair" is already true of `genkd` (code-2).
- **L508 numerical slip:** "in 68% of samples it misses without any exceedance": with Pr(g = 500) = 0.002 and n = 200, Pr(no exceedance) = 0.998^200 = 0.670. Write 67%.
- **L671 last sentence:** "...when both hold no factual-only rule can do much better." The headroom is measured against a privileged oracle fitted on all four traits, from pre-freeze looks, not against every factual-only rule. Say "a factual-only rule is unlikely to beat shrinkage by much on these data".

### 3.2 Templated or mechanical prose (quotes)

1. L141 "Three things are new. On identification, ... On computation, ... On certification, ..." The numbered-triplet opener, three parallel "On X, we ..." sentences. The computation sentence is about 90 words with three nested clauses. Split it, and replace the stock opener with the statement of the first result.
2. L141 "Pre-registered studies check the population identities, finite-sample accuracy, certificate coverage and the cost of the programs" (four-item noun list) followed by a one-clause evidence sentence. Fine as content; as prose it repeats the list that is in the abstract and Sect. 5.1 (L515: "gates for the software and population check, for the proofs, for certificate coverage ... and for finite-sample accuracy"). Keep it once.
3. L660 "it settles three practical matters: which rules have a risk the data fix, how large the risk of any other rule can be, and what bound a held-out sample certifies." This is r1's forced triad, almost verbatim, and "Each of these is a conic program" is the r1 closer in a new dress.
4. L660 "the useful output is often a statement that little can be transported, and the bounds make that statement quantitative." Closing aphorism; the paper has not shown "often".
5. L123 "A model of the average outcome of each action does not answer such questions; what matters is how the part of the outcome that the average misses, the unit's own disturbance, would have acted under the other action." Semicolon contrast with stacked appositives; split into two sentences.
6. L125 "it is not an individual counterfactual in the structural sense of Pearl (2009), and nothing is claimed about a unit's realised potential outcome." Needed, but "and nothing is claimed about..." repeats the point; cut the second clause.
7. L449 "Part (2) generalises ... and part (3) gives ... so the separate dual program of Algorithm 2 disappears." Fine; but "disappears" is the fifth place that promises a saving the code does not deliver (code-1).
8. L467 "The larger gains come from elsewhere:" followed by a three-item list. Sales-style turn, and the list is partly wrong.
9. L515 "A family of claims enters this paper only if the label allows it." Process voice in the middle of the design paragraph; fine for a registered report, but a methods reader would prefer the rule once, in OR1.
10. L572 "...is run on the same synthetic design only after the confirmatory run has ended, so that it cannot disturb the pre-registered timings." Future tense and housekeeping; after the run this becomes one sentence, "run after the confirmatory run on the same design".
11. L652 "The paper adds the identification layer that makes these tools usable without an analyst-chosen uncertainty set". Acceptable; "layer" and "usable" are the register of a sales sheet. "...removes the analyst's choice of uncertainty set" says it.
12. L104 "Open software with exact tests accompanies pre-registered studies" (abstract): vague subject-verb; "We provide open software (name) and report pre-registered studies of ..." with the name of the software once.
13. Dashes: only one `---` remains, inside a RESULT box (L619). Fine.

### 3.3 Notation introduced or exposed by the new section (item R2-7)

- **Z** is the noise component of a null-space element (X_k,Z_k) in (1) and the dual matrix Z = diag(Z_Γ,Z_N) in (3) of the same proposition: ⟨Q_L,X_k⟩ + ⟨L^T L,Z_k⟩ and ⟨Z,B_k⟩ = −g_k side by side. Rename the dual matrix (e.g. 𝒵 or Θ).
- **g** is the gradient vector g(L) in Prop. 13 and the per-unit statistic g_i in Thm 15, Alg. 4, App. B; **x** is the fibre coordinate and x_i the clipped statistic. Rename the gradient (ζ(L), say).
- **H** is the context (L187, L484: "(H_i,a_i,ϱ_i)") and H_π the design matrix E_π[hh^T], in the same sentence of Thm 15: "Let (H_i,a_i,ϱ_i)_{i≤n} be i.i.d. ... and H_π known". This was introduced by the rename A → H_π in r1. Use another letter for the design matrix (𝔥_π, or Ψ_π).
- **h** is the product basis h_l and h_F, h_𝒟 are support functions; **B_k** are LMI matrices and B, B_j are loading matrices (L191, Prop. 6); **S_0** is the LMI constant, S_L is I − L − L^T (Prop. 11), 𝒮 the identified set. Acceptable with subscripts, but B_k vs B_j in one paper is avoidable (B_k → Λ_k is taken; use 𝔅_k).
- **z** is the standard-normal quantile (Prop. 14), the binary code, and the null vector in Alg. 3 step 4.
- The notation table (L849-875) lists p_0, 𝔽, centre but not r_c, h_𝔽, g(L), R_c, the LMI data, f(x), or the dual matrix.

### 3.4 Cross-references and consistency

- OR1 L86: "Algorithm 2 and Algorithm 4" for the fibre benchmark; Alg. 3 is the fibre solver (main PDF text confirms). Docstring of `fastsdp.py` has the same error (code-7).
- Fig. 3 caption (L179) and Sect. 4.4 (L396): Sect. 4.4 introduces "Algorithms 1 and 2 ... implemented in genkd" and does not mention Algorithm 3 or `fastsdp`; the reader first meets the module name at L467. Add one clause at L396.
- Prop. 13 (4) says "the interval of Theorem 7"; fine. Prop. 13's equality case should read "up to the repair" (2.1).
- L572 states the test numbers (2e-7, 9e-9, 8e-8) and L467 states "below 2×10^{-4}" for the same test; keep one.
- Intro L141 cites Algorithm 3 for p_0 = 1 "closed-form"; Alg. 3 step 1 uses bisection. Consistent once code-3 is applied.
- Theorem/assumption consistency: Prop. 13 needs A4's support clause for (2) (said above); the certificate Thm 15 needs the A0 equal-noise assumption and H_π known (stated). Thm 15's proof step (iii): factors ≥ 1 − β̄ because m − x_i ≥ −(1−m) and β_i ≤ β̄/(1−m): checked. Monotonicity in m: checked.
- Wording check on COMP variants vs Prop. 13: none of the variants mentions the fibre benchmark, which is correct, as it is exploratory. But under THEORY_NOTE the abstract still has the fibre sentence; fine since it is theory.

---

## 4. Does the computational contribution now suffice for S&C? (task 4)

**Honest assessment: borderline, and currently unevidenced.** What an S&C editor can now see: an identified, one-sentence statement; a correct structural result (risk affine on the fibre, M constant, minimax = concave QP over the fibre, certificate from the support dual, validity independent of η); an exactly-feasible repair; a betting certificate; tests; a pre-registered scalability study. What weakens it: (a) the benchmark that is supposed to show the gain is a red box and is post-freeze; (b) the factor in variables is ≈ 2 for any large q, d and the Schur-complement cost model does not describe Clarabel; (c) the baseline already caches compilation; (d) the reduction is exact only at η = 0; (e) n̄ stops at 64 and there is no external baseline (r1 asked for one); (f) the one case with a dramatic gain (p_0 = 1, q = d = 2) is the smallest problem there is.

**The single change I would make (does not touch the frozen design).** Replace the conic solve in the p_0 > 1 branch of Algorithm 3 by an eigenvalue-optimisation solver, and benchmark beyond n̄ = 64. The fibre problem is max g^T x subject to λ_min(S_0 + Σ x_k B_k) ≥ 0, and the repair needs only a λ_min. Both are Lanczos-type operations that cost O(n̄²) per matrix-vector sweep and scale to n̄ in the hundreds to thousands, where Clarabel/SCS on the generic n̄(n̄+1)/2 PSD variable cannot run. A spectral-bundle, or barrier-plus-Lanczos, method gives that in a few hundred lines, reuses the existing tests as the oracle for n̄ ≤ 16, and gives the paper what r1 asked for and the editor will look for: a scaling law that differs from the generic one. Report it as exploratory, after the confirmatory run (it does not enter any gate). Cost: one to two weeks.
Fallback if that is not feasible before submission: keep the solver as is, delete the speed-up framing, headline the structure result (affine risk, constant M, concave QP, certificate from the support dual, p_0 = 1 in closed form via the eigenvalue formula of code-3), and run the benchmark with the many-pairs sweep extended to 1000 pairs and one external baseline (SCS on the same generic program). An S&C referee will accept an honest constant-factor result; it will not accept the abstract as written next to a benchmark that shows a factor of 2.

---

## 5. Compliance and references (task 5)

**Compliance.**
- Abstract 206 words (own count: LaTeX stripped, math = 1 word); README's variants ≤ 226. Keywords 6. Statements and Declarations precede the references. Data availability has a DOI and licence; Code availability has a URL and a `\todo` for the archive DOI.
- **AI statement (R2-12), author decision.** L533 (neutral) is fine as a Methods sentence. L688-689 still state "carried out all parts of the work" and "All research ideas are the author's own". README correctly says that if a tool assisted the code (`fastsdp.py`, tests, benchmark), proof checking or the decision code, the Declarations need to say so; the journal's rule, as I understand it, is that use beyond language editing is documented in Methods. Decide, then make L533, L688 and L689 agree. I did not edit any of them.
- **Cover letter (R2-13).** The "Submission history" paragraph now carries both the two earlier editorial declines and the sentence that an earlier protocol "committed not to submit reduced outcomes ... to this journal" and was withdrawn. The second item is a private pre-registration matter, reads as venue-shopping to an editor, and has no scientific content; I would delete it. The first can stay as one neutral sentence, or go.
- **Code availability (R2-14).** The sentence implies that the listed modules sit under the frozen commit. Say "the `fastsdp` module and its tests were added after the freeze (commit ...)".
- `[iicol]` is still pending (m10, known).

**References (8 of the 15 new ones, plus 2).** Crossref lookups on the DOI of each; fields compared with `refs.bib`:

| key | result |
|---|---|
| rubin1986 | JBES 4(1):87-94, 1986, Rubin; title matches. OK. |
| browne2001 | MBR 36(1):111-150, 2001, Browne; title matches. OK. |
| beran1992 | Ann. Statist. 20(4):1970-1984, 1992, Beran and Hall; title matches. OK. |
| hoderlein2010 | Econometric Theory 26(3):804-837; authors and title match. Crossref "issued" is 2009 (online first); volume year is 2010. OK, keep 2010. |
| delage2010 | Oper. Res. 58(3):595-612, 2010. OK. |
| wiesemann2014 | Oper. Res. 62(6):1358-1376, 2014; Wiesemann, Kuhn, Sim. OK. |
| dahabreh2020 | Stat. Med. 39(14):1999-2014, 2020; all five authors. OK. |
| bendavid2010 | Mach. Learn. 79(1-2):151-175; six authors match. Crossref issued 2009 (online); volume year 2010. OK. |
| alvarez2012, pearl2014 | OK (FnT ML 4(3):195-266; Stat. Sci. 29(4):579-595). |
| goulart2024 (extra) | Math. Program. Comput. 18(4):1279-1361, 21 May 2026, Goulart and Chen. OK; key says 2024 and prints 2026, harmless. |

Not re-verifiable by me: kallus2019 (PMLR 89:2281-2290, no DOI; consistent with my recall), balestriero2026cwm (arXiv 2611.24778; the arXiv API gave no answer). Nit: `wackernagel2003` is the third edition; add `edition = {Third}` if the bst prints it; `rassler2002`, `dorazio2006`, `rosenbaum2002` consistent with my recall.

---

## 6. Numbered action list

**MAJOR (fix before the verdict is filled)**
- **R2-1 [overclaim] abstract L104, intro L141, conclusion L660.** "All per-pair programs reduce to one low-dimensional spectrahedron" is true at η = 0 only; for η > 0 the fibre gives inner bounds and a valid outer certificate; p_0 ≈ n̄²/4 is not low-dimensional. Rewrite as in 3.1; align with Limitations L654.
- **R2-2 [false claim] L467.** Delete "compilation once per model instead of per pair" (genkd caches its parametrised problems: `genkd.py` `_get`). State the real gains. Mark the (q+1)(d+1)/((q−1)(d−1)) ratio as a flop count for a Schur-complement solver, not for Clarabel, and that p_0 + m_λ = n̄(n̄+1)/2 so the variable count is at best halved for large q, d.
- **R2-3 [claim vs code] L467, Alg. 3 cost line L463, `fastsdp.py`.** "Three programs per pair" is not what the code does (five conic solves for p_0 > 1). Use the QP's dual matrix at x° as the certificate of L_o (envelope theorem) and reuse the `hi` solve, or state four. Fix the per-pair cost line (O(n̄² m_λ) lstsq; O(p_0 n̄²) for g) or replace the lstsq by the τ-even projection under A1-A2.
- **R2-4 [Prop. 13, hypothesis] L440.** Add the Slater condition to (3) (or Γ_c ≻ 0), with the point-identified singular counterexample of 2.1 in one sentence; say what Algorithm 3 does without it. In (4), "both inequalities are equalities" → "up to the repair"; state that the solver reports whether r_c ≤ η (the centre of Alg. 1 does not guarantee it).
- **R2-5 [solver correctness] `fastsdp.py` `support()`, p_0 = 1.** Use the eigenvalue formula (x_± = −1/μ_{min/max} of S_0^{-1/2} B S_0^{-1/2}, null vector S_0^{-1/2} w) instead of bisection and an arbitrary eigenvector. It fixes multiplicity at endpoints (Example 1) and removes the bisection cost term in L467.
- **R2-6 [tests] `test_fastsdp.py`.** Add T-1 to T-6: Example 1 closed form (F = [−1,1], 2.0/1.6/6.4), clip formula for d = 2, q = 2; a point-identified singular Γ_0 case (certificate valid, gap reported); a primal sampling check; ≥ 30 pairs per configuration; d = 3 and n̄ = 16; `solve_pairs`, the `drift` error, `inner_valid = False`. Tighten the tolerances (T-7).
- **R2-7 [notation] Prop. 13, Thm 15, Table 4.** Rename the dual matrix Z (clashes with Z_k), the gradient g(L) (clashes with g_i), the design matrix H_π (clashes with the context H in the same sentence of Thm 15), B_k (clashes with B_j). Extend the notation table with r_c, h_𝔽, g(L), R_c, f(x).
- **R2-8 [computational evidence].** After the run: fill `FAST_speedup`; add the single change of section 4 (matrix-free eigenvalue-optimisation path, n̄ beyond 64) or the fallback. Without a number this section is a claim without evidence.
- **R2-12 [compliance, author decision] L533, L688, L689.** Decide what the AI statement must cover (code, proof checking, benchmark, decision script, drafting) and make Methods and Declarations agree with each other and with "carried out all parts of the work".

**MINOR**
- **R2-9 [numeric] L508.** "68%" → 67% (0.998^200 = 0.670).
- **R2-10 [prose] items 1-12 of 3.2.** Rewrite the "Three things are new" paragraph (two paragraphs: result, then software and certificate), the Conclusion's triad and closers, the L467 "larger gains" sentence, and the L671 last sentence (3.1).
- **R2-11 [cross-reference] OR1 L86 and `fastsdp.py` L1.** "Algorithm 4" → "Algorithm 3" for the fibre solver. Add one clause at L396 introducing `fastsdp` and Alg. 3. Keep one set of agreement numbers (L467 vs L572).
- **R2-13 [cover letter].** Delete the pre-registration venue sentence; keep or shorten the editorial-decline sentence.
- **R2-14 [code availability] L686.** Name the commit that holds `fastsdp.py`, its tests and `bench_fastsdp.py` (post-freeze).
- **R2-15 [numerics wording] L467, L572.** "exactly feasible by construction" → "feasible to rounding error, with a relative margin" (or add a rigorous margin in `repair`); apply to both solvers.
- **R2-16 [software] `fastsdp.py`.** Flag degenerate dual recovery (`den ≈ 0`) in `info`; rename `kappa` to `p0`; note the shift of S_0 in the docstring ("fibre inner bound holds up to shift").
- **R2-17 [reference nit].** `wackernagel2003`: add the edition. `m10`: switch to `[iicol]` and re-check Table 1 and Algorithms 3-4 at 84 mm.

**NIT**
- n1. Notation table: no entry for ϰ vs κ distinction (κ stability constant; `kappa` in the code is p_0).
- n2. L467 cites `vandenberghe1996` for the Schur-complement cost; a solver-specific reference (e.g. a primal-dual SDP solver paper) fits better.
- n3. Fig. 3 box text is 7.6 pt; fine at text width, check at column width with the `[iicol]` switch.

## Bottom line

The theory is correct, the new proposition is right in (1), (2) and (4) and right in (3) once a Slater condition is added, and r1 is closed except for the compliance decision and `[iicol]`. What remains is making the paper say exactly what the fibre solver is: an exact reduction at the identified set that halves the variable count in general, collapses to a closed form for the smallest problems, and brackets the statistical relaxation; its certificate is valid whatever happens. The edits R2-1 to R2-7 do that in a day; R2-8 is what moves the S&C odds, and the matrix-free eigenvalue solver is the version of it that gives the computational contribution a scaling law of its own.
