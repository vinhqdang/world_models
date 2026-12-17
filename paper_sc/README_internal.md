# paper_sc: Statistics and Computing manuscript (internal notes)

Status: revision r3 of the draft (responds to `REVIEW_r3.md`; r2 to `REVIEW_r2.md`, r1 to `REVIEW_r1.md`), written before the v4.4 confirmatory run ends. Every
confirmatory result is a red placeholder. Not committed or staged.

## Points for the author (decisions only you can make)
- **AI-use disclosure (please decide).** The Methods sentence is "Generative AI tools were used to support the writing of
  this manuscript; see Statements and Declarations." The Statements and Declarations keep the author's declaration verbatim;
  the author-contribution item is now only "Q.-V. D. is the sole author." (the r1 phrase "carried out all parts of the work"
  was removed).
  Statistics and Computing's policy may also require disclosure of AI assistance with code, proof checking or analysis
  (for example the fibre solver `fastsdp.py`, its tests and benchmark, the proof review, or the decision code). Whether and
  how to declare that is the author's decision; REVIEW_r1 item E1/M8 raised it. The cover letter has a bracketed reminder.
- The rejection history and the withdrawn venue commitment are now only in `cover_letter_draft.txt`; edit or delete there.
- `[iicol]` (m10) is now switched on: Table 1 and Fig. 3 span both columns, Appendices C-D are set on one-column pages
  (`\onecolumn`, r3) so that their headings stay with Tables C1 and D1, long displays are broken for the 84 mm column;
  0 overfull boxes. Checked as images: Table 1, Fig. 3, Algorithm 3. Removing `iicol` from the
  class options gives the single-column version (40 pages) with no other change.
- Code availability has a `\todo` for the hash of the post-freeze commit that adds `fastsdp.py`, its tests and the benchmark
  (to be filled at submission), next to the frozen confirmatory commit `d2cef6f`.
- APC question (JOURNAL_REQUIREMENTS section 0) is open.
- Fig. 1(a) still uses the "fault" wording; the intro now says "perturbed robot arm". Redraw panel (a) if a referee objects.

## Files
- `main.tex`: manuscript (sn-jnl, `[iicol]` two columns, author-year `sn-mathphys-ay`). 30 pages in the last build
  (two columns, r3); 40 pages in single column (r2 count).
- `online_resource_1.tex`: Online Resource 1 (pre-registered gates, thresholds, worlds, cells, case-study criteria and the
  pre-known-fail table, pre-freeze history and changes before the run, exploratory benchmark box). 4 pages.
- `cover_letter_draft.txt`: cover-letter draft with the submission history (moved out of the manuscript).
- `refs.bib`: 57 entries (r2 adds boyd2011admm, wen2010admm, both checked against Crossref on 2026-12-17).
- `figs/tikz/`: files now match figure numbers: `fig1_two_worlds` (Fig. 1), `fig2_identified_set` (Fig. 2; panels stacked
  vertically, fonts 8.6 pt, no down-scaling at text width), `fig3_pipeline` (Fig. 3, new: folds A/B/C and Algorithms 1-4),
  `fig4_geometry` (Fig. 4). Planned result figures 5-8 are RESULT boxes `FIG_finite_n`, `FIG_coverage`, `FIG_dm_shares`,
  `FIG_g2f_ceiling`; stubs in `strengthen/scripts/plot_sc_results.py` (do not run before the verdict).
- Build: copy the folder to `$TMPDIR` and run `pdflatex main && bibtex main && pdflatex main && pdflatex main`;
  `pdflatex online_resource_1` twice. Last build (r3): 0 errors, 0 undefined references, 0 overfull boxes (both files); `main.log` of that build is kept
  in this folder (149 underfull hboxes, 30 underfull vboxes during output, none from the paragraphs added in r3).

## Structure after r1 (6 sections, appendices A-D)
1 Introduction (motivation; object = second-moment BLUP-type prediction, not a Pearl individual counterfactual; the
identification idea; "three things are new" incl. the computational contribution; evidence in two sentences) with 1.1
Related work (prose) and Table 1 (rows: RC BLUP, statistical matching / PSD completion, joint potential outcomes,
PI decision rules, robust minimax estimation, DRO with moment ambiguity, this paper). Fig. 3 pipeline replaces the roadmap.
2 Model and the factual map. 3 Identification (Thm 2-3, Cor 4, Props 5-6; Lemma 1 is in Section 2; a short paragraph points to the
robustness appendix). 4 Computation and certification (dual + repair, minimax, A1-A2 structure, q = 1, plug-in,
Algorithms 1-2, **4.5 fibre-reduced solver: Prop 13 + Algorithm 3 + cost paragraph**, 4.6 certificates incl. Algorithm 4).
5 Numerical studies and a case study (5.1 design + protocol history + AI sentence + software/solver policy; 5.2-5.6 one
paragraph per study; 5.7 case study). 6 Discussion. Appendix A robustness to the basis (necessity, union, misspecification,
breakdown); B proofs (incl. the new Prop 13); C status table; D notation.

## REVIEW_r1 item -> resolution (theorem numbers in the review are those of r0; r1 numbers: Thm 7 dual, Thm 9 minimax, Thm 12 plug-in, Prop 13 fibre, Prop 14 split-sample, Thm 15 betting, Thm 16 necessity, Props 17-18 union/misfit)
| item | resolution (location in main.tex unless stated) |
|---|---|
| A1 / M1 computational contribution | One-sentence statement in the intro ("Three things are new"). New fibre-reduced solver: Prop. `prop:fibre`, Algorithm `alg:fibre`, cost paragraph (Sect. 4.5); code `strengthen/scripts/fastsdp.py`, tests `test_fastsdp.py` (5 tests pass, < 1 s), benchmark `bench_fastsdp.py` (NOT run; exploratory, refuses to run without `--after-confirmatory`); placeholder `FAST_speedup` with time vs number of query pairs (1-160) and n; set-free certificate ratio as the C4 baseline. n beyond 64 not added (would change the frozen SC design); the log-log slope stays in `SC_time`. |
| A2 / M2 lead with non-obvious results | Thm 7 (necessity), Props 8-9 (union, misfit) and the breakdown paragraph moved to Appendix A; Section 3 keeps Thms 1-3, Cor 4, Props 5-6. |
| A3 / M3 decide the claim | Reframed in intro para 1 ("identification and certification theory..., software..., and a diagnostic"), and in the cover letter. No new data set. |
| A4 / M4 missing literatures | Sect. 1.1 Related work (prose): statistical matching (Rubin 1986, Rässler 2002, D'Orazio et al. 2006), coregionalisation (Wackernagel 2003, Álvarez et al. 2012), factor rotation (Browne 2001), random-coefficient identification (Beran & Hall 1992, Hoderlein et al. 2010), DRO (Delage & Ye 2010, Wiesemann et al. 2014), transportability / domain adaptation / sensitivity (Pearl & Bareinboim 2014, Dahabreh et al. 2020, Ben-David et al. 2010, Rosenbaum 2002, Kallus et al. 2019). Table 1 gains the statistical-matching and DRO rows. |
| B1 / M5 intro after para 3 | Rewritten: pivot paragraph without staged questions; "three things are new" paragraph; evidence cut to two sentences; roadmap deleted (pipeline figure); Pearl clarification in para 2. |
| B2 / M6 Sections 6-7 as experimental record | One paragraph per study; thresholds, cell/world definitions, the 14-test list, claim lists and the pre-known-fail table moved to Online Resource 1. |
| B3 section count | 6 numbered sections (was 8) + appendices A-D. |
| B4 / M7 figures | Pipeline figure added (Fig. 3); Fig. 2 fonts enlarged and panels stacked; result figures 5-8 planned as `FIG_*` boxes with plotting stubs; files renamed to match numbers; captions start "Fig." (class) without trailing full stop. |
| B5 / M10 prose | Listed sentences removed or rewritten (staged questions, "four literatures", "answers are stated...", the four-item lists, roadmap, "offer as the lesson", "not a claim that", process sentences in the abstract, two-sentence conclusion); `\paragraph` labels reduced; Disclosures bullets gone. "Kernel" now never used for ker D or K: "null space" (ker D), "cross-covariance" (K), "virtual skew term" (Δ*); title without "kernels" (new title as suggested). |
| C1 / m1 Thm 15(4) | Now: the set can be as wide as η^{1/2} (Prop. 6(c)); a value gap of that order needs Q_L along the wide direction; exponent not claimed for the value. |
| C2 / m2 Prop 8 | "each satisfying A1 and A2", plus the unknown-noise version in one sentence. |
| C3 / m3 Thm 12 | Renamed "one conic program"; SOC term and quadratic stated with the epigraph reformulation; Gaussian/measurable claim restricted to η = 0 (proof updated). |
| C4 / m4 certificate validity | Paragraph "What validity rests on" (Sect. 4.6): validity uses weak duality only; S_η and η affect tightness; set-free baseline λ defined; comparison in the exploratory benchmark. Also stated in the intro and at the end of the proof of Thm 17. |
| C5 / m5 design matrix | Thm 17 now says H_π known; paragraph says when it is known and that the theorem does not apply when estimated; in Limitations. |
| C6 / m5 A4 and PI-UN in G2F | New paragraph "Assumptions on these data" (5.7): A4 conditional on the hybrids present; equal noise contradicted; PI-UN reported as a rule, not a guaranteed bound. |
| C7 / m6 notation | D* (adjoint) vs virtual skew term -> Δ*; skew part D_Γ -> Δ_Γ; P -> Φ_π, projector -> P_0; A (design) -> H_π, A_jk -> Υ_jk, A = M-N_lb -> G_max, action set -> 𝔸; bin b -> ω; U (unshared) -> N_un, U_n -> UCB_n; s -> z (codes), γ (repair), c_N (Thm 17), ϰ (singularity degree); range of g -> [g_lo, g_hi]; bets -> β_i, cap -> β̄; c in Prop 6(c) -> c_X; λ_+ -> e_+; Prop 9 λ -> ι_φ; T_L -> ŷ_L; TRU statistic -> Ξ̂; W(a) -> Λ(a); residual bound B -> ρ̄; Jung k -> k_D; η: W-norm vs Frobenius stated in Alg. 1 and after Thm 15; L_c always "minimax-regret rule". Notation table extended. |
| C8 / n2 | inf ∅ = 1 in Thm 17 and Alg. 4; exact WSR fixed-n predictable plug-in bet formula in Alg. 4 (matches `bounds.py`); Alg. 1 centre norm stated (joint Frobenius); η scaling in Alg. 1; "3.2 times" (n1). |
| C9 / m7 ε* todo | Sentence and \todo deleted. |
| D algorithms | Solver policy moved from Alg. 2 to "Software and environment" (5.1); one-line cost in every box; Alg. 2 "hi" vs range resolved by [g_lo, g_hi]; g_lo irrelevance for validity stated; folds end-to-end in Fig. 3. |
| E table / m10 | Abstract now 206 words without the label clause (was 232); every variant ≤ 226 (below). [iicol] not switched (see points for the author). |
| E1 / M8 AI statement | Methods sentence replaced exactly as required (no negative claim); declaration unchanged; "internal" reviews reworded (author's own pre-freeze review, not independent peer review); flag above. |
| E2 / m8, H disclosures | Rejection sentence and venue-commitment bullet removed from the manuscript (now in the cover letter). Scientific history kept in Sect. 5.1 "History of the protocol" and Online Resource 1 S8. |
| F / m9 references | eldar2005 DOI added; manski2003 series; ville1939 series + number (verified via the Mathematical Gazette review record: Monographies des Probabilités, fascicule III, Gauthier-Villars 1939); goulart2024 -> journal version (Math. Program. Comput. 18(4):1279-1361, 2026, DOI 10.1007/s12532-026-00320-7; key kept); balestriero2026cwm verified on arXiv (authors, title, 2611.24778). |
| n3 figures | Files renamed to fig1..fig4 = Fig. 1..4. |
| n4 "four literatures"/README table | Phrase removed; this README describes Table 1 as it is. |
| n5 g2f2023data | `publisher = {CyVerse Data Commons}` + note (kept @misc; the bst has no @dataset type). |
| G1 / M9 variants | Variants added for: intro evidence sentences, Sect. 5.1 label box and history paragraph, 5.3 (design sentences under COMP_POP_ONLY/THEORY_NOTE), 5.4, 5.5, 5.6, 5.7 (CASE_DROPPED: which paragraphs survive), Limitations (CASE_DROPPED and COMP_POP_ONLY), conclusion box and last sentence (deleted under CASE_DROPPED). Contributions list was replaced by prose; its empirical clauses are covered by the intro variant. |
| G2 CASE_DESCRIPTIVE | Header note: unreachable (TRU adopted); same in Online Resource 1 S1. |
| G3 A2 clause | Abstract and conclusion both carry optional A2 variants, kept together or not at all. |
| G4 overclaim | COMP_FULL now "met the pre-registered coverage criteria (minimum ...)" and "median time per pair at n = 64 was ... s"; SC variant says "as measured". |
| G5 HOLD | Header note and comment in 5.2: failures of T0/N1_pop/N4_pop mean no manuscript. |
| G6 figure placeholders | `FIG_*` boxes and `FAST_speedup` added. |

## Abstract word counts (LaTeX stripped, a math expression = 1 word, hyphenated compounds = 1 word)
| variant | words |
|---|---|
| no label clause (base) | 206 |
| COMP_FULL | 210 (+A2_EXCESS_DETECTED 217, +A2_EXCESS_NOT_DETECTED 218) |
| COMP_NO_CERT | 216 (223, 224) |
| COMP_POP_ONLY | 218 (225, 226) |
| THEORY_NOTE / CASE_DROPPED | 208 |

## Placeholders (red boxes; key = criterion name in decide_v4_4.py unless marked)
label (x3: abstract, 5.1, conclusion), deviations, T0_software, N1_pop, N4_pop, theory_exact, FINITE_N, N1_acc, N4_n, N2,
SC_solve, SC_valid, SC_dual, SC_time, C1_strict, C1_nonvacuous, C1_dm, C1_misspec, C2_tight_lid, C3_clt, I3_adopt,
table_cert, D1_oracle, D2_gain, D3_vs_hh, G_R1_oracle, G_primary, G_secondaries, table_g2f, KNCOV_counts_pair1,
TRU_reject. New, not criteria: FIG_finite_n, FIG_coverage, FIG_dm_shares, FIG_g2f_ceiling (plots), FAST_speedup
(exploratory, NOT pre-registered; fill from `strengthen/out_fast/bench_fastsdp.json` after running
`bench_fastsdp.py --after-confirmatory` once the confirmatory run has ended). Two \todo: Online Resource tables; archived
code DOI. Label variants are LaTeX comments `% [LABEL]` after the paragraph they replace; the header lists all places.
After the verdict: keep one variant per place, fill the boxes, recount the abstract (≤ 250 in every variant now).

## New references (r1), each checked on 2026-12-17 against Crossref (DOI, authors, title, venue, volume, pages) or the
publisher / proceedings page
rubin1986, rassler2002 (LNS 168), dorazio2006, wackernagel2003, alvarez2012, browne2001, beran1992, hoderlein2010,
delage2010, wiesemann2014, pearl2014, dahabreh2020, bendavid2010, rosenbaum2002 (2nd ed., SSS), kallus2019 (PMLR 89:2281-2290,
no DOI). Dropped as not verifiable to the required precision: Anderson & Rubin (1956, page range inconsistent across
sources), Kadane (1978/2001) and Moriarity & Scheuren (2001) (not checked; not needed).
Earlier entries: see `paper_ml/refs_check.md` and the r0 notes (waudbysmith2024, juditsky2009, fanpark2010, molinari2020,
lima2023, cameron2011, heckman1997, tamer2010, donoho1994, bakonyi2011, odonoghue2016, tunyasuvunakool2020, bental1998,
diamond2016 checked 2026-12-17; vandenberghe1996 and manski2003 confirmed by Crossref in REVIEW_r1).

## Fibre solver (exploratory, after the freeze)
`strengthen/scripts/fastsdp.py` (class `FibreSDP`, built on a `genkd.GenKD` model after `set()`):
fibre through the centre, p_0 = dim ker D coordinates, one LMI fixed per model; risk affine in x; minimax = concave
quadratic over the fibre (M constant on it); certificate from the LMI dual matrix, λ by least squares through
the p x p Gram matrix of D*, then the repair (with a rounding margin); p_0 = 1 closed form (generalised eigenvalues of the
pencil for the fibre ends, rank-one dual, clipped scalar minimax); p_0 > 1 compiled CVXPY programs in x (3 solves per pair)
or the matrix-free ADMM path (matrix-free iterations; the set-up is dense, see R3-1). For η > 0: inner bounds (fibre ⊂
S_η when r_c ≤ η) and a valid outer certificate; gap reported. Tests and numbers: R2 and R3 tables below.


## REVIEW_r2 item -> resolution (r2 numbers: Prop 13 fibre reduction, Algorithm 3 fibre solver, Thm 15 betting)
| item | resolution |
|---|---|
| R2-1 overclaim (abstract, intro, conclusion, Discussion) | Abstract: "At the identified set all per-pair programs reduce to one spectrahedron in dim ker D coordinates, closed-form when that dimension is one; for estimated moments the reduction brackets the statistical programs." Intro: exactness stated at the identified set, "roughly halves the number of variables for large bases", inner bounds + valid outer certificate for estimated moments. Conclusion: "At exact moments all of these are programs over one spectrahedron...". Discussion "What is new": elimination is standard; affine risk / constant M / concave QP / certificates from duals are the new part; exact only at eta = 0. Limitations: exact only at eta = 0, inner bounds only when r_c <= eta, loose without Slater, speed-up unmeasured. "low-dimensional" now appears only in "low-dimensional only for small bases". |
| R2-2 false/overstated cost claims | Cost paragraph rewritten: elimination cited as textbook (vandenberghe1996); p0 + m_lambda = nbar(nbar+1)/2, p0 -> nbar^2/4, "halves the number of variables"; Schur-complement count replaced by an honest statement for Clarabel (PSD-cone block of order nbar(nbar+1)/2 in both formulations, ~O(nbar^6) per iteration, constants only); "compilation once" deleted ("both solvers compile ... once per model"); lambda recovery O(p nbar^2) via the Gram matrix G (vs O(nbar^2 m_lambda) for a dense pseudo-inverse, which was the r1 code); no speed-up claim before the benchmark. |
| R2-3 programs per pair | Code changed: `interval_cert` reuses the hi solve's dual for the certificate; `minimax` takes the certificate of L_o from the dual of the minimax QP (KKT at the maximiser of the concave QP, proved in Prop 13(3); R3-7); `solve_pairs` makes exactly 3 conic solves per pair for p0 > 1 and 0 for p0 = 1 (tested). Alg. 3 cost line: O(p nbar^2 + nbar^3) arithmetic (+ O(p0 nbar^2) for zeta), three conic programs for p0 > 1, none for p0 = 1. |
| R2-4 Prop 13 hypotheses | (3) now assumes a Slater point of the fibre LMI and proves attainment of the dual; (3) also covers the minimax dual (KKT, not Danskin; R3-7). (4): right-hand inequality holds without r_c <= eta and without Slater; equalities only "for the unrepaired lambda of an exact dual matrix; after the repair up to its cost". Text after the proposition: the reviewer's point-identified counterexample (Gamma_0 = diag(I,0)), what Alg. 3 does without a Slater point (certified Slater check; min of fibre and set-free certificates), and that Alg. 1 does not guarantee r_c <= eta (solver reports `inner_valid`). Proof of Prop 13 updated. |
| R2-5 p0 = 1 closed form | Generalised eigenvalues of the pencil (B_1, S_0): F = [-1/e_max, -1/e_min], dual t v v^T with the S0-normalised eigenvector (any vector of a multiple eigenvalue); bisection removed (code and Alg. 3). |
| R2-6 tests | `test_fastsdp.py`: 15 tests, 8.3 s on one thread (nice 19, while the confirmatory run was using all 4 CPUs). Added: Example 1 closed form (F of length 4 with double null space at the ends, intervals of L_sym + l J to 1e-10, minimax = L_sym, value 1.6); Thm 10(5)/Lemma 18(3) closed form on 10 random d = q = 2 instances (alpha range by solver-free bisection); point-identified singular Gamma_0 (Slater flagged, degenerate, certificate valid and <= the set-free one; with the solver centre the fibre width ~ r_c^{1/2}); primal sampling of feasible fibre points (affinity vs genkd.risk, inside the interval, below the certificate, BLP value below the minimax value); 30 pairs per d = 2 configuration and 10 for d = 3 (p0 = 3); nbar = 16 (q = d = 4, p0 = 36); relaxed sandwich for lin1/lin2/poly2/unknown with the (r_c + eta)||lambda|| gap bound; `solve_pairs` vs individual calls and solve counts; drift ValueError (binary code, executed z = 0.5); inner_valid = False (centre 1.5 Gamma_c); p0 = 0 (q = 1); matrix-free vs conic. Tolerances 1e-5 (values), 1e-3 (rule entries), 1e-7 for validity checks. Observed worst exact-moment differences: lo 2.7e-7, hi 1.7e-7, cert 3.0e-8, minimax value 1.4e-7, minimax rule 4.5e-5, minimax cert 7.2e-8, dual residual 5e-9; matrix-free vs conic <= 9.4e-7 (median 325 ADMM iterations for both interval ends, max 1850). |
| R2-7 notation | dual matrix Z -> \mathcal Z; g(L) -> zeta(L); design matrix H_pi -> Psi_pi; B_k -> \mathfrak B_k; null vector z -> upsilon; generalised eigenvalues e_min, e_max. Notation table: r_c, S_0, B_k, h_F, \mathcal Z, R_c, zeta, f, G; kappa marked "not p_0" (code renamed kappa -> p0, `kappa` kept as an alias). |
| R2-8 computational evidence | Matrix-free path implemented (`support_mf`, `interval_mf`, `minimax_mf`): ADMM on the fibre problem in matrix space, projection onto ker D through the p x p Gram matrix, one eigendecomposition of order nbar (and d) per iteration, Woodbury step (d^2 x d^2) for the minimax QP; every output is a certified bracket (feasible fibre point shrunk towards a certified Slater point below, repaired certificate above); Slater point itself found matrix-free with an exact margin. Tested against the conic path (all brackets contained the conic values; closed to <= 1e-6). Described in Sect. 4.5 "A matrix-free path" with no complexity claim beyond per-iteration cost; no speed-up claim until the benchmark is run. `bench_fastsdp.py` (NOT run) extended: d up to 64 (nbar <= 256) (SUPERSEDED: the cap is nbar <= 96, see R3-1), matrix-free for all cells, generic/conic to nbar = 64, external baseline = plain CVXPY/Clarabel programs rebuilt per pair (nbar <= 32; checked to agree with genkd on a 2x2 toy call), per-pair time cap, many-pairs sweep to 1000 pairs (nbar = 16) and 160 (nbar = 32). `FAST_speedup` box asks for one sentence on the measured scaling and, if no gain, to keep Sect. 4.5 as a structural result. |
| R2-9 | 68% -> 67%. |
| R2-10 prose | "Three things are new" replaced by two paragraphs (result, then certificate); conclusion triad and closing aphorism rewritten; "larger gains" sentence deleted; L671 last sentence -> "a factual-only rule is unlikely to beat shrinkage by much on these data"; L123 semicolon split; L125 second clause cut; "disappears" removed; "A family of claims enters..." -> "The label determines which families of claims are reported here."; 5.4 future-tense housekeeping rewritten; "identification layer ... usable" -> "removes the analyst's choice of uncertainty set by computing it"; abstract "Open software ... accompanies" -> "We provide open software with exact tests and report pre-registered studies". |
| R2-11 cross-refs | OR1 now "Algorithm 2" and "Algorithm 3"; `fastsdp.py` docstring "Section 4.5, Algorithm 3"; Sect. 4.4 introduces Alg. 3 and `fastsdp`; agreement numbers given once (Sect. 5.4). |
| R2-12 AI statement | Declaration verbatim; author contribution "Q.-V. D. is the sole author."; Methods sentence unchanged. Disclosure of help with code/analysis remains an author decision (above). |
| R2-13 cover letter | Venue-commitment sentence deleted; editorial-decline sentence kept; computational paragraph aligned with R2-1; code paragraph names d2cef6f and the later commit [fill]. |
| R2-14 code availability | GitHub repository; frozen confirmatory commit d2cef6f; post-freeze commit adding fastsdp, tests and benchmark = \todo. |
| R2-15 numerics wording | Sentence after Lemma 8: feasible to rounding error with a relative margin of order nbar eps_mach ||.||; `fastsdp` repair adds that margin; Sect. 5.4 says "feasible to rounding error, with a relative margin". genkd.py not modified (frozen). |
| R2-16 software | `info` reports `dual_res`, `slater`, `degenerate`, `inner_valid`, `source`; kappa -> p0; docstring notes the S0 shift ("inner bounds hold up to that shift"). |
| R2-17 references / iicol | wackernagel2003 `edition = {Third}`; `[iicol]` switched (see above). balestriero2026cwm re-verified on arxiv.org/abs/2611.24778 (title, Balestriero, LeCun, Varaku; v1 18 Nov 2026; year 2026 correct); kallus2019 verified on proceedings.mlr.press/v89/kallus19a (PMLR 89:2281-2290, AISTATS 2019; correct). |
| n1-n3 | kappa vs p0 in the notation table; Schur-complement citation removed with the cost model; Fig. 3 now spans both columns (figure*). |

Abstract (r2): 219 words by the r2 script (LaTeX stripped, a math expression = 1 word; this script counts slightly higher
than the r1 one); worst label variant about 240 (COMP_POP_ONLY + A2 sentence), below 250.

## REVIEW_r3 item -> resolution (r3 numbers: Prop 13 fibre reduction, Algorithm 3 fibre solver; Appendix tables C1, D1)
| item | resolution |
|---|---|
| R3-1 set-up not matrix-free (MAJOR) | Honest scoping (option 2 + 3 of the review); a matrix-free set-up is listed as future work, not implemented. `fastsdp.setup_memory_bytes(nbar, d, p, unknown)` estimates the peak set-up memory (float64 arrays of `kerD_basis` and of the fibre data; solver internals not counted): max over the benchmark cells 0.7 GB at nbar = 64 and 3.0 GB at nbar = 96 (largest: d = 32, q = 3, unknown noise); illustration only: the excluded cell d = 32, q = 4 (nbar = 128) at 6.3-8.5 GB. Estimate now includes the copy of A, U, Vt and the LAPACK SVD workspace (`_svd_bytes`; N5). Check at nbar = 64, d = 16, q = 4: RSS increase of kerD_basis 272 MB against 394 MB estimated; at nbar = 96, d = 32, q = 3 (known, poly): 1.7 GB against 2.4 GB estimated. `SETUP_MEM_BUDGET` = 4 GiB (was 2 GiB; N5: the worst counted cell 2.75 GiB, the rest is the allowance for uncounted solver internals). `bench_fastsdp.py`: d in {2,...,32}, `MAX_N` = 96, every cell checks the estimate before building (skips and records above the budget), records `setup_mem_est`, `t_setup_generic`, `t_setup_fibre`, `shift`, `lower_exact`; docstring states that the set-up (genkd completability/centre SDPs, dense basis) is not matrix-free. Paper 4.5: "A matrix-free path" now says the ITERATIONS avoid systems of order nbar^2; new paragraph "The set-up is not matrix-free" (O(nbar^6) time, O(nbar^4) memory, the estimates above, benchmark stops at 96, matrix-free set-up = future work); "Memory is O(nbar^2)" replaced by memory of the iteration (O(nbar^2); O(d^2 nbar^2) for minimax). 5.4, FAST_speedup box, OR1 and the cover letter: nbar <= 96 instead of 256; Limitations: dense set-up limits the solver to nbar <= 96. Code: `minimax_mf` and `support_mf` no longer read the stored basis per pair or per check (`_mm_data(basis=False)`, matrix-free drift check `_drift_mf`; upper end of `minimax_mf` = min(repaired multiplier certificate, set-free certificate) without the basis-based residual). |
| R3-2 lower end shifted | `FibreSDP.__init__`: if the certified Slater margin of the UNSHIFTED S_0 + X_int (`margin_true`) exceeds the Slater tolerance, `_shrink` uses Cholesky factors of S_0 + X_int, so every lower-end point is feasible for the true fibre (`lower_exact` = True, reported by `support_mf`, `interval_mf`, `minimax_mf`, which now also return the points `X`, `X_lo`, `X_hi`); otherwise `lower_exact` = False (lower ends for S_0 + shift I). New test `test_mf_lower_end_unshifted`: centre moved along ker D to lambda_min(Gamma_c) = -1e-3 (shift 1e-3), lambda_min(S_0 + X) >= -1e-10 for the unshifted S_0 at every returned point (observed +2e-13); with the old shifted factors the same points violate it by 1.0e-3 (checked once by hand). Paper 4.5 states the shift, when the lower end is exact, and the O(shift^{1/2}) error otherwise. |
| R3-3 causality, S_eta scope | 4.5: "valid upper bound for S_eta at every iteration whatever the multiplier is (Lemma repair and weak duality); the multiplier only sets its tightness"; lower end "bounds the fibre program from below, and the program over S_eta only when r_c <= eta". Same in the docstrings. |
| R3-4 per-pair cost of minimax_mf | 4.5: forming the d^2 x d^2 system costs O(d^2 (p + d) nbar^2) per pair plus an eigendecomposition of order d^2; iteration O(nbar^3 + p nbar^2) plus O(d^2 nbar^2). Also in the docstrings. |
| R3-5 tests | 20 tests (was 15), 8.8 s on one thread (nice 19, all 4 CPUs busy). New class `TestMatrixFreeEdges`: unshifted feasibility (above); no Slater point (singular Gamma_0, exact centre: `lower_exact` False, upper ends valid, lower ends within 1e-5 of the point value, minimax_mf cert valid); p0 = 1 (Example 1 closed forms bracketed and closed to 1e-5; random lin1 vs pencil path); `minimax_mf` raises off the factual support; memory estimate vs the benchmark cap and its p0 formula vs `FibreSDP.p0`. `test_matrix_free_against_conic` docstring says its 1e-7 tolerance would not see a shift effect. Observed numbers unchanged (exact-moment worst lo 2.7e-7, hi 1.7e-7, cert 3.0e-8, minimax 1.4e-7, rule 4.5e-5; matrix-free vs conic <= 9.4e-7). Paper 5.4 updated (20 tests, about 9 s, the three new checks). |
| R3-6 appendix layout | Appendices C-D on one-column pages (`\onecolumn`, `\clearpage` before D, `table` [!h]); headings now on the same page as Tables C1 and D1; table counter reset per appendix (C1, D1, was C1, D2); references back to two columns (`\twocolumn`). |
| R3-7 Danskin -> KKT | Proof of Prop 13(3): M > 0 stated at the point of use; KKT of the concave QP at x° plus the direct computation of grad f(x°) = zeta(L°) (the extra terms of zeta vanish since U X_k U^T + Z_k = 0). Statement (2) and the last sentence of (3) now say "If M > 0". Text after the proposition: "KKT conditions at x° and the identity grad f = zeta(L°)". Status table: "conic duality, KKT at the maximiser of f". |
| R3-8 5.4 paragraph | Split: design paragraph, then "Correctness is checked by ..." paragraph. |
| R3-9 O(nbar^6) | Cost paragraph: both formulations have one PSD cone of order nbar whose block has nbar(nbar+1)/2 rows; "if that block were factored densely" O(nbar^6) per iteration; not measured for Clarabel's sparse factorisation. The only other O(nbar^6) is the set-up time (dense SVD with nbar(nbar+1)/2 columns and assembly of the basis), stated as such. |
| R3-10 Prop 13(4) | After the display: "The left inequality needs r_c <= eta; the right-hand one holds whether or not ...". |
| R3-5 tests (N6, REVIEW_r4) | `test_mf_no_slater` now asserts that the lower ends (risk and minimax value) lie within C shift^(1/2) (1 + max\|S_0\|) of the point value, C = 2. Observed: ratio 0.46 for the risk (error 1.3e-7 at shift 2e-14), ~1e-15 for the minimax value. The bound is checked at three pairs of one instance, not proved. Tests: 20 pass. |
| R4-N1 (REVIEW_r4) memory figures | Replaced the hypothetical d = 64 figures by the grid values of the cells the benchmark builds (see R3-1 row), with the illustrative n = 128 cell labelled as such. Paper 5.4 paragraph: the corrected n = 128 value is 6.3 GB or more, not "about 4 GB" (the requested wording; the SVD terms of N5 raised it). |
| R4-N2 (REVIEW_r4) conic shift | Paper Sect. 4.5 matrix-free paragraph: one clause that the conic path also uses S_0 + sigma I, so its inner bounds hold up to sigma. |
| R4-N5 (REVIEW_r4) SVD term and budget | `setup_memory_bytes` now counts the copy of A, U, Vt (fitted, see `_svd_bytes`) and LAPACK's dgesdd workspace (scipy query). Worst benchmark cell (n = 96, d = 32, q = 3, lin, unknown noise) = 2.75 GiB > old 2 GiB budget, so the budget is raised to 4 GiB (2.75 GiB counted + allowance for uncounted generic-SDP internals; machine has 15 GB RAM). The cap stays n <= 96: the n = 128 cells (5.9-7.9 GiB) remain excluded. Unit test checks the worst cell lies inside the budget and the n = 128 cell outside. Paper, OR1, README, bench and fastsdp text updated. Not measured at n = 96 end-to-end (the SVD of the 6144 x 4656 matrix was not run for the full set-up). |
| R4-N3/N4 (REVIEW_r4) README rows | R2-8 row marked superseded (nbar <= 256 -> nbar <= 96); R2-3 and R2-4 rows say KKT, not Danskin (R3-7). N7 (Danskin wording) is covered by these rows. |
| minor (2.3) | Alg. 3 cost line: three conic programs "when a rule L_i is given (one otherwise)"; `solve_pairs` docstring the same. |
| R2-12 AI statement | Still an author decision (see Points for the author). |
| R2-14 commit hash | Still \todo, to be filled at submission. |
| hbadness | `main.log` kept in this folder: 0 overfull, 149 underfull hboxes, 30 underfull vboxes (output routine). |
