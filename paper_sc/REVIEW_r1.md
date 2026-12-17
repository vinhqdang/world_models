# REVIEW_r1: paper_sc/main.tex (Statistics and Computing draft, results blinded)

Reviewer role: demanding S&C referee plus copy editor. Read: main.tex (all 801 lines), refs.bib, README_internal.md, PREREG_v4_4.md
(sections 1, 7, 10), PROOF_REVIEW.md (results table, sections 1-3), JOURNAL_REQUIREMENTS.md, and the existing main.pdf (pages 3, 6, 8, 9 as
images). `out_v44/` and `out_v42/` were not opened. Nothing was compiled. I re-derived the closed forms I could check by hand (Example 1
risks 2.0/1.6/6.4, World-A BLP (0.6I+0.8J), Pythagoras identity, d=2 formula for delta*, Prop. 6(c) Schur step, Thm 17 steps (i)-(iv),
Prop. 14 d=1 case, Thm 15(2)-(3) chains). They agree with the text.

## VERDICT: MAJOR

The mathematics is in good shape and the PROOF_REVIEW corrections are all present. What stops it going out for review is not correctness
but (a) a computational contribution that is thin for S&C as currently shown, (b) an empirical half that reads as a pre-registration record
and has no result figures, (c) positioning that omits the two closest literatures (statistical matching / cokriging, and factor-analysis
rotation) and all of transfer learning, and (d) a conditional-prose system (red boxes plus LaTeX-comment variants) that is incomplete
for several reachable labels. All of these are fixable without new science. After the run, with placeholders filled and items M1-M8
addressed, I would expect MINOR.

---

## A. Editor's view (question 1)

**Would an S&C editor send it out?** Probably yes to a theory-friendly AE, but with a real desk-reject risk on "computational
contribution". The editor's three questions will be: what is the algorithmic novelty, how big can it go, and who would use it.

1. **MAJOR. The computational contribution is not isolated and looks small.** Sections 4-5 solve fixed-size convex programs (one
   n̄-by-n̄ PSD block, n̄ ≤ 64) with CVXPY/Clarabel; the only new numerical device is the dual-repair lemma (Lemma 11), which is a two-line
   shift. Algorithm 3 is the Waudby-Smith and Ramdas capital restated. Scalability is tested only to n̄=64 on synthetic problems whose
   truth is inside the set by construction (the paper itself says SC_valid is only a solver check), with a median-time criterion of
   120 s per pair, i.e. slow. There is no comparison with any competitor on cost or accuracy (e.g. a Burer-Monteiro low-rank solve of the
   same SDP, SCS vs Clarabel scaling, exploiting the tau-even / block structure under A1-A2 so the PSD block shrinks, or the closed forms
   for d=2). Fix: (i) state in the intro, in one sentence, what is computationally new (kernel + product reduction for arbitrary
   bases; exactly feasible dual certificates; minimax rule as one SDP with unique solution), (ii) add a structure-exploiting solve (A1-A2
   closed form or block reduction) and report its speed-up against the generic SDP, (iii) push n̄ beyond 64 or show the scaling law
   (log-log slope is already planned in SC_time), (iv) show wall-clock against the number of query pairs, since the intended use is many
   pairs per model.

2. **MAJOR. The theory is "elementary linear algebra + classical convex duality", and the paper says so.** Appendix B marks nearly every
   result [N] with a classical tool underneath; Lemma 1-style steps are one-line. This is honest, but an editor will read Section 3 as
   bookkeeping of a linear map's kernel. The strongest genuinely non-obvious pieces are Thm 2(2)+(3) with the unknown-noise null direction,
   Prop. 5 (identified-risk rules collapse to I/2), Prop. 6 (Hölder rate), Prop. 14 and the certificate validity theorem. Lead with those
   and demote the rest. See item B3 on restructuring.

3. **MAJOR. Evidence of usefulness is weak and the one real-data study is negative.** The paper acknowledges this, but the earlier
   desk rejections (limited applicability, gains in few simulated conditions, few environments) are all still true: 5 NL worlds, 5
   dm_control cells, 1 real data set with a null result. The editor will ask "who should use this". Fix: either add one real data set
   where within-unit multi-action data allow a ground-truth check and a positive or at least informative result (crossover trial, panel
   data, multi-trait breeding data with covariates), or reframe explicitly as "identification and certification theory + software, with a
   diagnostic that tells you when not to transport" and say so in the first paragraph of the intro and in the cover letter. The second
   option is available now; the first needs work. The present text half-claims both.

4. **MAJOR. Positioning is missing the closest literatures** (the user asked specifically about partial identification, robust
   optimisation and transfer learning).
   - *Statistical matching / data fusion* (Moriarity and Scheuren; Kadane 1978/2001; Rubin 1986; Rässler 2002; D'Orazio, Di Zio and Scanu
     2006). This is the canonical case where the cross-covariance of two never jointly observed blocks is unidentified and bounded by
     PSD completion. It is the nearest relative of the "identified set = PSD completion" idea and is not cited. The paper cites Grone et
     al. and Bakonyi and Woerdeman but not the statistics literature that applies them to exactly this gap.
   - *Cokriging / linear model of coregionalisation / multi-output GPs* and *factor-analysis rotational indeterminacy* (Anderson and
     Rubin). Example 1 is literally a rotation indeterminacy; the reader from S&C will think of both immediately.
   - *Random-coefficient identification* (Beran and Hall 1992; Hoderlein, Klemelä and Mammen 2010): identification of random-coefficient
     distributions from variation in regressors. The paper cites only the moment estimators of Hildreth-Houck and Swamy.
   - *Distributionally robust optimisation with moment ambiguity* (Delage and Ye 2010; Wiesemann, Kuhn and Sim 2014) and robust
     Bayes / Gamma-minimax. The current robust-estimation references are all signal-processing (Eldar et al., Poor). DRO is the
     literature an S&C reader knows.
   - *Transfer learning / domain adaptation / transportability and sensitivity analysis* (Pearl and Bareinboim; Dahabreh et al.;
     Ben-David et al.; Rosenbaum-type sensitivity analysis; bounds on individual treatment effects such as Kallus, Mao and Zhou). The
     manuscript uses "transport" in its title-level vocabulary and the maize case study is a transfer task, yet none of this appears.
     One paragraph is enough: those methods assume invariance or overlap and give point predictions; here the cross-action link is
     partly unidentified and the output is a bound.
   (I give author/year from memory as search leads; check each before citing.)
   Table 1 should gain rows for "Statistical matching / PSD-completion bounds" and "DRO with moment ambiguity", and the text should say
   "five literatures" or "four" consistently (item C2).

---

## B. Narrative, structure, prose (question 2)

**B1. MAJOR. The introduction is better than the earlier draft but still disjointed after paragraph 3.**
- Paragraphs 1-2 (maize, robot, Fig. 1) are good and motivated. Paragraph 3 ("This paper asks three computational questions...")
  is a clean pivot.
- Then the intro piles on: a paragraph of "answers" (arbitrary basis, two special cases), a Positioning paragraph that is a citation
  list (about 20 citations in one paragraph, five literatures), Table 1, an "Evidence and its limits" paragraph that is already a
  pre-registration summary and previews a negative result, a four-item contributions list, and a section roadmap. That is six
  genres in two pages. Fix: (i) after paragraph 3, one paragraph "what is new" (3 sentences), (ii) move Positioning and Table 1 to a short
  Section 2 "Related work" or to the end of the intro as a compact paragraph without the long citation chain, (iii) cut "Evidence and
  its limits" to two sentences and let Sections 6-7 carry the detail, (iv) delete the roadmap sentence (Section~2 sets up..., Section~3
  derives...) or turn it into a figure caption of the pipeline figure in B4.
- The motivation promises *individual counterfactuals* ("the unit, with everything about it that we did not observe, is held fixed")
  and a plant breeder asking about "the same plots in the same season". The case study then predicts the *mean of n_b plots of a' in the
  same environment* from one plot of a, with unit = environment. Say early that the identified object is a second-moment (BLUP-type)
  prediction for a unit-level latent shared across actions, not an individual-level counterfactual in Pearl's sense, otherwise a causal
  reader will object. The cite of pearl2009 for "individual counterfactual" invites this.

**B2. MAJOR. Section 6 and Section 7 read as an experimental record.**
Section 6 is 6 subsections, most of which are lists of pre-registered thresholds ("at most 1%", "at least 99.9%", "at least 0.94 in every
in-model synthetic (world, n, rule)", "median at most 120 s... about three times the per-pair cost seen in pre-freeze timing runs").
That is the pre-registration file moved into the paper. An S&C reader wants: the setup in a paragraph, a figure per question, and the
headline numbers. Fix: keep one short paragraph per study in the paper; move gate definitions, thresholds, the 14-test list and cell
definitions to Online Resource 1; keep in the paper only what a claim needs. Section 7 has the same issue (Table 2 of "pre-known fails",
list of 9 secondary criteria).

**B3. MINOR/MAJOR. Section count and flow.** There are 8 numbered sections + 3 appendices + 3 unnumbered back-matter blocks, and about
28 numbered environments (Thm/Prop/Lem/Cor/Rem), 10 of them in Section 3 alone. The author's earlier complaint ("collection, not a
paper") is partly answered (8 vs 12) but Section 3 still lists results rather than argues. Suggested spine, 6 sections:
1 Introduction (with related work), 2 Model and the factual map (merge present Section 2 into 3.1; the two are short and share
notation), 3 Identification (Thm 2, Thm 3, Cor 4, Prop 5; with Prop 6 stability as a short subsection because it feeds Thm 15),
4 Computation and certification (merge Sections 4 and 5: dual, repair, minimax, plug-in, algorithms, certificates), 5 Numerical studies
and the case study, 6 Discussion. Move necessity (Thm 7), union of bases (Prop 8) and misspecification (Prop 9) to a Section "Robustness
to the basis" or to an appendix: they are caveats to the main chain, not part of it. This also fixes item B4's "algorithm visualisation"
(one chain, one figure).

**B4. MAJOR. Figures: concept figures exist (Figs 1-3), but no algorithm visualisation and no planned result visualisation beyond one.**
- Fig. 1 (two worlds), Fig. 2 (set, fibre, interval) and Fig. 3 (disc slice) are good and answer the "no visualisation" complaint. Fig. 2(a) has
  very small text in the compiled PDF; the legend labels will be unreadable in a single column. Fig. 1(a) is still the "fault" framing
  while the paper is general (README admits this).
- There is **no pipeline figure** for the method: data -> product reduction -> moment regression (t̂, η) -> ker D -> S_η -> SDPs
  (interval, minimax, dual) -> repair -> fold-C certificate. The author's earlier complaint ("no algorithm and visualization of the
  algorithm") is only half answered: three pseudo-code boxes, no flowchart. Add one TikZ figure of three folds A/B/C and the data flow
  between Algorithms 1-3; it also replaces the roadmap sentence.
- Result figures: only SC_time has a stated figure. Add (i) accuracy versus n with seed intervals (FINITE_N), (ii) certificate coverage
  by rule/unit family with the nominal 0.95 line and exceedance counts (the main empirical claim currently lives in a table), (iii) shares by
  arm and cell for the dm_control cells, (iv) for G2F a fold-level plot of oracle share vs shrunk reuse (the ceiling diagnostic is the
  paper's "lesson" and has no picture). Generate them from out_v44 data at fill time, but plan the panels now.
- Fig. numbering: figure files are fig1, fig2, fig4 (fig4_geometry is Fig. 3 in the text). Harmless, but rename before archiving.
- Springer style: captions should start with bold "Fig." and have no trailing full stop; check at [iicol] width (84/174 mm).

**B5. MAJOR (copy edit). Prose that reads mechanical or templated.** Concrete sentences and patterns:
- Abstract, last two sentences: "A real-data case study on maize field trials is negative: ... Its design was fixed in advance, but every
  environment had been used in earlier looks, so its interpretation is post hoc." Accurate, but it spends about 45 of 232 words on process
  and none on why S&C readers care. Replace with the finding and one clause on the caveat; move process to Methods.
- Abstract opening is good. "We provide software with exact tests and report pre-registered checks of the population identities,
  finite-sample accuracy, certificate coverage and SDP scalability" is a four-item list of nouns; name the software and give one number
  once results exist.
- Intro, para 3: three italic questions, each followed by a three-sentence answer ("\emph{What do factual second moments identify?} ...
  \emph{Which predictions...} ... \emph{Can the risk...}"). Staged-question template.
- "The work sits between four literatures and borrows a tool from each." Stock phrase, and five literatures follow (partial identification,
  joint potential-outcome bounds, minimax linear estimation, PSD completion, betting bounds).
- "The answers are stated for an arbitrary feature basis and for known or unknown noise. Two special cases have a simple form." Filler.
- "The new content is the identification of the kernel and of the identified-risk rules for a general basis, its consequence under
  unknown noise, the chain from identification through SDP bounds to a certificate, and software that implements it with tests and a
  scalability study." Long four-item list; the same list appears again in the contributions and again in the Discussion ("What the paper
  adds is the identification layer ...").
- "Section 2 sets up the model, Section 3 derives what is identified, Section 4 ... and Sections 6 and 7 report the studies. Classical
  ingredients are marked as such..." Roadmap by template.
- Forced triads: "which risks are identified, what the worst case is, and how to certify a rule" (Conclusion); "finite-sample accuracy,
  certificate coverage and the cost of the SDPs" (Intro); "exact-arithmetic tests; a population check ...; and simulation studies ..."
  (Intro).
- Negation-then-claim: "We offer the diagnostic as the lesson of the case study, not as a tested method" (Section 7); "It is not a claim that
  the method has no real-data use" (Scope); "is reported as negative ... the reason, which we offer as the lesson of the case study, is a
  ceiling..." (Intro; same "offer as the lesson" phrase twice).
- Closers: "The case study shows when to stop: if the privileged-oracle headroom ... and this can be checked before transport is attempted."
  as the last line of the paper; "Each of these is a small SDP." as a one-line conclusion. The conclusion is 2 sentences plus a placeholder; a
  referee will call it thin.
- Section 6.1: "Several gates were expected to pass from pre-freeze evidence, and the protocol says which; FINITE_N was the one with real
  uncertainty." Reads as internal log.
- Bold-label bullets in Disclosures ("History.", "Re-scoping after power checks.", "Venue commitment revoked post hoc.") and a run of
  `\paragraph` headings in Sections 2, 6, 7 give a checklist look.
- Vocabulary: "kernel" is used for (a) the cross-action covariance K(a',a), (b) ker D, (c) the "virtual skew kernel" D*, (d) "centre". For an S&C audience
  "kernel" also means kernel methods. Use "cross-covariance" for (a) and "null space" for (b); consider dropping "kernels" from the title.
- Title is 21 words with three nouns of jargon. Suggest e.g. "Identification and semidefinite certificates for counterfactual prediction
  from factual second moments".

---

## C. Correctness, assumptions and notation (question 3)

All PROOF_REVIEW fixes listed in README_internal.md are present where claimed (checked against main.tex: items 1, 5, 7, 9, 10, 12/20/43,
13, 14, 16, 19, 21, 22-26, 28, 30, 32-35, 39-42). No false statement found. Residual issues:

**C1. MINOR. Thm 15(4): "the exponent 1/2 is attained (Prop. 6(c))" is not what Prop. 6(c) shows.** Prop. 6(c) lower-bounds the *width of
S_η*, not the gap v̂ - v. A value gap of order η^{1/2} needs the risk gradient Q_L to have a component along the wide direction. Either
add an example (the rotation example with a rank-deficient Γ_0) or say "the relaxed set can be that wide".

**C2. MINOR. Prop. 8 hypotheses.** It states "each satisfying A1" but its programme (Gs^i, τ-even Y^i, tr LNL^T with known N) needs A2.
Add "and A2" (or give the unknown-noise version with λ_0 ⪰ L^T L).

**C3. MINOR. Thm 12/"one SDP".** The objective contains tr(L N_fix L^T) (convex quadratic) and η||λ||_{W^-1} (a second-order cone term). This is
an SDP only after epigraph/Schur reformulation; say "one conic program (SDP with a second-order-cone term)" or give the reformulation
once. Also: "If drivers and noise are Gaussian, Lo ϱ is minimax among all measurable functions" is proved at points of the exact set; for η>0
the least favourable point of S_η need not be a moment-consistent world. Restrict to η=0 or say "admissible".

**C4. MINOR. Certificate validity does not use identification.** In Thm 17 / Prop. 16, weak duality for any exactly feasible λ gives
R(L) ≤ ⟨λ, m⟩ - ..., so the set S_η and η only affect *tightness* via the choice of λ. The text says so only implicitly. State it
explicitly, because (a) it is a strength (validity is robust to a wrong η) and (b) it answers the IJAR criticism "identified set
unused" for the certificate half. It also raises the obvious baseline: how much tighter is the minimax-dual λ than a naive feasible λ (e.g. the
reuse-rule Lagrangian)? One comparison in the certificate study would show the value of the set.

**C5. MINOR. Thm 17 assumes A known** (design matrix of the action law). In every real use A is estimated; the theorem then no longer
applies as stated. Say so in the theorem's remark and in Limitations; the G2F-type use has random pairing by the analyst, so A is known
there by construction, which is worth saying.

**C6. MINOR. A4 in the case study.** A4 requires the executed action to be independent of (H,b,ν). In G2F, which hybrids appear in which
environment is not random; randomisation is only the analyst's choice of pair within an environment. State this and say what A4 means
there (conditional on the set of hybrids present). Also: A2 (equal noise across actions) is contradicted on these data (Table 2) while the
headline arm PI-UN relies on A0 "equal noise across actions" for its guarantee. The Limitations paragraph says so; the Section 7 prose must
not present PI-UN as a guaranteed rule.

**C7. MINOR. Notation collisions** (worth a pass before the notation table is trusted):
- `D^*` is the adjoint D^*_Γ(λ) in Section 4 and the virtual skew kernel D^* = L_sym M - K_s in Thm 13/Cor 4.
- `P` is E_π[φφ^T]⊗I_d (Section 4, Lemma 11) and the projector onto Ker (Prop. 6).
- `A` is the design matrix E_π[hh^T] (Thm 17), the skew blocks A_{jk} (Section 2), A = M - N_lb (Prop. 14), the action set 𝒜 and the assumption
  labels A0-A4.
- `b` is the coefficient vector and the context bin (Section 2.2, R_b).
- `U` is U(a) (loading matrix), the unshared variance U = N - N_rep (TRU), and U_n (betting bound).
- `s` is the binary code, the repair shift, the tester code in G2F, the constant s in Thm 17 and the singularity degree.
- `[lo,hi]` is the risk interval of a rule (Alg. 2) and the a.s. range of g_i (Thm 17, Alg. 3). Rename one (e.g. [g_lo,g_hi]).
- `λ` dual variable / smallest eigenvalue / bets; `c` constants in Prop. 6(c), Alg. 3 and c^l_{jk}; `T` for the moment matrix T̂, T̃, T_L, and the TRU statistic.
- η is a Frobenius radius in Thm 15 and a W-weighted radius in Alg. 1 step 2 (the sqrt(n) scaling is also implicit there). They coincide
  under A1-A2; say so in Alg. 1.
- L_c: "minimax-regret rule" (Section 4.2) vs "centre rule" in Section 6.

**C8. NIT.** Thm 17: define inf ∅ = 1 for U_n (no rejected m). Alg. 3 step 2, "plug-in variance estimate", is underspecified; give the exact
bet (WSR predictable plug-in) or cite its formula. Alg. 1 step 5: "minimum-norm point" in which norm? Fig. 1 intro text says the World-B
predictor "has three times the risk" of reuse (6.4/2.0 = 3.2); write "3.2 times".

**C9. MINOR. The unresolved \todo in Prop. 9's breakdown paragraph** refers to "an earlier exploratory study on two simulator cells" and
"corrected values are smaller". A published paper should not point at an unreported earlier study. Compute ε* for the simulator cells with the
corrected R^-_reuse and report them, or delete the sentence.

---

## D. Algorithms (question 4)

- Alg. 1-2 are workable but are workflows with solver policy inside (step 5 of Alg. 2 is a software policy, not an algorithm step). Move
  tolerance rules (10^-5, 20 000 SCS iterations) to the software paragraph or Online Resource. Give each algorithm a one-line complexity
  statement (the cost paragraph after Alg. 2 is the right content; attach it to the box).
- Alg. 2 step 4: "the repaired value is an upper bound on hi" collides with the other `hi` (C7).
- Alg. 3 has `\Require ... range [lo,hi] fixed on fold B` but the main theorem needs only the upper range; say what happens if lo is wrong
  (nothing for validity because x_i is clipped at 0).
- Missing: a numerical statement of how the three folds are used end-to-end (fold A fits μ̂, B fits t̂/rule/λ/range, C certifies). It is in
  prose in Section 5 only. This is the natural content of the pipeline figure (B4).
- `\Require` for Alg. 1 should say how the support sample is obtained for product reduction (PROOF_REVIEW item 39 says "use the support
  itself or a large sample"; the box says so in a parenthesis, fine).

---

## E. Journal compliance (question 5)

| item | status |
|---|---|
| Abstract 150-250 words | 232 words now (my count: LaTeX stripped, math = 1 token, result clause removed). The label clause adds 12-30 words, so COMP_FULL at about 245 is at the limit and COMP_NO_CERT/POP_ONLY at about 255-262 would exceed 250. **Tighten the abstract by about 20 words now** (cut the final process sentence, see B5). |
| 4-6 keywords | 6. OK. |
| Statements and Declarations before the references | Yes (heading present, placed before appendices and bibliography). OK. |
| Declarations contents | Funding, competing interests, ethics, consent, data, code, ORCID, contributions, AI: all present. OK. Code-availability DOI is a \todo. |
| Data availability | Present, DOI, licence, plus statement for simulator outputs. Good. Add "generated outputs are in the archived release" once the DOI exists. |
| LLM use in Methods | Present as a paragraph in 6.1 and duplicated in Declarations. **See M8: verify the sentence is true.** |
| Title page, ORCID | Corresponding author, e-mail, ORCID via \orcidlink, affiliation: OK. |
| Author-year references | sn-mathphys-ay. OK. |
| `[iicol]` | Not yet switched; README says to check Table 1 and algorithms first. Do it before submission; the 30-column p{} tables and the `\figin` max-width scaling must be re-checked at column width (Fig. 2(a) text is already tiny). |
| Headings numbered, ≤ 3 levels | OK. |
| Footnotes, "Online Resource" supplement | OK, \todo remains. |
| APC decision (JOURNAL_REQUIREMENTS section 0) | Still open; not a manuscript item. |

**E1. MAJOR (accuracy of a compliance statement). The AI-use statement.** Two places say generative AI "supported the writing" and was
"not used to design the methods, to run the analyses or to produce results"; Declarations add "All research ideas are the author's own."
The manuscript also leans on "internal" reviews as gates: an "internal proof review" that "found two false statements" (gate
theory_proof_ok), "five rounds of internal review" of the protocol, and "an internal reviewer's look at realised losses". If any of those
reviews, the proof checking, the code or the decision script were produced or assisted by an AI tool, the statement is inaccurate and
S&C requires LLM use to be documented in Methods. The author must confirm who did each of these. If a tool did, say so in Methods
(which parts: proof review, code, drafting, internal review) and rephrase "internal reviewer" so the reader does not take it for an
independent human review. Do not leave the unqualified "not used to design the methods".

**E2. MINOR. Disclosures section is outside "Statements and Declarations" and is long.** The scientifically needed parts (looks at the
real data; re-scoping after power checks; changes before the run) belong in Methods/Section 7 or Online Resource 1. See item H for the
rest.

---

## F. References (question 6)

Method: crossref lookups for two of the three memory entries; the others I checked against what I know; entries after my knowledge cutoff
could not be verified.

The three entered from memory:
- **manski2003.** Title, publisher (Springer, New York), year and DOI 10.1007/b97478 are right (crossref confirms: Springer Series in Statistics, Springer-Verlag, 2003). Add `series = {Springer Series in Statistics}`. OK.
- **vandenberghe1996.** SIAM Review 38(1): 49-95, March 1996, DOI 10.1137/1038003 confirmed by crossref. OK.
- **ville1939.** Could not be confirmed online. As I know it: Ville, J. (1939), *Étude critique de la notion de collectif*, Monographies des
  Probabilités, fascicule 3, Paris: Gauthier-Villars. The bib entry lacks the series and number; add `series = {Monographies des Probabilit{\'e}s}`,
  `number = {3}`. The citation use (Ville's inequality) is standard. Acceptable, but "verified" in README should not be claimed for it.

Seven further entries checked from memory (journal, volume, pages and year agree with what I know): hildreth1968 (JASA 63(322), 584-595),
swamy1970 (Econometrica 38(2), 311-323), goldberger1962 (JASA 57(298), 369-375), waudbysmith2024 (JRSSB 86(1), 1-27), sion1958 (Pacific J. Math 8(1),
171-176), sturm2000 (SIOPT 10(4), 1228-1248), cameron2011 (JBES 29(2), 238-249). No discrepancy found. Also looked at: burer2003, jung1901,
grone1984, bental1998, donoho1994, juditsky2009, tamer2010, heckman1997, aronow2014, diamond2016, tunyasuvunakool2020, lima2023: metadata plausible and
consistent with my recall.

Issues:
- **MINOR.** eldar2005 (IEEE TSP 53(1), 168-181) has no DOI; add it (the other Eldar entries have one). The two Eldar 2004/2008 entries and
  alizadeh1997, nguyen2023, eldar2004/2008 appear only in the Appendix B status table; check the style does not print them as uncited.
- **MINOR.** balestriero2026cwm (arXiv:2611.24778) and goulart2024 (arXiv:2405.12762) are `@misc`; for the first I cannot verify it (post-dates what I
  can check); confirm author list, title and arXiv ID against the arXiv abs page, since all five dm_control/CWM simulator cells depend on it.
  goulart2024 has appeared (to my knowledge) in a journal venue by now; check and prefer the journal entry.
- **NIT.** g2f2023data is a dataset; use `@dataset` or `@misc` with `publisher = {CyVerse}` rather than `howpublished`, so the venue prints.
- **NIT.** manski2003 and bakonyi2011: if the bst prints edition/series, add them. refs.bib header comment says "40 entries": confirmed 40.
- Missing references implied by section A4 (statistical matching, DRO, transport, coregionalisation).

---

## G. Placeholders and per-label variants (question 7)

The red-box set matches README_internal.md and PREREG keys. Gaps for reachable labels:

1. **MAJOR. Variants exist only at some places; the label-dependent prose elsewhere has no variant.** The header comment lists the places as
   abstract, 6.1, 6.3-6.6, 7 and the conclusion. The following label-dependent statements have no variant comment and would be wrong under
   COMP_NO_CERT, COMP_POP_ONLY or THEORY_NOTE:
   - Intro "Evidence and its limits" (all three studies, "negative case study", the ceiling lesson) and **contribution (iv)** ("a pre-registered SDP scalability study, and a negative real-data case study") and contribution (iii) (two certificates, "validity theorem" is theory, fine, but the empirical claim is not).
   - Section 6.1 text: "scalability and the case study unless both fail" is an internal rule; under THEORY_NOTE R is "disclosure only".
   - Section 6.3 FINITE_N and 6.6 under COMP_POP_ONLY: the comment says "replace the four RESULT boxes by the numbers (reported, not claimed)" but the design paragraphs (e.g. "Claims: ... N2: at least five share points") still promise claims.
   - Section 7 under THEORY_NOTE/CASE_DROPPED: the comment says "replace this section by the design paragraph and the disclosure sentences", but the Section 7 intro, the Table 2 "pre-known fails" and the "pre-transport ceiling diagnostic" paragraph are also asserted claims-in-prose (headroom 0.8-1.3 share points, min tr Γ_00 = 0). Specify which paragraphs survive.
   - Discussion/Limitations: "contradicted on the case-study data (Table 2)" and "the evidence that structured transport helps comes from simulators only" are unconditional; under CASE_DROPPED and COMP_POP_ONLY respectively they are wrong or unsupported.
   - The last sentence of the paper ("The case study shows when to stop...") is unconditional and must be deleted under CASE_DROPPED.
   - Disclosures bullet "Looks at the real data ... case-study interpretation is therefore post hoc" must also be reduced under CASE_DROPPED.
2. **MINOR. CASE_DESCRIPTIVE** (TRU not adopted) is reachable in PREREG section 7 but not listed in the header comment of main.tex
   (it lists only the A2_EXCESS_* pair). Since the text says the rule was adopted by a synthetic check and TRU_ADOPTED is a recorded verdict, say in
   the header that CASE_DESCRIPTIVE is unreachable, or add the variant (one sentence: "interval coverage and TRU reported descriptively").
3. **MINOR. A2_EXCESS_* in the abstract.** Optional one-clause variants exist; in the conclusion no A2 clause exists. Decide once and make the
   abstract and the conclusion agree.
4. **MINOR. Variant wording overclaims.** COMP_FULL conclusion: "the certificates covered in every pre-registered unit family" is stronger
   than the gate (pooled ≥ 0.95, per cell ≥ 0.90, synthetic ≥ 0.94; dm_control per-cell ≥ 0.90 is a claim, not the gate; coverage is under an
   a.s. range assumption with exceedances counted). Say "met the pre-registered coverage criteria" and give the minimum. "SDPs scale to
   64-dimensional coefficient matrices": at a median up to 120 s per pair, say what was measured.
5. **MINOR. N-boxes depend on each other.** Many boxes (T0, N1_pop, N4_pop, theory_exact) are all one gate; a HOLD means no manuscript, fine. The
   draft contains no text for a *failed* theory_exact other than HOLD, which is correct per PREREG, but say in the header that failures of
   T0/N1_pop/N4_pop mean no manuscript so the editor of this file does not look for variants.
6. Placeholders to add: a box for the pipeline/result figures (B4) so they are generated in the fill step, not later; the `\todo` list
   (ε*, Online Resource 1, code DOI) is complete.

---

## H. The disclosure sentence about earlier rejections (question 8)

Location: Disclosures, "History" bullet: "Earlier versions of this work, restricted to the case A1-A2 with simulator evidence only, were
submitted to two other journals and declined at the editorial stage; this paper is a re-scoped rewrite."

**Recommendation: remove from the manuscript and put it in the cover letter.** Reasons: (i) S&C's guidelines (JOURNAL_REQUIREMENTS M11) require only
that the paper is not under consideration elsewhere and say nothing about previous editorial decisions; (ii) desk rejections are not
peer review, so there is no scientific content to disclose; (iii) the sentence primes referees and invites requests for the earlier
reports; (iv) published articles do not carry submission histories. Keep in the paper the *scientific* history only (pre-freeze looks at the
real data, re-scoping after the two power checks, changes before the run). Also remove the bullet **"Venue commitment revoked post hoc"**: an earlier
protocol's promise not to submit to this journal is a matter between the author and the editor (cover letter at most), and in print it
reads as a record of venue shopping. If the author prefers to keep one transparency sentence, phrase it neutrally and in the cover letter only:
"An earlier version restricted to A1-A2 was declined without review elsewhere; the present paper adds the general-basis kernel, the unknown-noise
analysis and the certificates."

---

## I. Numbered action list

**MAJOR**
- M1. State the computational contribution in one sentence in the intro and test it (A1). Add a structure-exploiting solver or closed-form speed-up, a comparison, and scaling beyond n̄=64 or the fitted slope. (Sections 4.3, 6.4)
- M2. Lead with the non-obvious results; demote bookkeeping (A2); restructure per B3 (6 sections; move Thm 7, Props 8-9 to a robustness section/appendix).
- M3. Decide the claim: either add one real-data study with an informative result, or reframe explicitly as theory + software + diagnostic in intro and cover letter (A3).
- M4. Add the missing literatures: statistical matching, coregionalisation/factor rotation, random-coefficient identification, DRO with moment ambiguity, transfer/transportability and sensitivity analysis; extend Table 1 (A4).
- M5. Rewrite the introduction after paragraph 3 (one "what is new" paragraph; compact positioning; cut "Evidence and its limits" to two sentences; delete the roadmap) and clarify that the object is a second-moment unit-level prediction, not a Pearl individual counterfactual (B1).
- M6. Move pre-registration thresholds and cell definitions to Online Resource 1; one paragraph per study; fewer "Claims:" lists (B2).
- M7. Add a pipeline/algorithm figure (folds A/B/C and Algorithms 1-3) and plan result figures: accuracy vs n, certificate coverage, dm_control shares, G2F oracle-vs-shrinkage ceiling plot (B4). Enlarge fonts in Fig. 2(a).
- M8. Confirm and correct the AI-use statement and the "internal review" wording (E1).
- M9. Complete label variants for the intro, contributions, Section 6.1/6.3/6.6, Section 7, Limitations, Disclosures and the last sentence of the Conclusion; replace overclaiming variant text; fix the header list of reachable labels (G1-G4).
- M10. Prose pass for the mechanical patterns listed in B5, including title and the abstract's last two sentences; tighten abstract by about 20 words so that every variant is ≤ 250.

**MINOR**
- m1. Thm 15(4): do not claim the value-gap exponent 1/2 is attained by Prop. 6(c) (C1).
- m2. Prop. 8: add A2 or the unknown-noise version (C2).
- m3. Thm 12: "one SDP" vs second-order cone term and quadratic objective; Gaussian claim only at η=0 (C3).
- m4. State that certificate validity does not depend on η or S, only tightness does; add a baseline-λ comparison (C4).
- m5. Thm 17 needs A known; say what is lost when estimated (C5). State what A4 means in G2F and do not present PI-UN as guaranteed (C6).
- m6. Resolve the notation collisions in C7 (D*, P, A, b, U, s, [lo,hi], T, η norm) before filling the notation table.
- m7. Delete or compute the ε* sentence and \todo in Prop. 9 (C9).
- m8. Move scientifically unnecessary items out of Disclosures; delete the venue-commitment bullet (E2, H).
- m9. Add DOI to eldar2005; verify balestriero2026cwm and goulart2024; add series data to manski2003 and ville1939 (F).
- m10. Switch to `[iicol]` and re-check tables/algorithms/figures at column width (E).

**NIT**
- n1. "three times" -> "3.2 times" (Intro, para 2). 
- n2. Thm 17: inf ∅ = 1; Alg. 3 bet formula; Alg. 1 step 5 norm; Alg. 1 η scaling (C8).
- n3. Figure files fig1/fig2/fig4 vs Fig. 1/2/3; captions start with bold "Fig."; no trailing full stop (B4).
- n4. Text says "four literatures" but lists five; README says Table 1 has PSD-completion and betting rows, but the table has BLUP / joint outcomes / decision rules / robust minimax rows. Make README and table agree (C-section B5, A4).
- n5. g2f2023data as dataset entry type (F).

## Bottom line

Correct, carefully audited theory with a solid conceptual core and good first figures. To clear an S&C desk the paper needs a sharper statement and test of its
computational novelty, positioning against the literatures a computational-statistics editor will name, a shorter and more narrative front half, an empirical
half that shows results as figures instead of gate bookkeeping, and a complete, accurate set of label variants and disclosures. Move the earlier-rejection
sentence and the venue-commitment bullet to the cover letter or delete them.
