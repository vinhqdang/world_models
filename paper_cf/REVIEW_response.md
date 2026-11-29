# Response to REVIEW_opus.md

Section references are to the revised manuscript (target: International Journal of Approximate Reasoning, elsarticle preprint 12pt). Main text through the Conclusion is about 30 PDF pages (31 including the highlights page); total 56 pages with references and appendices. References and appendices now follow the Declarations, and every table or figure that is not essential sits in the appendices (Appendix F). Every finding was checked against the sources before editing. Two numeric statements in the report differ from my re-derivation and are noted (M10, B6/I12).

## Retargeting, length, prose (requirements 2 to 4)
- Title, abstract, highlights, keywords, introduction, related work and discussion reframed as counterfactual prediction under shared disturbances (structural random-coefficient models), with world models as the application (new Discussion subsection "Relevance to learned world models"). `\journal` set to IJAR; funding statement uses the Elsevier wording (M14).
- Cuts and moves (I19): replication, rank-one family, P1 table, controls, upstream scores, predictor sensitivity, sign tables, ceiling table, harm table, headroom table and figure, theory-status table, arms table all moved to Appendices C, D, F. Sections 4.7 and 7.5 removed, persistence appendix reduced to a few sentences, K0 table replaced by one paragraph (two-decimal values, M12). Repeated "we suspect but did not test" hedges collected in Limitations. Arm identifiers in prose replaced by symbols defined in Table "Arms and symbols" (Appendix C). Tables are `[htbp]` with `\FloatBarrier` per section (I17); none lands after the references.
- Prose scrub (M15): removed "we state it plainly", "The four failures are informative", "price of flexibility", "The first confirmation understates the problem", "costs little", the three-noun title, verdict-opening sentences, and the bold description list (P1 to P6 now an enumerate). No em-dashes, no "not X but Y", no AI or tool mentions. Author block unchanged.
- TikZ packages dropped (M16).

## BLOCKING
- **B1** Confirmed (counterexample checked). Theorem 1(ii) restated: risk equality iff K=M, equivalently L*ϱ=ϱ a.s.; L*=I iff additionally M≻0; zero risk iff N=0 and G'=G. Counterexample added after the theorem; proof rewritten (App. A.1). Intro C1 and abstract aligned.
- **B2** Confirmed. Prop. 2(b) now says the moment equations do not separate Γ00 from N and do not involve A_jk; PSD/rank constraints may or may not pin them. The d=r=1 example (determinant −δb1²) is in the text and proof. Abstract and intro say "in general".
- **B3** Confirmed; recomputed from `results/paper/raw/*.json` inside `make_artifacts.py` (new function `tail_stats`, output `tables/tab_tail.tex`, `stats.json["tail"]`). New Section 6.4 and Table "tail": per-seed EB/HH ratios, seeds above 1, median per-parent ratio, top-1% (5 of 512) share of loss for EB and HH, trimmed ratio. Values: E2o r=d ratios 4.22/4.43/3.73, 88–90% of loss in 5 parents, median ratio 0.19–0.29, parents 31, 66, 490 recur; fetch_iid50 ratios 18.7/11.4/6.5/15.5/14.6 (top-5 share 96/36/88/94/95%, seed 1 not a five-parent failure); hand_affine100 ratio 1.27–6.21, top-5 share 42–82%, EB 90.8 vs HH 96.6 (previously unreported). Headline cells: EB wins in every seed (0.21–0.47), but EB's top-1% share is 5–10% against 3–4% for HH. Also noted: EB is worse than HH in 5/5 seeds on cup_iid50 and hand_load without a heavy tail. "One failed fit" / "one poor seed" language removed everywhere (abstract, intro, Protocol, Results, Discussion, Limitations), hand_affine100 added to abstract, intro, decision list item 3 and conclusion. Protocol deviation list states the earlier misdescription. Cause (extrapolation outside the mixture support) stays a hedged candidate in Limitations only.
- **B4** Confirmed against `STAGE0.md`. Replication claim limited to oracle and exact-mean reuse at all λ; copy and ρ at λ=0 only; mismatches (−14.2 vs −23.4, −100.9 vs −87.2) listed (Section 6.1).
- **B5** Confirmed (git: bd5b3d1 27 Nov 07:52; STAGE2 committed 26 Nov; K0 06:01 27 Nov). The "before any result was computed" claim is removed from the introduction; Section 5.2 states which predictions concern previously analysed cells (P1, P5, and P2/P3 written after K0).
- **B6** Confirmed against `PROTOCOL.md` lines 196 and 203. Section 5.2 (P5) and Section 6.7 report both readings (rule: 14 beneficial and 2 harmful violations of 63 pairs; prediction text: one violation of 42 pairs, computed in `make_artifacts.py` as `p5_verbatim`); verdict table row shows both. The sentence blaming two-sidedness alone is replaced.
- **B7** Sentence "theory gave the right direction and the registered rule the wrong test" deleted. Discussion now states that P3's r−d half had no theorem and failed in 2/3 environments and that Remark 1 was formulated after the R4 results (also labelled in the remark).
- **B8** Fixed: sample sd (ddof=1) used in the table and text (83 over seeds; table prints 82.6); caption states the convention; R5.md prints population sd (67.4), recorded in `stats.json`.
- **B9** Fixed: "two of the three cells with ρ>1" (E3 fetch iid 0.5 has ρ=1.47 and reuse 27.7).
- **B10** Confirmed in `cwk/pipeline.py` and `kernels.py`. Setup 3.3 and Appendix C now describe exactly: HH_g one bin, rank 4, 8 restarts; HH_b/HH eight bins, rank 4, 4 restarts per bin; EB/IFA one bin, rank R, 8 restarts; ridge 1e-6; nugget n = max(c,1e-6)·tr(GGᵀ)/d with the stated grid; EB prior and noise as implemented. The ridge 1e-3 in PROTOCOL.md is disclosed as a deviation (rank 4 and rank R agree with the protocol). The asymmetry (EB gets rank R and one bin, HH rank 4 and eight bins) is argued from P2 and from rank ≥ r on all cells except FetchReach r=d+2, and marked as untested in Limitations.

## IMPORTANT
- **I1** Prop. 2(c) now assumes Gaussian ξ, ν, linearly independent products and known N; without Gaussianity it is the second-moment (outer) set.
- **I2** Prop. 4(c) reworded: skewness is no longer a "resolution"; if κ3(ξ1)≠0 the flipped model has a different law (third cumulant differs by 2s1³κ3 v1⊗3). The weak span condition and the ν-skewness issue disappear because the statement concerns the specific flip.
- **I3** Zero-command conditions added to Thm 1(iv) (g(a)≠0, σ>0) and Example 1 (a≠0; the a=0 case described).
- **I4** M⁻¹ replaced by M⁺; excess risk 4s1(a')²s1(a)²‖v1‖² v1ᵀM⁺v1; both cross-side orderings covered (proof checks both).
- **I5** Push-through with scalar nugget, G'(GᵀG+nI_r)⁻¹Gᵀ = G'Gᵀ(GGᵀ+nI_d)⁻¹; the appendix nugget is a scalar n.
- **I6** "Bayes rule" for the oracle, "EB" only for fitted arms, "BLP" for the best linear predictor (Setup 3.2).
- **I7** Prop. 5 states that all four terms are nonnegative and two depend on L; the ceiling table is relabelled as arm differences (columns K*−K*lm, K*lm−HH). Not re-estimated because arms with a common L at μ and μ̂ do not exist in the result files.
- **I8** Table of status and abstract changed: sign indeterminacy credited to factor analysis, ICA (Comon 1994, added and verified in Crossref) and location-scale models; the ambiguity requires both s and |s| in the model class.
- **I9** Thm 1 credited to the best-linear-predictor result; Prop. 3 credited to upstream Thm 2.2, H.2/Cor. H.3 and E.5; "corrected headroom criterion" removed; new content is stated precisely (Appendix F status table, intro C1 to C5).
- **I10** Checked against the upstream full text (downloaded 2026-11-29): the lower bound of Thm 3.6 (proof E.5, eq. 56) uses exactly the rotation I2+θuJ with unknown sign, as claimed; "second-order form of their construction" kept in cautious wording ("elementary Gaussian form of the same two-point argument"). Theorem and equation numbers verified (eq. 10, 16, Thm 3.3, Prop 3.2, Thm H.2, Cor H.3). Example 2 is credited to eq. 56.
- **I11** Checked: WhatIf's abstract and contribution list state the conditional-variance error of anchoring on the average effect. Attribution kept, worded as "its abstract states"; `refs_verification.md` updated.
- **I12** Sentence "recovered most of what a structural reference suggests" removed. Results report the 64-parent check, EB/HH loss ratio on those 64 parents (0.45 vs 0.43 on all 512; R² on the 64 parents cannot be recomputed because the 64-parent target variance is not stored), and state that at least one reference is not a Bayes rule at that resolution. NOT DONE: rerunning the quadrature at a finer grid (needs the simulator and populations; not possible within the rule that all numbers come from existing result files). Listed as a limitation.
- **I13** Reworded: gain comes from non-Gaussian sparsity-capturing priors, the Gaussian mixture being the most reliable by point estimate; IFA and GLR instability (Ball-in-Cup π=0.05, 0.1: 77.1/76.9 and 75.8/75.9) reported.
- **I14** "Saturation" replaced by "approximately saturated"; the claim that Theorem 3(b) explains P1 is dropped (it only motivates the prediction).
- **I15** Deviations paragraph (Section 5.2): ridge, unapplied Holm adjustment (and unadjusted intervals), report-script fixes, earlier misdescription of EB failures.
- **I16** Retitled and reframed (see above); project-log material compressed to the Provenance paragraph in Section 5.1 and Appendix E; relevance to neural world models argued explicitly with its limits.
- **I17** Float placement fixed (see above).
- **I18** Added the within-parent share rows to the information-limited table (HH 79/79/85/87%, EB 91/90/97/96%) and defined the metric in Setup.
- **I19** Done (see cuts above).

## MINOR
- **M1** Cell parameter renamed "amplitude"; λ defined (Setup, replication appendix).
- **M2** "the authors' simulators" replaced by "the simulators of Balestriero et al." everywhere.
- **M3** Oracle R² ranges given per family (45–67 new, 43–57 and 23–33 Stage-2, 70–83 upstream iid 0.5).
- **M4** Gain ranges tied to sets: 19 and 94 (two upstream gain cells, HH) and 18 to 94 (rank-one family, ρ≥0.46, HH_g).
- **M5** Main text uses the main-protocol numbers (RR 2.6); the rank-one appendix table notes the small differences.
- **M6** Prop. 2(a) now says "when the PSD constraint is slack".
- **M7** Prop. 3 states a≠a', M>0 and that continuity is an extra restriction (second moments allow any O(r) field).
- **M8** Remark 1 reworded (replacing all a_j by |a_j|; "exactly when not all same sign" for independent directions; dependent directions may coincide).
- **M9** Misalignment explanation attributed to rank-one blocks plus PSD; lifts of rank 2 and 3 (98.6, 98.5) reported.
- **M10** Partly changed. Rank argument added: for rank 3 the identified set is still {±J} (Γ has rank 4 unless |α|=1), so endpoints are forced; for rank ≥4 the endpoints are attributed (hedged) to the Burer–Monteiro iteration. The quantitative check: my derivation gives E[8(a'−a)²/(1+a²)]/E[2(a'−a)²] = 6−π ≈ 2.86 for uniform actions, not π as the report states; the observed loss ratio is 2.83 (2.74–2.86), computed in `make_artifacts.py`. Both are reported.
- **M11** LS_{|·|} rows softened (different rule; 20.1 is near reuse 17.6).
- **M12** K0 values given to two decimals (95.35).
- **M13** Venue versions: Liu–Moon–Schorfheide (Econometrica 88(1), 171–201) and Gaillac–Gautier (Bernoulli 28(1), 504–524) verified in Crossref; CF-GPS (ICLR 2019), Oberst–Sontag (ICML 2019) and Action Matching (ICML 2023) given from knowledge without pages (flagged in `refs_verification.md`); Robbins pages 157–163 and Anderson–Rubin pages 111–150 added from the standard citation (flagged, not database-confirmed). bibtex warns "empty pages" for the three proceedings entries, by design.
- **M14** Elsevier funding wording used. The journal's other mandatory declarations should still be checked at submission.
- **M15** Done. **M16** Done (TikZ dropped).

## Not addressed or partly addressed
- I12 quadrature rerun at finer grid (needs simulator and populations).
- I7 direct estimation of the four decomposition terms (no result files with a common L at μ and μ̂).
- B10 empirical test of HH at rank R or EB with context bins (needs new runs); argued and listed as a limitation.
- Main-text length is 30 PDF pages including the highlights page; it is at the upper end of the requested range.
