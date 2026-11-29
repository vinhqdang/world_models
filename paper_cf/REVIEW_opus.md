# Referee report: "When Can Counterfactual World Models Beat Residual Reuse? Saturation, Gauge, and Empirical-Bayes Limits of Same-Disturbance Transport"

Target journal: Neural Networks (Elsevier). Manuscript: `paper_cf/main.tex`, `sections/*.tex`, compiled `main.pdf` (56 pages, elsarticle preprint 12pt).
Sources checked: `results/paper/PROTOCOL.md`, `R0`–`R6.md/.json`, `R2c_E1o_P.json`, `R4_synth.json`, `R5_synth.json`, `raw/*.json` (per-parent losses), `results/cwk/STAGE0.md`, `STAGE2.md`, `results/k0/K0.md`, `results/design/notes_2611.24778.md`, `refs.bib`, `refs_verification.md`, the generated `tables/*.tex`, the code in `cwk/pipeline.py` and `cwk/kernels.py`, and the git history (protocol commit `bd5b3d1`).

## Recommendation: major revision

The paper is honest in intent. The pre-registration is real: `bd5b3d1` (27 Nov 07:52) comes before the sealed-cell draw (07:52:47) and before every R1–R6 result commit. Four of six failed predictions are reported as failures, and most numbers match their sources: I checked 60+ values and found no fabricated ones. It is not ready for submission, for three reasons.

1. **Theory errors.** Two stated results are false as written. Theorem 1(ii) contradicts itself for rank-deficient `M`. Proposition 2(b) contradicts Proposition 2(e) and the paper's own misalignment experiment. Several other statements leave out assumptions their proofs use (Gaussianity, linear independence of the products ψ_jψ_k, `g(a)≠0`, invertible `M`), and one "resolution" in Proposition 4 contradicts that proposition's own hypothesis.
2. **Misdescribed robustness failures.** The raw per-parent losses do not support the "one failed fit" (E2o_rd) and "one poor seed" (fetch_iid50) explanations. On both cells rc_eb_gmm is worse than HH in every seed. The cause is a heavy tail: a handful of parents with catastrophic losses. The same pattern drives the unreported rc_eb_gmm shortfall on hand_affine100. This is the main practical weakness of the headline method, and the manuscript attributes it to bad luck.
3. **Thin contribution and weak journal fit.** Most of the theory is elementary linear-Gaussian prediction: projection, the Pythagorean identity, Tweedie's formula, and a two-point minimax bound. The empirical headline (a sparse mixture prior beats the linear predictor on cells built with sparse gated drivers) is expected. There is no neural-network content beyond an MLP mean predictor and some baselines, and no learned latent world model, although the title is about "counterfactual world models". A Neural Networks desk editor may question scope. If the theory is fixed, the novelty claims are scaled back, and the paper is cut to about 30 pages, it could be publishable as an analysis paper. A statistics or causal-ML venue (or TMLR) may fit better.

---

## BLOCKING (fix before submission)

**B1. Theorem 1(ii) is false for singular `M` and contradicts its own third sentence.** `sections/theory.tex:19`, proof `sections/appendix_proofs.tex:22`.
- The claim reads: "Reuse coincides with the BLUP iff K(a',a)=M(a), which requires M(a)≻0."
- Counterexample: d=2, r=1, N=0, G(a)=G(a')=(1,0)ᵀ. Then K=M=diag(1,0), which is singular. R(reuse)=R(BLUP)=0, but L*=KM⁺=diag(1,0)≠I. The same sentence block also says that with N=0, reuse is exact iff G(a')=G(a), and that case nearly always has singular M (d>r).
- The proof only shows that the matrix L* equals I iff M≻0 and K=M. Equality of risks is a different statement: tr[(I−L*)M(I−L*)ᵀ]=0 ⇔ (I−L*)M=0 ⇔ M=KM⁺M=K, using range(Kᵀ)⊆range(M).
- **Fix:** "R(reuse)=R(BLUP), equivalently L*ϱ=ϱ a.s., iff K(a',a)=M(a). L*=I as a matrix iff in addition M≻0." Update intro C1 (`intro.tex:15`, already phrased correctly) and the proof.

**B2. Proposition 2(b) contradicts Proposition 2(e) and the misalignment results.** `sections/theory.tex:45` vs `:52`, `results.tex:82`.
- Part (b) says unconditionally: "For d≥2 the antisymmetric parts A_jk are not identified." Part (e) shows that when Γ_jj and Γ_kk have rank ≤1, A_jk is determined by S_jk and positive semidefiniteness. The misalignment-only world (r=1, rank-one blocks, rank-1 lift = oracle 98.8) is exactly such a case.
- The first claim of (b) also fails. With N=0 and a singular Γ, PSD can identify the split of Γ₀₀+N. Example: d=r=1, ψ=(1,a), Γ=[[b₀²,b₀b₁],[b₀b₁,b₁²]]. Moving δ>0 from Γ₀₀ to N gives det=−δb₁²<0, and N cannot become negative, so N=0 is identified whenever b₁≠0. This is the offset-plus-gain single-driver case of hand_affine50.
- **Fix:** "From the moment equations alone, Γ₀₀ and N are not separated and A_jk does not enter. Under the PSD and rank constraints both stay unidentified when the constraints are slack (e.g. N≻0, Γ_S≻0, part (d)), and can be identified on the boundary (part (e))." Rephrase the abstract's "but not the antisymmetric parts" (`main.tex:34`) and intro C2 (`intro.tex:16`) to "in general".

**B3. The rc_eb_gmm failures are misattributed; the raw data contradict the text.** `results.tex:58`, `results.tex:103`, `protocol.tex:38`, `discussion.tex:7`, `sec:limits` (`discussion.tex:36`), abstract `main.tex:34` ("one EB fit broke down on one cell").
- I recomputed per-seed and per-parent losses from `results/paper/raw/`.
  - **E2o_rd (r=d, Ball-in-Cup):** EB/HH mean-loss ratio is 4.22, 4.43 and 3.73 in seeds 0, 1 and 2. All three seeds sit at R²≈60, not two good seeds and one failure. In each seed about 90% of EB's loss comes from 5 of 512 parents, while EB's median per-parent loss is only 0.19–0.29 of HH's. This is a systematic tail failure, not a failed fit.
  - **fetch_iid50:** EB/HH ratio is 18.7, 11.4, 6.5, 15.5 and 14.6 across the five seeds, so every seed is far worse than HH and than reuse. "a wide interval because of one poor seed" (`results.tex:103`) is false. In 4 of 5 seeds the top five parents carry 88–96% of EB's loss.
  - **hand_affine100:** rc_eb_gmm is 90.8 [78.7, 96.2] against 96.6 for HH (`R3.md`). The manuscript never mentions this. The EB/HH ratio is 1.3–6.2 across seeds, again with heavy tails.
  - On the headline P and SEALED cells the EB advantage holds in every seed (EB/HH loss 0.21–0.47), but EB's top-5 share of loss is still 2–3 times HH's.
- **Fix:** replace the "one failed fit" and "one poor seed" language with an accurate description: rc_eb_gmm has a heavy-tailed failure mode on a few parents, seen on E2o_rd, fetch_iid50 and hand_affine100. Report per-seed values and a tail statistic (median loss, or loss trimmed of the top 1% of parents) for EB and HH. Add hand_affine100 to the list of EB weaknesses in the abstract, the intro, the discussion and decision-list item 3. Diagnose the cause: posterior-mean extrapolation for residuals outside the support of the fitted mixture is the obvious candidate. Also note that `protocol.tex:38` ("produced a failed fit in one seed") then needs correcting.

**B4. The replication claim overstates what was reproduced.** `results.tex:9`.
- The text says that the outcome-blind oracle, exact-mean reuse, factual copy and interaction ratio "reproduce the upstream values at the default population size to the printed digit".
- `STAGE0.md` disagrees for factual copy at λ=0.5 (−14.2 vs upstream −23.4) and λ=1 (−100.9 vs −87.2). STAGE0 itself says copy and ρ match only at λ=0.
- **Fix:** limit the claim to the oracle and exact-mean reuse (all λ) plus copy and ρ at λ=0, and list the mismatches.

**B5. The paper says "before any result was computed", but results on the same cells already existed.** `intro.tex:20`.
- P1 and P5 concern the nine Stage-2 cells and the upstream cells. hh_binned, oracle_kernel* and reuse had already been evaluated on those cells (`STAGE2.md`, committed 26 Nov). P2 and P3 were written after the K0 synthetic results (`K0.md`, 27 Nov 06:01).
- `protocol.tex:29` is accurate ("before any result of the new runs existed"). The introduction is not.
- **Fix:** use the protocol wording, and state which predictions concern previously analysed cells.

**B6. P5: the registered prediction and the registered rule differ, and the paper discloses neither difference.** `protocol.tex:35`, `results.tex:103`, `discussion.tex:26`, `tab_verdicts`.
- `PROTOCOL.md:196`, the prediction verbatim: "on upstream **additive** cells every **HH/EB** arm within 1.5 of rr_learned."
- `PROTOCOL.md:203`, the rule: every upstream cell, including hand_affine50/100, with pck_pol added to the arm list.
- The paper reports the rule and blames the failure on two-sidedness. Under the verbatim prediction (additive cells, HH/EB arms only) there is exactly one violation, rc_eb_gmm on fetch_iid50 (−2.21). pck_pol on hand_load is not an HH/EB arm.
- The verdict ("not confirmed") stands under both readings, so this is a disclosure issue, not a verdict issue. Still, "P5 failed because it was written two-sided, and because two arms were harmful on two additive cells" (`discussion.tex:26`) is misleading. **Fix:** state both readings.

**B7. "In each case the theory gave the right direction and the registered rule gave the wrong test" is spin.** `discussion.tex:26`.
- P3's r−d half: the paper itself says no theorem supports it (`theory.tex:132`), and it failed in two of three environments.
- P4: Proposition 4 predicted a likelihood blind to the flip. The explanation (Remark 1, cross-axis products) is post hoc. It does not appear in `PLAN.md` or `PROTOCOL.md`, and the results section itself calls it untested (`results.tex:99`).
- **Fix:** delete the sentence. Mark Remark 1 as formulated after the R4 results.

**B8. Number inconsistency between text and table in the gauge study.**
- `results.tex:71` gives "a standard deviation of 67 over seeds" (population sd, ddof=0, from `R5.md`). Table `tab_gauge` prints 82.6 (sample sd, ddof=1). All sd entries in that table use ddof=1 while R5.md uses ddof=0 (e.g. hh_sym misalignment-only: 37.3 vs 30.47).
- **Fix:** choose one convention, use it in both places, and state it in the caption.

**B9. Factually wrong statement about the interaction ratio.** `results.tex:25`.
- The text says "the cells with an interaction ratio above 1 are the ones where reuse is close to or below zero". E3 fetch iid 0.5 has ρ=1.47 and reuse 27.7 (`R1.md`).
- **Fix:** "two of the three cells with ρ>1".

**B10. The HH estimator is misdescribed, which hides a difference in how the arms are treated.** `setup.tex:48`, `appendix_rest.tex:24`, `protocol.tex:21`.
- The paper says HH lifts to "rank-R" with eight restarts. In the code (`cwk/pipeline.py:446`, `_hh(ctx, bins, 4, basis)`; `:243/349`, restarts 4 when bins>1), hh_binned/hh_binned_nug use a fixed **rank-4** lift with **4** restarts. Only the EB/idt lifts get rank R = number of drivers.
- The ridge also differs: the code uses 1e-6 (`kernels.py:375`), while `PROTOCOL.md:157` says 1e-3.
- By the paper's own Proposition 2 and Example 2, the rank matters for the gauge, so the EB arms receive privileged rank information that HH does not. The Gaussian control (P2: EB = HH within 0.22) suggests this does not drive the headroom, which is a point in the paper's favour. It must be stated and argued explicitly.

---

## IMPORTANT

**I1. Missing hypotheses in Proposition 2(c).** `theory.tex:46`, proof `appendix_proofs.tex:42`.
- The proof uses Gaussian ξ, ν ("the factual law ... depends only on m(a)") and linear independence of {ψ_jψ_k}, part (a). Neither appears in the statement.
- Without Gaussianity, higher moments can shrink the set. Without independence, the identified set also contains changes to symmetric blocks.
- Add both assumptions, or call the set "identified from second moments".

**I2. Proposition 4(c), third resolution: it contradicts the hypothesis, and the cumulant condition is too weak.** `theory.tex:85`, `appendix_proofs.tex:69`.
- The proposition assumes ξ₁ symmetric, so E[ξ₁³]=0. Skewness is therefore not a resolution inside the model; it removes the ambiguity by violating the assumption. Reword: "if ξ₁ is not symmetric, the flipped model generally has a different law, detectable through third moments."
- The identification argument needs v₁^{⊗3} ∉ span{v_k^{⊗3}: k≥2}. "v₁ is not among the other directions" is not enough: for d=2 the symmetric rank-one cubic tensors span only 4 dimensions.
- A non-Gaussian ν adds a constant third cumulant. Assume ν Gaussian or symmetric.

**I3. Missing nondegeneracy conditions at zero command.** `theory.tex:21` (Theorem 1(iv)), `theory.tex:30` (Example 1).
- "The BLUP is exact" and "L*=(a'/a)gg^T/‖g‖²" need g(a)≠0 and a≠0. At a=0 we have M=0, L*=0, and the BLUP equals the blind rule with risk a'²‖g‖².
- This is exactly the zero-command case the paper is about. State the condition.

**I4. Proposition 4(b) uses M⁻¹ although M need not be invertible.** `theory.tex:84`, `appendix_proofs.tex:67`. Replace M⁻¹ with M⁺. Also state that the formula covers both cross-side orderings.

**I5. Dimension error in the nugget transport.** `theory.tex:27` writes G'(GᵀG+N)⁻¹Gᵀϱ with N a d×d matrix added to an r×r matrix. The push-through identity holds only for a scalar nugget nI. Write G'(GᵀG+nI_r)⁻¹Gᵀ = G'Gᵀ(GGᵀ+nI_d)⁻¹. `appendix_rest.tex:24` writes "N_i I" with N_i already defined as a multiple of I.

**I6. Name the theoretical optimum the Bayes rule, not "EB".** `setup.tex:42`, `theory.tex:18,121`.
- The theory's "EB posterior mean" is the oracle Bayes rule under the true prior. The experimental rc_eb_gmm is an estimated empirical-Bayes procedure.
- Calling both "EB" makes R(EB) ≤ R(BLUP) look like a property of the fitted arms, which B3 shows is false on some cells.
- Use "Bayes rule / posterior mean" in Section 4 and keep "EB" for the fitted arms. Likewise "BLUP" with a known mean is the best linear predictor; "unbiased" adds nothing.

**I7. The empirical ceiling decomposition is not the theoretical one.** `theory.tex:128`, `results.tex:40`, `tab_ceiling`.
- The decomposition terms are nonnegative, and the mean-predictor term E‖e(a')−Le(a)‖² depends on L.
- The table's "kernel effect" (oracle_kernel_lm* − hh_binned_nug) compares two arms with different L and therefore different mean terms. It can be negative (−6.1), so it does not estimate the kernel-estimation term.
- Say explicitly that the table reports differences of arms, not estimates of the four terms, or estimate the terms directly: the same L evaluated with μ and with μ̂ gives the mean term exactly.

**I8. Proposition 4 is said to have no known part (Table 1, `theory.tex:146`), and the abstract says "gain actuators carry a sign ambiguity".**
- Sign indeterminacy of loadings and sources is classical: in factor analysis, in ICA (Comon 1994), and in heteroscedastic location-scale models, where only |σ(x)| is identified. The piecewise flip across a zero set is a modest functional extension.
- For the actual gain signature s(a)=a, the ambiguity exists only if the model class contains |a|. The C¹ condition and the basis (1,x) both remove it, as the paper concedes (`theory.tex:89`).
- Fix the table entry and the abstract/highlight: "a sign ambiguity at zero command arises when the model class contains both s and |s|."

**I9. Novelty claims for Theorem 1 and Proposition 3 are too strong.**
- Theorem 1 is the textbook best-linear-predictor result, with reuse as the case L=I. "Exact equality conditions" are one line, and one of them is wrong (B1).
- Proposition 3 is a two-point Gaussian minimax bound. The upstream paper already proves positive minimax risk for unrestricted individual counterfactuals (Thm H.2 / Cor H.3 per `results/design/notes_2611.24778.md:11`), and the manuscript never cites these.
- Cite H.2/H.3 and position Proposition 3 against them. Downgrade "new" to "elementary consequence" where appropriate. Remove "the corrected headroom criterion" (`intro.tex:27`): "corrected" relative to what?

**I10. Unverified claims about the upstream proofs.** `theory.tex:76` and `discussion.tex:22` say the lower bound of upstream Theorem 3.6 "is built from a rotation whose sign cannot be recovered from factual data", and that Proposition 3 "is the second-order form of their lower-bound construction". According to `refs_verification.md` and the reading notes, the appendices (where that proof lives) were not read. Check the proof or remove the claim.

**I11. Unverified attribution to WhatIf.** `related.tex:7` and Table 1 attribute to yang2026whatif the observation that "replacing an individual effect by a conditional mean costs the conditional variance". `refs_verification.md` says this "was not re-checked against the full text". Verify against the full text or drop it.

**I12. The structural Bayes reference is called unvalidated, then used as a benchmark.**
- `results.tex:50` says the reference is unvalidated. On the 64-parent check, the full-simulator quadrature "exact Bayes" scored 92.0, below rc_eb_gmm's 95.2 on the full cell. A Bayes rule cannot be beaten in expectation on the same information, so one of the two references is not a Bayes rule.
- Yet `discussion.tex:7` says the mixture prior "recovered most of what a structural reference suggests is available".
- Remove that sentence. Report rc_eb_gmm and HH on the same 64 parents. Rerun the quadrature at a finer grid or kernel width (cheap: 0.6 job-hours).

**I13. "The gain is specific to the Gaussian-mixture prior" is overstated.** `results.tex:48`. idt (an independent-factor model with location-mixture sources) reaches 94.5/92.2/96.9/98.4, and glr_iso reaches 96.1/98.1 on FetchReach and SEALED. Say instead that the gain comes from non-Gaussian, sparsity-capturing priors, of which rc_eb_gmm was the most reliable on these cells. Also mention that idt and glr_iso are unstable (E2o_pi5: 77.1 and 75.8).

**I14. "Saturation" is asserted for the Stage-2 cells where it does not hold.** `theory.tex:110`. Theorem 3(b) needs N=0 and a full-column-rank G(a) at every executed action. Gain columns vanish at zero command, and the saturating and deadzone cells are misspecified. The data show HH 79.1 against an exact-mean kernel oracle of 95.2 on the saturating cell. Call it "approximately saturated, up to estimation and mean error" and drop "the reason that ... saturate".

**I15. Protocol deviations not mentioned in the paper.** `protocol.tex:38` says "No deviation was recorded". Missing:
- Holm adjustment across environments was registered (`PROTOCOL.md:187`) and never reported.
- The HH ridge and lift rank differ from the protocol text (B10).
- The report-script fixes changed how the R4/R5 subsets were computed.

List these in the deviations paragraph.

**I16. Journal fit and framing (desk-editor view).**
- The title promises "counterfactual world models", but no latent world model is trained: everything is state-level with exact simulator states.
- Neural networks appear only as an MLP mean predictor and as baselines (CVAE, RealNVP).
- The paper reads as an internal research log ("Stage 0/1/2", "earlier project", "gate P-A", "kill test").
- Consider retitling, e.g. "When does structured same-disturbance transport beat residual reuse? A random-coefficient analysis with pre-registered tests". Compress the project history into one paragraph, and argue the relevance to neural world models explicitly, or target a statistics or causal-ML venue.

**I17. Every table floats to the end of the PDF.** Pages 48–56 come after the references. Table 1 (theory status) appears 35 pages after the theory section, and Table 2 (verdicts) after the bibliography. Use `[htbp]` or `\FloatBarrier` per section, or move secondary tables to the appendix.

**I18. Add a metric that isolates the transport gain.** The pooled R² includes between-parent variance, so the outcome-blind oracle already scores 45–67%. Also report the fraction of within-parent variance explained, (R²−R²_oracle)/(100−R²_oracle). On E1o_P this puts HH at 79% and EB at 91%, which is the quantity readers care about.

**I19. Length (56 pages): what to cut or move.**
- Move to the appendix: §6.1 replication (keep two sentences), §6.2 rank-one family (Table 4), Tables r6, p1, upstream (keep harm), tab_sign_real (fold into text), tab_controls (fold into the headroom table).
- Cut: §4.7 (merge into protocol: one line per prediction), §7.5 (overlaps §7.4), Appendix D.2 persistence (one sentence), the K0 table (one sentence).
- Remove the repeated "we suspect … but did not test" hedges (results 50, 99, 108; limitations 34; App. D 42). One paragraph in Limitations is enough.
- Replace arm identifiers in the prose (hh_binned_nug, rc_eb_gmm, oracle_kernel_lm*) with short symbols defined in one notation table.
- Target: about 25 pages of main text in preprint format, plus appendix.

---

## MINOR

**M1. Notation clashes.** ν denotes the fresh noise in the theory but also a Stage-2 cell parameter ("E1 gain with ν=0.8", `results.tex:25`; "nu 0.8" in tables). λ (replication dial) is never defined. Rename the cell parameter and define λ.

**M2. Ambiguous "the authors".** In a single-author paper, "use the authors' simulators" (abstract, `main.tex:34`; `intro.tex:7`; `protocol.tex:9`) reads as the present author. Write "the simulators of Balestriero et al.".

**M3. Calibration claim too broad.** `setup.tex:52`: "In the experiments the oracle R² is calibrated to about 50 per cent" holds only for the new cells. Stage-2 iid 1 cells have 23–33; upstream iid50 cells have 70–83.

**M4. Inconsistent gain ranges.** `intro.tex:23` and `discussion.tex:14` say "19 to 94 points"; `results.tex:17` says "18 to 94". The sets differ (upstream gain cells vs rank-one cells with ρ≥0.46). Name the set each time.

**M5. Duplicate numbers for the same cell.** The rank-one table (earlier stage) and R3 give slightly different values for the same cells (hand_affine100 reuse 2.7 vs 2.6; affine50 HH 96.6 vs 96.7; hand_l0 pck_pol −1.2 vs −1.47). Use one run, or label both clearly.

**M6. Proposition 2(a), "only if" direction.** The perturbation T_jk + c_jk E must keep a PSD Γ, which needs slack. Add "when the PSD constraint is slack".

**M7. Proposition 3 needs a ≠ a' and M>0.** The proof divides by d(x,a)+d(x,a') and by M; state both. The intro's "fix the loading matrix only up to a continuous rotation field" (`intro.tex:16`) is imprecise: second moments allow any O(r)-valued field, and continuity is an extra restriction. On a disconnected action set, O(r)\SO(r) also appears.

**M8. Remark 1 wording.** `theory.tex:92` says "A sign flip that acts on coordinate j alone replaces a_j by |a_j|", then writes a covariance with every a_j replaced by |a_j|. Fix the wording. "These two matrices differ whenever two coordinates have opposite signs and their directions are not parallel" can fail with three or more coordinates and linearly dependent directions; say "generically".

**M9. Misattributed mechanism in the misalignment result.** `results.tex:82`: "so the rank constraint pins the antisymmetric part". By Proposition 2(e) the pinning comes from the rank-one blocks plus PSD, not from the lift rank, and lifts of rank 2 and 3 give 98.6 and 98.5 as well. Reword.

**M10. Rotation study: one point unexplained, one check worth adding.** Lifts of rank >r land at the endpoints ±J (99.8 or about −41) rather than in the interior of the identified segment; give a sentence on why (implicit bias of the Burer–Monteiro iteration). Also add the quantitative check that supports the theory: with uniform a, E[8(a'−a)²/(1+a²)]/E[2(a'−a)²] is about π, against an observed loss ratio of about 2.8.

**M11. ls_unsigned rows.** `results.tex:21` presents them as "the behaviour Proposition 4 predicts". ls_unsigned is a different rule, not a fitted alternative world with the same factual law; its 20.1 on dial_d2_l100 is roughly reuse (17.6). Soften.

**M12. Rounding in the K0 table.** The table prints 95.3 while the text says 95.35. Use consistent rounding.

**M13. Bibliography details.** buesing2019cfgps has year 2018 (arXiv) but appeared at ICLR 2019; give the venue version for published items (CF-GPS, Oberst & Sontag ICML 2019, Action Matching ICML 2023, Liu–Moon–Schorfheide Econometrica 2020?, verify). robbins1956 and anderson1956 lack pages.

**M14. Funding statement.** Elsevier's standard wording is "This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors." Also check the journal's current list of mandatory declarations before submission.

**M15. Prose tics to remove.**
- "we state it plainly" (`intro.tex:23`)
- "The four failures are informative." (`discussion.tex:26`)
- "the price of flexibility" (`discussion.tex:7`)
- "The first confirmation understates the problem." (`results.tex:71`)
- "costs little" (`discussion.tex:30`)
- the title's three-noun list
- many short verdict sentences opening paragraphs ("P3 is not confirmed.", "On the real cell, P4 is not confirmed.")

Mostly fine, but the self-auditing tone ("We read the result as follows, and we mark it as an explanation that has not been tested") recurs often enough to feel formulaic.

**M16. Tikz is loaded but unused.** PLAN.md promised a TikZ Figure 1 (the nested family and information sets). Add that figure (it would help readers) or drop the packages.

---

## Checks that passed

**Theory, re-derived:**
- Theorem 1: risk expansion, completion of the square and range argument, parts (i) and (iv).
- Example 1: the reuse-vs-blind condition a(a−2a')<0 ⇔ same side and |a'|>|a|/2.
- Example 2: kernel (1+aa')I+(a'−a)J, excess 8(a'−a)²/(1+a²), symmetric completion 2(a'−a)²/(1+a²), reuse 2(a'−a)², eigenvalues 1±|α|.
- Proposition 2(d), (e); Proposition 3 minimax bound (two-point average equals C'+E f²); Proposition 4(a), (b), the C¹ and analytic resolutions, the flat-zero example.
- Theorem 3, including (b) G^T(GG^T)^+=G^+, (c) Tweedie plus Cramér plus Cramér–Wold, and the exchangeable examples.
- Proposition 5.

**Numbers (60+ checked against R0–R6, R2c, STAGE0, STAGE2, K0; all match except those listed above):**
- Abstract and intro: 4.8–6.5; 3.2 (98.8 vs 95.6); up to 10.6; −2.2; −11.8/−12.8, 6.4/11.0.
- §6.1: 49.0 vs 41.4/41.6; −0.8 [−6.2, 4.1]; −4.9 [−16.8, 5.8]; −6.8 at 41.5.
- §6.2: 2.7/96.8/97.4; 76.8/96.6; −10.3/20.1 vs 88.1/97.5; 98.1 vs 97.6.
- §6.3: 12–101; −9.2/91.3; 0.5/99.1; P1 1/9 cells; 2/9 without oracle_quad; ≤1.3 on eight cells, 6.0 (85.1 vs 79.1); 98.5/94.2/98.3; +6.11 [2.14, 12.72]; mean term 0.4–13.1, larger on 7/9; 78.9/50.0/50.3/86.3/67.8.
- §6.4: 71.7/76.7/78.0/83.3; 88.7/90.2/93.7/95.6; 95.2/95.5/98.5/98.8 with intervals; Pdata and Piid50 values; npmle 90.3/91.1/86.1/90.7 with the 1.6/7.6/4.9/12.4 gaps; flow, idt, glr, cvae ranges; struct 97.7/97.9/99.7/99.7 (0.9–2.5 above EB); R2c 92.0/92.0/97.6/99.99; oracle_kernel_lm 0.3/33.9/−104.6/−549.6.
- P2 +0.04/+0.02/+0.22 with intervals; T 1.5 points ×3.
- P3: 8.5–10.6; 0.97/0.85/0.99; (3.7, 6.5, 3.5), (−29.0, 5.3, 3.3), (3.5, 4.8, 6.0).
- P6 and gauge: 80.4/43.2; 64.0/49.6/4.4; 9 good / 9 wrong fits, 99.8 and −38.8 to −44.0 (from `R5_synth.json`); −960.3/98.8; 65.5/65.7; MIS 1.8/97.8/98.2/99.0/99.1 and 74.3/95.3/95.0/96.2/96.0.
- P4: NLL 1.5529/1.5507; 38.2/16.7; 69.0/90.2; 93.6–94.2; skew ≤4.0; 2.5493/1.2933 (1.256 nats); −4.1/96.3 (100.4); 2.4334/2.1438, 54.1/92.3.
- P5: 4/9 cells; 14 gain violations; 18.6–20.6 and 88.1–94.8; −2.21, −3.21; −1.44/−1.24/−1.35/−1.37; 29 intervals below zero; six beyond 1.3; HH ≤0.63; pure-offset cells ≤0.6.
- R6: 22.5→16.0; 93.5/94.8→80.9/82.8; 94.6→50.2; losses of 1.3–2.7 points on the other two cells.
- Discussion: 12–34 for ρ 0.3–0.85; 70–101 for ρ>1.4; 66.6 vs 57.7; hh_nug_ref within 0.1 on 8/9 and −1.6.
- App. D: −2.4/−2.0/−0.7/+0.3; −1.2/+0.8/+0.3; Holm p 0.0059/0.1016/0.1719; 9.3–19.8; κ̂ 0.21–0.30 vs 0.464; |z| 4.0–7.1 on 5/6; K0 −4.04 [−4.31, −3.78], +0.09, +0.17, 71.8, +0.49, 95.35/80.46.
- App. B: realised oracle 45.4–57.7 and SEALED 66.6; sealed draw E3o, π=0.219, r=4.

**Other checks:**
- Verdicts P1–P6 in `tab_verdicts` match R1–R5 under the implemented rules (but see B6).
- Pre-registration timeline: verified in git.
- References: all 23 arXiv ids queried through the arXiv API on 2026-11-29. Titles, author lists and years match `refs.bib`; none is fabricated. DOI items look correct.
- Mentions of AI tools, language models or automated writing: none in `main.tex`, `sections/*.tex`, `refs.bib` (only the arXiv category "cs.AI") or the PDF metadata.
