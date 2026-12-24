# Submission record

- Date: 2026-12-01
- Journal: International Journal of Approximate Reasoning (Elsevier), Editorial Manager (IJA)
- Title: Counterfactual prediction under shared disturbances: when does structured transport beat residual reuse?
- Author: Quang-Vinh Dang (British University Vietnam)
- Submitted files: `paper_cf/submission/` at commit 65890b0 (Manuscript.pdf, LaTeX_source.zip, Highlights.txt, Figure_1-5.pdf)
- Keywords: counterfactual prediction; structural causal models; random-coefficient models; empirical Bayes; identifiability; world models
- Suggested classifications: Counterfactuals; Inference; Machine Learning; Robotics and Autonomous Systems; Transportability (or Causal inference – other)
- Manuscript number: IJA-D-26-01473
- Status: desk rejected by the Editor-in-Chief (decision received 2026-12-07).

## Notes for revision
- Post-hoc analyses X1-X4 (results/paper/X.md) are in Section 6.8 and Appendix G, labelled not pre-registered.
- Internal reviews and responses: internal/REVIEW_*.md.

## Editor's reasons (IJA-D-26-01473, desk reject)
1. Theory is mostly elementary consequences of classical linear prediction; the partially identified part (cross-kernel) is described but not used to bound the counterfactual prediction or to choose a rule.
2. The approach needs knowledge not obtained from data (the basis).
3. Few simulated environments with author-built configurations; most registered predictions not confirmed; no algorithmic claim.
4. Text reads as the record of an experimental campaign, long and in internal vocabulary; the general message is hard to identify.
Positive: candid about what is classical and about failed predictions.

---

# Submission 2: Machine Learning (Springer)

- Date: 2026-12-08
- Journal: Machine Learning (Springer), https://link.springer.com/journal/10994
- Title: What factual data identify about counterfactual transport: risk bounds and minimax rules for linear counterfactual prediction
- Author: Quang-Vinh Dang (British University Vietnam)
- Article type: original research
- Keywords: counterfactual prediction; partial identification; minimax regret; random-coefficient models; semidefinite programming; world models
- Submitted files: `paper_ml/submission/` at commit 8eef6f0 (Manuscript.pdf, Supplementary_material.pdf, LaTeX_source.zip, Figure_1-8.pdf, Cover_letter.txt)
- Prior submission declared: yes (IJAR, desk rejected; manuscript substantially rewritten)
- Manuscript ID: c868a834-b27f-4436-a858-4b12b92411b9 v1.0
- Status: submitted, awaiting editorial decision.

## Changes relative to the IJAR version (response to the editor's four points)
1. New theory using the identified set: identified risk of symmetric rules, sharp risk intervals with dual certificates, minimax and minimax-regret rules, plug-in and split-sample guarantees (internal/THEORY_v2.md).
2. Basis treated as a necessary, falsifiable assumption (necessity theorem, union of bases, falsification procedure, misspecification sensitivity).
3. Algorithm PI-BLUP; new pre-specified experiments (internal/THEORY_v2.md section 9, internal/PREREG_v3.md; results/paper/PI.md, PI3.md), including a fresh-data confirmation of the symmetric/regret rules.
4. Rewritten as one paper in seven sections with conceptual figures, a positioning table and an algorithm figure (internal/PAPER_PLAN_ml_v2.md).

## Known weaknesses to expect from referees
- Evidence from one simulator family; fresh replicates share cell definitions.
- On eleven earlier cells the new rules at best tie the Hildreth-Houck predictor; per seed HH wins 8 of 20 pairs on the fresh cells.
- Certificates: strict coverage 0.79-0.94; noise-aware rule adopted after strict failure; V1, V4, V7 failed.
- Code-availability statement points to the GitHub repository; check its visibility and contents.

## Technical check (2026-12-15)
- Request: Figure 7 was not cited in the text. Fix: added "(Figure 7)" at the description of the gain-rotation cells in Section 6.1; nothing else changed. Resubmit Manuscript.pdf and LaTeX_source.zip.
- Resubmitted 2026-12-15 with the amended Manuscript.pdf and LaTeX_source.zip (commit 71946e2); figures, supplementary material and cover letter unchanged.
- Status: resubmitted after technical check, awaiting editorial assessment.

## Decision (reported 2026-12-17)
- Desk rejected by Machine Learning (Springer). Editor: Lijun Zhang.
- Formal reason: the Contribution Information Sheet (CIS) required by the journal's submission guidelines was missing. This was an omission on our side.
- Substantive reasons (resubmission with a CIS not recommended):
  1. Contribution limited to a specific linear counterfactual prediction setting.
  2. Reported gains concentrated in a small set of simulated fault conditions.
  3. Risk bounds fell short of target coverage in several settings under the original evaluation criterion.
  4. Evidence for broader applicability and reliability remains limited.
- Overlap with the IJAR desk rejection: limited scope and weak empirical evidence (IJAR points 3 and 1) recur; presentation (IJAR point 4) was not raised.
- The decision email includes a transfer recommendation to other Springer Nature journals (journals not named in the text received).
- Lesson for any next submission: check journal-specific mandatory forms (e.g., CIS) before submitting.
- Status: closed.

# Submission 3: Statistics and Computing

- Date: 2026-12-20
- Journal: Statistics and Computing (Springer), https://link.springer.com/journal/11222 (hybrid; no submission or publication fee; APC only if open access is chosen after acceptance)
- Title: Identification and semidefinite certificates for counterfactual prediction from factual second moments
- Authors: Quang-Vinh Dang (British University Vietnam), Dat Le (Ho Chi Minh City University of Economics and Finance; corresponding author, datla@uef.edu.vn), Minh Ngoc Dinh (Millennia University)
- Submitting author: Quang-Vinh Dang (for convenience); correspondence to Dat Le
- Keywords: partial identification; semidefinite programming; minimax linear prediction; random-coefficient models; counterfactual prediction; betting confidence bounds
- Submitted files: `paper_sc/submission_SC/` at commit 16dcf6a (counterfactual_certificates_manuscript.pdf, ESM_1.pdf = Online Resource 1, counterfactual_certificates_latex.zip, cover_letter_SC.txt)
- Author contribution (entered in the interface): Q.-V.D. conception, methodology, software, analysis, figures, main text; D.L. and M.N.D. validation, review and editing; all authors approved.
- Code and data: GitHub repository (no archived DOI, author decision); data G2F on CyVerse, DOI 10.25739/tq5e-ak26.
- Prior submissions declared in the cover letter (IJAR and Machine Learning, both desk rejected; this is a re-scoped rewrite).
- Upload issue fixed during submission: the orcidlink package clashed with the journal's class (\orcidlogo); package removed, ORCIDs kept in the declarations.
- Internal reviews before submission: paper_sc/REVIEW_r1.md to REVIEW_r12.md (r12: ACCEPT).
- Status: closed, rejected (see Decision below).

## Known weaknesses to expect from referees
- Finite-sample accuracy gate failed; claims limited to population identities, solver accuracy, cost and certificate validity under assumptions.
- Coverage failed under misspecification (R-NL 0/40, one other cell 35/40).
- Case study negative: superiority over calibrated shrinkage not met; pre-freeze power check found it unwinnable.
- Fibre-path benchmark is exploratory (not pre-registered); full-rank design post hoc; computational gain narrow.
- Two self-citations added at submission (Discover AI 2026; Array 2026).

## To add at revision (found 2026-12-24, after submission)
- Cite and contrast WorldKernel (arXiv 2606.10934): also uses positive semidefinite second-moment matrices across interventions to bound counterfactuals. In the parts read, it treats binary outcomes with known marginals, without covariates, finite-sample estimation or dual certificates.
- Consider citing arXiv 2607.21667, 2610.31706 and 2610.05198 (identification limits and bounds for digital twins and patient world models).

## Decision (reported 2026-12-24)
- Rejected by Statistics and Computing on an Associate Editor assessment, without referee reports. Editor: Ajay Jasra. Submission ID 149f33d2-9d3e-470c-921a-50a85a11c5d9.
- Reasons:
  1. Main contribution hard to identify; no hierarchy among identification, robust prediction, optimisation and certification.
  2. Increment over covariance completion, minimax estimation, SDP duality and bounded-mean inference not established; explicit comparison with the closest prior work needed.
  3. No practical benefit on real data: no improvement over calibrated shrinkage (Table 4).
- Transfer to another Springer Nature journal offered; no journal named in the text received.
- Recurring across all three rejections: limited contribution or scope, and weak empirical evidence.
- Plan: internal/PLAN_after_SC.md
