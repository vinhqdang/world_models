# Restructure plan for the Machine Learning manuscript (v2)

Author feedback on v1:
1. Twelve sections read as a collection of sections, not one paper.
2. The motivation in the introduction is weak and unclear.
3. There are no conceptual visualisations. Every figure is a chart generated from results.
4. There is no algorithm, and no visualisation of the algorithm.
5. There is no positioning against existing work.

Plan: keep all mathematics and every number. Change the structure, the narrative and the figures.

## The story in one paragraph (every section serves it)

1. A robot has an unknown actuator fault. We pushed with command `a` and saw a deviation. What would the same fault have done under command `a'`?
2. The fault is a shared hidden disturbance. Copying the residual (reuse) ignores that the fault acts through the command.
3. The textbook random-coefficient predictor (BLUP) needs the cross-action kernel. Factual data never show two actions in one episode, so they do not determine that kernel.
4. As a result, two worlds with the same factual data can give opposite counterfactuals. The shipped predictor resolves this by an arbitrary factorisation, so its counterfactual swings by up to 50 points between restarts.
5. We show exactly what factual data pin down: the symmetric part of the kernel. Only the skew part is free, and it lies in a computable convex set.
6. That gives a deterministic predictor built on the identified part, sharp risk intervals for any predictor, a minimax-regret refinement, and an algorithm with split-sample certificates.
7. On fault cells fixed in advance it removes the restart lottery and matches or beats the shipped predictor; on older cells it ties at best. We report the failures.

## Structure: 7 sections (main text ≤ 30 pages including figures)

**1. Introduction (≈ 4 pp)**
- 1.1 *A counterfactual question.* State the running example in plain words and give **Figure 1** (TikZ, conceptual).
  - Panel (a): one episode. The fault ξ is shared; the command `a` is taken and the outcome observed; the command `a'` is not taken and its outcome is the unknown.
  - Panel (b): two worlds, World A and World B. They differ only in the sign of the skew (coupling) part. Their factual distributions are identical for every action, and their counterfactuals for the same episode differ.
  - Build the two worlds from the paper's own rotation example (THEORY_v2 §3; Example 2 in the manuscript). Verify with a short script, `paper_ml/check_fig1.py`, that the factual moments agree and the counterfactual predictions differ, and quote the numbers in the caption.
- 1.2 *Why existing answers fall short.* One paragraph per family, each ending in what it lacks.
  - (i) Abduction–action–prediction with residual reuse: correct only if the disturbance does not pass through the action.
  - (ii) Random-coefficient BLUP (Hildreth–Houck type): needs the unidentified kernel; picks one point of it per restart. **Figure 2** shows this: a small data panel of the 20 restarts on the gain–rotation cells (fresh replicates), spanning 15.7 to 65.9 transport-share points, with the deterministic symmetric rule as a single line. It comes from the existing JSON.
  - (iii) Bounds on cross-world covariance (Aronow–Green–Lee and partial identification): bound the unknown but do not turn the bound into a predictor or a risk statement for one.
  - (iv) Robust linear estimation (Eldar and coauthors, Wiener-filter minimax): assumes an uncertainty set given by the analyst, not one derived from what the data identify.
- 1.3 *Our approach.* One paragraph, plus **Figure 3** (TikZ overview pipeline): factual episodes → moment regression on the action basis → identified set (symmetric part pinned, skew part in a convex set) → three outputs:
  - predictor (symmetric / regret / minimax);
  - sharp risk interval for any linear rule;
  - split-sample certificate.
- 1.4 *Contributions*, three bullets: identification; rules and bounds; algorithm with certificates and pre-specified evidence. Add one sentence on what is classical, pointing to the status table. The status table moves to Section 2.
- **Table 1, positioning.** Rows: residual reuse / SCM abduction; random-coefficient BLUP (HH); cross-world bounds (Aronow–Green–Lee); robust minimax estimation (Eldar et al.); partial-identification decision rules (Manski, Stoye); this paper. Columns:
  - uses the shared disturbance;
  - lets the disturbance depend on the action;
  - handles a non-identified kernel;
  - gives a risk bound for a given predictor;
  - chooses a predictor;
  - deterministic output;
  - certificate from held-out data.
  Use ✓ / ✗ / partial, with a footnote per partial.

**2. Problem and positioning (≈ 3 pp)**
- 2.1 Model, basis, linear rules, the target and the bin-level target (Lemma 0), with notation once. Notation table only if short.
- 2.2 Related work, organised along the columns of Table 1. Short; merge the old Related-work section here.
- 2.3 Tools we use, both classical: Lemma P1 (robust prediction saddle point) and Lemma P2 (regret / Chebyshev centre), with the status table of classical vs new.

**3. What factual data identify (≈ 4 pp)**
- 3.1 Prop. split and Thm. identified set.
- 3.2 The geometry, with **Figure 4** (TikZ, conceptual). Draw the PSD cone slice as a convex region and the fibre `{Γ ⪰ 0 : Π₊Γ = Γ_S}` as a segment/spectrahedral slice: the symmetric part is pinned and the skew coordinate α ranges over `[α₋, α₊]`. Mark the true world, World A and World B from Figure 1, a reuse-consistent point, and where the restarts land.
- 3.3 Stable point identification (Prop. stable) and when the set collapses to a point.
- 3.4 Why some cross-action restriction is necessary (Thm. necessity), moved here from the old basis section. The rest of the basis material goes to Section 5.3.

**4. From the identified set to a predictor (≈ 5 pp)**
- 4.1 Risk under partial identification (Thm. risk) and dual certificates (Thm. dual).
- 4.2 **Figure 5** (conceptual, can be computed from the closed form of the rotation example, but drawn clean). The x-axis is the true skew coordinate α across the identified interval; the y-axis is counterfactual risk. Curves:
  - reuse: flat, high;
  - symmetric rule: flat, identified risk;
  - BLUP of one lift: a parabola, zero regret at its own α and large at the far end;
  - regret rule: equalises the endpoints;
  - minimax rule.
  This replaces the current fig_interval or merges with it.
- 4.3 The rules: minimax (Thm. minimax, closed form for d = 2), integrated risk (Cor.), minimax regret (Thm. regret), and a short boxed paragraph "Which rule to use" (symmetric by default; regret refinement; minimax conservative).

**5. The algorithm: PI-BLUP (≈ 4 pp)**
- 5.1 **Algorithm 1** in a full algorithm box: inputs, folds A/B/C, per-bin moment regression, completability and η, modes symmetric/regret/minimax, risk intervals, certificate with optional context reweighting. **Figure 6** (TikZ) is the algorithm flow: three folds as coloured lanes, data → `T̂_b` → identified set → rule → certificate, with the SDPs marked. Give the cost per query, and say that there are no restarts and no nugget.
- 5.2 Guarantees: plug-in theorem (three regimes), split-sample certificate, target alignment under context shift. State what the implemented regret and minimax rules are and how they differ from the η = 0 theorem rules.
- 5.3 When the basis is in doubt: union over bases, falsification procedure, misspecification sensitivity. Short; detail to the supplement.

**6. Experiments (≈ 6 pp)**
- Open with three questions:
  - Q1: does the theory hold where we can compute it?
  - Q2: does the identified-part predictor remove the restart lottery without losing accuracy?
  - Q3: do the certificates hold, and at what cost?
- 6.1 Setup with **Figure 7** (TikZ illustration of the fault model): the commanded vector, the per-axis gain loss, and the rotated actuator frame (misalignment angle) acting on the commanded vector, for the planar ball-in-cup and the hand-reach wrist. Also give the cells, protocol, metric (transport share defined in words), and what was fixed in advance.
- 6.2 Q1 (synthetic; brief, table to the supplement).
- 6.3 Q2: headline fresh-data table and the existing per-cell figure; earlier cells in two sentences plus a supplement table.
- 6.4 Q3: certificates, strict vs noise-aware, with the coverage figure.
- 6.5 Pre-specified verdicts: one compact table; the details are in the supplement.

**7. Discussion and conclusion (≈ 1.5 pp)**
Limitations, then a 5-line conclusion that restates the story.

**Appendix:** proofs; unknown noise covariance. **Supplement:** everything else, as now.

## Figures (target 7–8 in the main text; at least 5 conceptual)

| # | kind | content |
|---|---|---|
| 1 | TikZ concept | episode with shared fault; two worlds, same factual data, different counterfactuals |
| 2 | data (small) | restart lottery vs deterministic symmetric rule (fresh cells) |
| 3 | TikZ concept | method overview pipeline |
| 4 | TikZ concept | geometry of the identified set: symmetric part pinned, skew interval |
| 5 | concept/computed | risk vs true skew for each rule |
| 6 | TikZ algorithm | Algorithm 1 flow across folds A/B/C |
| 7 | TikZ illustration | fault model: gain loss + rotated actuator frame |
| 8 | data | per-cell results and coverage (merge existing fig_cells and fig_coverage if space is short) |

Style rules:
- One colour-blind-safe palette across all figures.
- The same colour means the same rule everywhere: symmetric, regret, minimax, reuse, HH restarts.
- Thin lines, readable at column width, no chart junk.
- TikZ figures in `paper_ml/figs/tikz/*.tex`, included via `\input`, and also compiled standalone to PDF for the upload.
- Render every figure to PNG and look at it before finishing; fix overlaps.

## Writing rules

- Each section opens with one sentence linking it to the story and ends with one sentence leading to the next. No orphan sections; at most 7 numbered sections.
- The motivation must be concrete (the fault example), with a number: the 50-point restart swing.
- Keep all theorems and proofs, and keep every number traceable as now (`tables/nums.tex`).
- Keep all honesty statements: failures, exploratory labels, at-best-tie on earlier cells, strict vs noise-aware coverage.
- Keep the template, author, declarations and the generative-AI declaration verbatim (the only AI mention), and keep the abstract ≤ 250 words.
