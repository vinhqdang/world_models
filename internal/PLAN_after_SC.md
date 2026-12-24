# Plan after the Statistics and Computing rejection

## Assessment of the three points
1. Hierarchy: justified. Section 1.2 lists six contributions of equal rank. The abstract mixes results with five failed or negative
   outcomes. The fibre solver takes a proposition, a section and a benchmark, and the text says it gives little speed-up.
2. Increment: justified as a presentation problem, open as a substantive one. The status table says "new", but no table sets each
   result beside the closest existing theorem and says what that theorem does not give.
3. Practical benefit: justified, and not fixable by rewriting. On maize the privileged oracle itself is only 1.7 share points above
   calibrated shrinkage, so no factual-only rule could show a useful gain there.

## Proposed hierarchy
- Principal result: for any finite basis, which linear rules have a risk that factual second moments determine (Theorems 1 and 2),
  and the unknown-noise consequence (Proposition 1).
- Consequence: sharp risk interval and minimax rule for all other rules (one theorem each).
- Use: the held-out certificate, one short section.
- To the supplement: fibre reduction and solver, scalability detail, basis-union results, protocol history.
- Maize stays in the paper as a short, clearly stated negative result. Failed gates stay reported; they leave the abstract
  only where the matching claim is also dropped.

## Step 1: is the principal result new? (stop if not)
Search and read in full the closest work in statistical matching, multivariate random regression and reaction norms, asymmetric
cross-covariance models, bounds on counterfactual risk, and WorldKernel (arXiv 2606.10934). Output: a table with one row per result
and columns "closest theorem", "what it gives", "what is added here".

## Step 2: is there real data where it can matter? (before any rewriting)
Requirements: real measurements; the same unit observed under at least two actions, so the truth is available; at least two outcomes;
actions varied by design; an action-dependent response.
Test: the oracle linear rule against calibrated shrinkage on held-out units. Baseline must include matrix shrinkage, not only scalar.
Continue only if the oracle's gain is clearly larger than its fold-to-fold variation, and part of it can be reached from factual data.
Fix the numerical threshold and the list of data sets before looking at any result, and report every data set tried.

## Decision
- Both pass: rewrite around the principal result with the real-data study, then choose a journal.
- Step 1 passes, step 2 fails: a short theory paper, no claim of practical benefit; a venue that accepts this is needed.
- Step 1 fails: stop.

## Outcome of both steps (2026-12-24)
- Step 1: partial pass (`novelty/NOVELTY.md`). Theorem 2 and Proposition 1 were not found elsewhere; both are short. The rest has close prior work.
- Step 2: fail on all three data sets (`../headroom/RESULTS.md`).
