# Headroom test: results (run once, after the code and plan were committed at 39f1182)

Share of the blind rule's loss removed, in percent; full output in `results.txt`.

| Data | best shrinkage | ZS | OR | Gate H: ZS - best (folds > 0) | Gate S: OR - ZS (folds > 0) |
|---|---|---|---|---|---|
| D1 maize, 4297 hybrids, 202 environments | 10.73 (matrix) | 10.73 | 10.82 | 0.00 (16/25), fail | 0.09 (25/25), fail |
| D2 gait, 51 people, 8 speeds | 42.51 (univariate) | 40.05 | 39.15 | -2.45 (3/25), fail | -0.90 (9/25), fail |
| D3 gait, 43 people, 6 speeds | 59.37 (univariate) | 58.50 | 57.57 | -0.87 (10/25), fail | -0.93 (5/25), fail |

Both gates fail on all three data sets, and in every secondary run (quadratic features on all three, D2 without four suspect trials).

## Reading
- D1 has thousands of units and complete pairs for fitting. The gain from the part that factual data cannot identify is 0.09 points; it is positive in
  every fold, so it is measured well and is negligible.
- D2 and D3 are too small to exclude a moderate effect (see the power note in the plan). They give no support either.
- Scope: these outcomes, these features (mean yield of the environment, walking speed) and linear rules. Other data could differ, but searching until
  one passes would not be evidence.

## Decision under the plan
No practical case. A real-data paper built on this method should not be written from these data.
Gait data: Fukuchi et al. 2018 (doi:10.7717/peerj.4640) and Le Goff (doi:10.17632/3dmymnb65h.1). Maize: Genomes to Fields.
