# Step 1 kill test: does joint training suppress price-change information?

**Verdict: KILL**, by the rule fixed in `PLAN.md` before training. The effect exists and is repeatable, but it is too small.

The claim tested comes from arXiv 2612.41421: training the encoder jointly with a next-window predictor suppresses
price-change information in favour of persistent features. The paper gives no numbers for it.

## Main numbers

Mean rank IC of a ridge probe on the encoder output, 3 seeds, test months 2019-12 and 2020-01.

| encoder | price change in the window | log spread, residual | log realised vol, residual |
|---|---|---|---|
| raw input (ceiling) | 0.984 | 0.801 | 0.571 |
| R: untrained | 0.912 | 0.660 | 0.481 |
| A: LeJEPA, then frozen | 0.972 | 0.647 | 0.482 |
| B: LeJEPA + next-window loss | 0.888 | 0.823 | 0.647 |
| C: next-window loss + SIGReg | 0.887 | 0.809 | 0.635 |

"Residual" removes what the information token alone predicts (`PLAN.md`, Amendment 1). The raw-input row is a linear probe,
so a trained encoder can exceed it.

| relative drop in price-change IC against A | B | C |
|---|---|---|
| block 1 (97.5% interval) | 8.6% [7.6, 10.0] | 8.7% [8.0, 9.7] |
| per seed | 7.7, 8.2, 9.9% | 8.3, 8.2, 9.6% |
| block 2 (2020-09) | 10.2% | 10.5% |

PASS needed a drop of at least 20%. A drop below 10% for both arms is KILL. All validity gates passed.

## Reading

- The direction agrees with the paper: joint training raises spread and volatility scores and lowers the price-change score,
  slightly below the untrained encoder (0.888 and 0.887 against 0.912).
- The size does not support a paper about fixing it: a linear probe still reads the price change at an IC of 0.89.
- Post hoc, not part of the rule: rank IC near 1 compresses differences. In terms of 1 - IC^2 the unexplained part goes from
  about 0.06 (A) to about 0.21 (B, C). This does not change the verdict.

## Limits

- One small encoder (2.68M parameters), one SIGReg weight (0.01), 3,000 steps, four training months. The paper's encoder and
  joint setup are different and mostly not described, so this is "not reproduced at a useful size here", not a refutation.
- The probe measures price change inside the encoded window. Future returns could not be tested with 18 public months.
- Seed 0 ran on one Colab T4 and seeds 1 and 2 on another, after a disconnect destroyed the first copy of seed 1.
  Its scores were not seen before the rerun.

Data: `fin-ai-lab/Market-1T-1Hz-2019H2-2020-daystore` (not included). SIGReg and the reference warp are ported from
`fin-ai-lab/tfwm` (MIT, `LICENSE_TFWM.txt`).
