# Re-measuring a published failure: logged actions that follow something hidden

Written 2026-12-31, before any run on the test worlds. Thresholds below are frozen.

## The failure
arXiv 2611.22537 (code: github.com/karthik-iyer-au/retail-world-models, branch `paper3`, commit e645912).
Carts are pushed by an operator who pushes harder into a wind the model never sees. World models forecast the log
well and get the effect of a push wrong, often in sign. From the authors' released run records (900 fits), median
error over their five plans, where 0 is exact and 3.0 is the cap (a wrong sign counts as the cap):

| operator strength | linear push | static friction |
|---|---|---|
| 0 (pushes ignore the wind) | 0.06 | 0.26 |
| 0.5 / 1 / 1.5 | 2.27 / 2.45 / 2.41 | 2.40 / 2.42 / 2.52 |

Latent-prediction pretraining and latent consistency losses do not help (2.33 to 2.66). The authors' repair uses the
measured velocity and a known direction of effect, and still leaves 0.56 to 1.19.

Not tested by the authors: whether the log itself holds enough to recover the effect, whether longer training or a
plain state-space model is enough, and, for the carts, whether a few randomised carts are enough.

## Nearest work read
2611.31431 (CaLA) infers a fixed player trait and adjusts one decision; it leaves time-varying treatment open.
2612.12016 shows that one-step kernels do not identify the effect without assumptions. Here the hidden driver is
persistent and the operator is noisy, so a sequence model with those assumptions may identify it.

## Set-up
The authors' simulator is imported from a separate checkout (non-commercial licence, not copied here). Both push
shapes, strengths 0.5, 1, 1.5, seeds 201 to 205 (not used by the authors): 30 worlds, 15 per shape. Seeds 901 and up
are for debugging only. Seed 101 is used to check that the authors' records are reproduced.

**Primary score.** The authors' error, averaged over the three plans inside the logged range of pushes
(`steady_30`, `light_15`, `no_push`). The other two (`push_80`, `push_100`) are outside the range and mix in
extrapolation; reported, not used in the rule.

## Arms
| arm | what it is | role |
|---|---|---|
| base | authors' `wm_d32_s2000_h26` | reproduction |
| long | width 64, 8000 steps | simple fix |
| jepa, latent7 | authors' versions | simple fix |
| lin26 | linear regression, 26 lags of movement and push | simple fix |
| ssm_exo | state-space model with a persistent hidden force, fitted to movements given pushes | simple fix |
| ssm_joint | same model, but pushes are also explained by the hidden force (correct policy family) | same-information reference |
| ssm_crude | same, with a wrong (plain Gaussian, linear) policy for push size | sensitivity |
| wind_hist | base plus the true past wind | diagnostic: perfect inference from the past |
| wind_all | base plus the true wind, past and during the rollout | diagnostic: hidden driver removed |
| rnd_mix | base trained with 12 of 240 carts (5%) pushed at random | little extra data |
| rnd_ft | base, then 500 steps on the 12 random carts only | little extra data |
| rnd_only | base trained on the 12 random carts only | little extra data |

All arms are scored on the original confounded carts. The state-space models use a free piecewise-linear push curve
(no sign constraint) and both linear and quadratic drag, for both shapes.

## Rule (medians over the 15 worlds, each shape separately; all four needed in both shapes)
1. The failure is there: base at least 1.0.
2. The hidden driver causes it: wind_all at most 0.35.
3. The log holds the answer and simple fixes miss it: ssm_joint at most half of the best of
   {long, jepa, latent7, lin26, ssm_exo}.
4. A little data is not enough: the best of the three rnd arms is at least 0.5 and at least 1.5 times ssm_joint.

If any fails, the direction is dropped and the reason logged. If all hold, the next step is a method that does not need
the known equations. wind_hist and ssm_crude do not enter the rule.
