# Joining two finished latent world models without pooling their data

Written 2026-12-31, before any run. Thresholds are frozen.

## Question
Two sites each trained a latent world model from images on their own part of the world. The data cannot be shared and
training is over. Can the two models be joined, using only a small set of unlabelled frames that both can encode, so
that a planner reaches goals that need both? Each latent space has its own arbitrary coordinates, so the models cannot
be averaged or switched between as they are. The idea tested: treat each latent space as a chart, fit the map between
charts on the shared frames, and let rollouts and goal distances pass from one chart to the other.

## World
Point in the unit square, seen as a 32 x 32 RGB image: a blob on a fixed textured background. Action in [-1, 1]^2,
x' = clip(x + 0.06 R(angle(x)) a + 0.01 noise), with angle(x) = 1.5 sin(2 pi x1), so what an action does depends on the
place. Site A sees only x1 < 0.6, site B only x1 > 0.4 (logged random walks, reset when they leave).
**Shared frames:** 200 images with x1 in [0.4, 0.6], no actions, no positions.

## Model
Small conv encoder, latent size 16, residual MLP predictor, trained on 4-step latent prediction with a Gaussianity
penalty on random projections (as in LeJEPA / LeWM), 20,000 transitions per site, same budget for all. Planner: CEM,
replanning every step, up to 40 steps, squared latent distance to the encoded goal image summed over the plan.

## Tasks
Per seed 50 starts and goals for each kind: inside A, inside B, crossing (start x1 < 0.25, goal x1 > 0.75, and the reverse,
25 each). Success: within 0.07 of the goal at some step. Five seeds, new networks, data and tasks each.

## Arms
| arm | what it is | role |
|---|---|---|
| pooled | trained on both data sets (same number of gradient steps in total as A plus B) | upper reference |
| A, B | one model alone | naive |
| avg | weight average of A and B, B trained from the same initial weights | naive |
| seq | A, then training continued on B's data | naive |
| gate | switches model by typicality, latents not aligned | naive |
| distill | A fine-tuned to match, on the shared frames, B's latents mapped to A, plus B's one-step predictions | simple merge |
| chart_orth, chart_affine, chart_mlp | the idea, with an orthogonal, affine or small-network map between charts | tested |

The gate uses, for each latent, the distance to that model's own training latents (mean and covariance, stored with the
model); nothing else from the private data is kept. Positions are used only for scoring.

## Rule (mean success on crossing tasks over the five seeds)
1. The task is learnable: pooled at least 80 percent.
2. There is a problem: the best naive arm at most 50 percent.
3. It can be done: the best chart arm within 15 points of pooled.
4. No large harm inside: that chart arm within 10 points of pooled inside A and inside B.

All four: go on to a harder world (pixels from a standard benchmark) and theory. If 1 fails, the test is invalid and may
be repaired on development seeds (900 and up). If 2, 3 or 4 fails, dropped.
