# Phantom outcomes: candidate theory direction (2026-12-31)

**Status: DROPPED on 2026-12-31 after the physics test (`RESULTS.md`). Kept as a record; nothing below was proved in full.**

## Idea
Real outcomes can jump (an object tips or stays). A network is continuous in the action. So between two actions on
either side of the jump it must predict outcomes that never happen. If one of them looks better than every real
outcome, a planner that searches hard enough picks it, however small the average prediction error is.

## Draft statements
Truth y = f(u), with a jump at B from y- to y+; progress g(y) scalar; cost |g(y) - g*|, g* strictly between g(y-) and g(y+).
1. **Lower bound (one-step, scalar progress).** If a continuous model is accurate on at least one action near each side
   of the jump, some action has predicted cost 0 (intermediate value theorem). If good models are accurate outside a strip of
   width h, exact minimisation picks an action in the strip and pays the cost at the jump instead of the best
   real cost. This excess does not depend on h, so it does not vanish as mean error goes to 0.
2. **Search budget.** N uniform candidates hit the bad part of the strip with probability about min(1, N h). The failure
   appears when N is of order 1/h: a better model needs a larger search to fail, but still fails.
3. **What avoids it.** If the model gives a distribution whose mass stays near real outcomes, its expected cost is an
   average of real costs, so it cannot be lower than the best of them. Averaging the predicted cost over small action changes
   of radius r much larger than h limits the strip's gain to a fraction of order h / r.
Open: vector outcomes (when does a path between modes pass near the goal?), several steps, rates, matching lower bounds.

## Check (`toy1d.py`, 3 seeds, N = 100 to 100000 training points, both sides of the jump bad, safe action far away)
Extra true cost of the chosen action, best possible = 0; range over all 12 runs:

| Model | 10 candidates | 100 | 1000 | 10000 |
|---|---|---|---|---|
| point prediction | .05 to .10 | .06 to .26 | .27 to .41 | .30 to .41 |
| two-component distribution, expected cost | .04 to .07 | .001 to .002 | at most .002 | at most .003 |
| point prediction, action-smoothed cost | .04 to .06 | .001 to .002 | 0 | 0 |

Mean squared error of the point model is about 1e-3 from 1000 points on and stops falling there (limited by training),
so this does not show the limit of zero error; that part rests on the argument.
The scene was built to show the effect. A first version, where the best action sat at the jump, showed almost no harm.

## Nearest work found
- arXiv 2301.11187 (Block, Simchowitz, Tedrake): prediction and simulation regret for piecewise affine systems; planning and
  control are left as an open question.
- arXiv 2512.08411 (Prismatic World Model): says smoothing over contact lets planners exploit false states; no theorem seen (summary only).
- arXiv 2605.15960: any imperfect model is exploitable (finite states, policy ordering); no continuity argument.
- arXiv 2611.09670: search against a wrong scorer, with tight bounds; kills the pure "how much search" direction.
- arXiv 2612.26987, 2605.26379, 2607.22430: identifiability of latent models; that area is crowded, avoided here.

## Main risks
1. Statement 1 is elementary; without the vector, multi-step and rate results it is not a journal paper.
2. The remedy is known practice (distributions, randomised smoothing), so the contribution must be the theory.
3. It may not matter in real latent planners. This must be tested before writing proofs.

## Added after the physics test
- A left/right split around a smooth round obstacle does not by itself create a jump; without friction the map stays continuous.
- arXiv 2611.29662 (Grounded in Contact) already reports that deterministic models average contact outcomes and that multimodal
  models plan better, including on a real robot. No theorem was seen in the pages read.
- arXiv 2406.15753: with finite states and actions, low reward error does imply low regret, so the argument here depends on
  continuous actions with jumps.
