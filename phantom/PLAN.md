# Physics test of phantom outcomes: plan, frozen before any run

**Question.** With real contact physics and goals not chosen to show the effect, does a planner on an accurate point-prediction
model often pick an action next to a jump and pay for it? If rarely, the theory has no practical weight and is dropped.

## Scenes (MuJoCo, deterministic, one open-loop action, outcome read after everything settles)
Context c = 2 numbers (object start position offset), action u = 3 numbers. Input to every model: (c, u).
1. **edge**: a box on a table is pushed towards the table edge by a kinematic pusher; u = lateral contact offset, push direction,
   push length. The box stays or falls to the floor. Outcome: final box centre (x, y, z).
2. **post**: a puck is launched on a flat floor with friction towards a fixed round post; u = launch direction, speed, lateral start
   offset. It passes left or right, or bounces back. Outcome: final puck (x, y).
3. **topple**: a tall box is pushed by a kinematic pusher; u = contact height, push length, push speed. It slides or tips over.
   Outcome: final box centre (x, z) and the height of its original top face centre.
Ranges are set once so that each side of the main jump has 20 to 80 percent of random actions. That is the only tuning
allowed, it uses outcome counts only, and it happens before any model is trained.

## Goals (not adversarial)
10 test contexts, 30 goals each, per scene, half and half:
- **reached**: the outcome of a hidden random action in that context (a perfect plan exists);
- **free**: uniform in the box between the 5th and 95th percentile of outcomes, per coordinate (may be unreachable,
  as when a goal lies beyond the planning horizon).
Cost: Euclidean distance between outcome and goal, each coordinate divided by its standard deviation over training data.

## Models (inputs and outputs standardised; same body: MLP, 3 hidden layers of 256, SiLU; Adam, cosine schedule, batch 512)
- **P** point prediction, squared error, 20000 steps. **P-long** the same, 80000 steps.
- **M** mixture of 5 diagonal Gaussians, likelihood, 20000 steps; cost = expected cost from 64 fixed samples.
- **P-smooth**: P with the cost averaged over 32 fixed random action changes, uniform within 5 percent of each action range.
Data: n = 1000, 10000, 50000 uniform random (c, u); 3 training seeds. P-long only at n = 50000.
Planner: best of N uniform candidates, N = 10, 100, 1000, 10000, the same candidates for all models. The chosen action is run in the simulator.

## Measures
- Best real cost: minimum over 4000 simulated random actions in the context and all actions chosen by any planner for that goal.
- Relative excess = (cost of chosen - best) / (median cost of random actions - best). **Harm** = relative excess above 0.25.
- **Near a jump**: among 16 simulated actions within 2 percent of each action range of the chosen one, two outcomes differ by more than
  1 standardised unit.

## Decision (n = 50000, N = 10000, mean over seeds; "P" means the better, less harmed, of P and P-long)
- **PASS** if in at least two scenes: harm of P is at least 15 percent, at least 10 points above M, at least half of the harmed
  picks are near a jump, and harm at N = 10000 is not below harm at N = 100.
- **KILL** if in at least two scenes harm of P is below 5 percent, or is within 3 points of M.
- Otherwise: weak, reported as such, and dropped unless one goal type alone meets the PASS numbers in two scenes; that would only
  justify a second test with new scenes.
- Invalid scene: M has harm above 30 percent at the same setting (the scene is too hard to separate causes).

## Limits known in advance
Low-dimensional state input, one-shot plans without replanning, small networks. A PASS allows writing proofs and a test on a latent
world model; it is not evidence about large models.

## Amendment 1 (2026-12-31, before any model was trained at the planned setting)
Checks of the simulator alone, without any trained planner's result, showed that two scenes could not test the question.
- **edge, replaced.** The box tumbled on the floor and its rest position was close to chaotic: moving the action by 0.1 percent
  of its range moved 12 percent of outcomes by more than 1 std, and moving the *true* best action by 0.5 percent already gave about
  48 percent harm. Now the box is launched along the table (u = direction, speed, lateral start; c = friction, start offset),
  can pitch but not roll or yaw, and the outcome is where it stops or where it **first touches the floor**. No pusher.
- **post, replaced by ridge.** With exact contact shapes the map from launch to final position of a puck hitting a round post is
  continuous, so there is no jump; the jumps seen came from the collision routine. New scene **ridge**: a ball is launched up a
  smooth ridge on a floor with friction; it rolls back, stops on top, or passes. Same u; c = friction, start offset. This is a
  change of scene and not only of ranges, made because the first one lacks the mechanism under test.
- **topple** is unchanged. Its context is start offset and friction. The pusher sinks up to about 3 cm into the box, so read
  the scene as a simulator with a jump and not as an accurate pushing model.
- Added check (`check_scenes.py`, outputs in `results_phys/check_*.txt`): the true best action moved by 0.5 percent of range must
  give at most 10 percent harm. Observed: edge 2.7, ridge 4.0, topple 2.0 percent. Share of random actions near a jump: 1.5, 2.0,
  11.5 percent, which is the base rate for the "near a jump" condition.
- Results are tied to the MuJoCo version and scene file by a fingerprint. Fewer than two valid scenes means no verdict.
- 500-step timing runs were made on the old scenes; their harm values were not looked at. Models, goals, measures, thresholds
  and the decision rule are unchanged.
