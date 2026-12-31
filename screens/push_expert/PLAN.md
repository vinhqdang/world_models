# Kill test: learning action consequences from FIXED expert data (Meta-World push-v3, state input)
Frozen before any result. Simulation screen only, not paper evidence.

## Question
Expert-only data make a state world model fail on shifted goals; noisy re-collected data fix it (A2-JEPA,
State WM on Push 42.2 -> 95.4). How much of that gap can be recovered with NO new data, and is it more
than existing simple tricks recover?

## State, blocks
s = [hand xyz (obs 0:3), gripper opening (obs 3), puck xyz (obs 4:7)] (7-d). Block = 5 env steps.
Model input: s_t, s_t - s_{t-1block}, flattened executed (clipped) action block 5x4. Output: s_{t+1}-s_t.
At the first block of an episode, previous difference = 0. In evaluation the true previous block is used.
Store obs at EVERY env step; training windows start at any step t>=5 (or t=0 with zero history).

## Data (3000 episodes x 100 steps each; train tasks random_vec sampled by own RNG)
- EXPERT: SawyerPushV3Policy, action clipped to [-1,1].
- NOISY (ceiling): same initial states/goals, action = clip(policy + N(0,(1.5*expert_std_per_coordinate)^2)),
  executed action recorded.
Training, dev-evaluation and final-evaluation use disjoint RNG streams for (puck start, goal).

## Evaluation goals (3 splits; budget 50 env steps; success = at some step hand within 5 cm AND puck within 3 cm)
Start state is reached by resetting the env and running the noiseless expert for t0 steps.
- BASE: goal = expert state 25 steps later; keep if puck moves >= 5 cm.
- EFFECTOR: goal = endpoint of 25 steps of a scripted controller (gripper open, rise if within 4 cm of puck,
  then P-control to a random hand target in the expert hand range); t0 uniform in {0,5,..,60};
  keep if hand moves >= 8 cm and puck < 1 cm.
- REVERSE: t0 = a step where puck already moved >= 5 cm; goal = endpoint of 25 steps of the expert policy whose
  target is replaced by puck_now - U(6,12)cm * (unit direction of expert puck displacement);
  keep if puck moves >= 5 cm with cosine to expert displacement <= -0.7.
Goals therefore are reachable by construction. SHIFTED = mean(EFFECTOR, REVERSE).
Dev: 100 pairs/split. Final: 300 pairs/split, 5 training seeds. Final pairs never touched during development.

## Planner (same for all arms)
CEM, 300 candidates, 30 iterations, 30 elites, horizon 5 blocks, execute all 5 blocks then replan (2 plans).
Initial mean 0, std 1 for all action coordinates; candidates clipped to [-1,1].
Cost = |hand-goal_hand|^2 + 4*|puck-goal_puck|^2 at terminal block + 0.1 * the same averaged over all blocks.

## Networks
Ensemble of 5 MLPs, 3 hidden layers x 256, SiLU, inputs/targets standardised by training data, AdamW 1e-3
cosine, wd 1e-4, batch 1024, 20k updates; rollout uses ensemble mean. Same for ALL arms.

## Arms
A  EXPERT, absolute state (baseline)
B  EXPERT, relative: replace absolute positions in the input by puck-hand (keep hand z, puck z)
C  B + mirror augmentation: x-mirror, y-mirror, both (gripper is symmetric under these up to small error)
D  B + local recombination: for transitions where hand-puck distance > 6 cm at both ends and puck still,
   replace the relative puck position with that of another far transition (puck stays still)
E  B + pessimism: cost + lambda * ensemble disagreement (sum over blocks)
F  proposed = B + C + D + identifiability-aware planning: penalise lambda * max(0, d2 - c) where d2 is the
   Mahalanobis distance of the candidate block from a learned conditional Gaussian p(block | relative state)
   (fitted on the augmented data), c = 95% quantile on that data; PLUS disagreement term of E.
X  NOISY, absolute;  Y  NOISY, relative    (ceiling = max(X,Y) on SHIFTED)
R  random actions
lambda for E and F chosen on dev pairs from {0, .003, .01, .03, .1, .3, 1} by mean of three splits; seed 100.

## Sanity gates (else result is INVALID, no verdict)
S1 ceiling SHIFTED >= 70%.  S2 ceiling - A >= 20 points.  S3 ceiling BASE >= 70%.
S4 replaying each goal's reference controller succeeds >= 99%.

## Decision (final pairs; paired bootstrap over pairs and seeds, 95% CI reported; point estimate decides)
rec(z) = (z - A)/(ceiling - A) on SHIFTED.
DROP if rec(F) < 1/3.
DROP if max(rec(B),rec(C),rec(D),rec(E)) >= 0.80   (known simple tricks already close it).
DROP if F - max(B,C,D,E) < 10 points              (nothing beyond known tricks).
DROP if F BASE is more than 5 points below A BASE.
Otherwise PASS to the next stage (second task, then pixels).
Only added relative to what was told to the user: the 10-point and BASE conditions and arms C-E as known tricks.
