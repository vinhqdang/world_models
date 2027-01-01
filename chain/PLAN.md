# Changes of physics follow each other, they do not add up (kill test, frozen 2027-01-01 before any code)

## Question
A model f0 of normal physics has been fine-tuned once per single change (fA on change A, fB on change B). Now both
changes hold at once and no data of that world exists. Nearest work (What-If Weights, arXiv 2612.08607) adds weight
differences; on its hand benchmark this reaches 47.5 percent against 77.3 for a model built on the combined change.

## Idea
Command -> actuator -> outside force -> contact law -> motion. For a change U that comes earlier in this chain than D:
1. equivalent command: a' such that f0(x, a') = fU(x, a), from a network g0(x, x') -> a trained on normal data;
2. prediction: fD(x, a').
If U acts through the command channel, fU(x, a) = f0(x, h(x, a)), and f0(x, .) is one to one, this is exact for every
D downstream of U, however nonlinear. Adding changes is exact only if D's effect does not depend on the command.

## World
2D puck, state (position, velocity), dt 0.05, mass 1, drag 0.5, force 3 * command, command in [-1, 1]^2, box [-2, 2]^2.
Changes: gain (rotation 35 degrees, factor 0.7), dead (actuator dead zone 0.35 per axis), wind (smooth position-
dependent force, at most 0.4 of the command range), stick (Coulomb friction 1.0 on the NET force, puck stays still if
the net force is below the limit).
Interacting pairs: wind then stick; gain then stick; dead then stick. Sanity pair, where adding is right: gain then wind.
The order is a property of the simulator (actuator first, then outside force, then friction).

## Arms (MLPs on the state, same size)
No joint data: f0, fU, fD, add_pred (f0 + differences of predictions), add_weights (f0 + differences of weights),
chain (right order), chain_rev (wrong order).
With 200 joint transitions: ft (best of fine-tuning f0, fU, fD, add_weights, chosen on a held-out fifth), dials (weight
differences with two scales fitted on the 200), chain_sel (order, or adding, chosen on the 200).
Ceiling: joint (trained on as much joint data as each single change had).

## Measure
30-step open-loop position error on 200 new joint-world trajectories, divided by that of f0. Seeds 1 to 5; development
on 901 and above only.

## Rule (medians over seeds)
1. Valid: in each interacting pair joint <= 0.25.
2. chain <= 0.5 times the best other arm without joint data in at least 2 of the 3 interacting pairs, never worse than it
   in the third.
3. chain is no worse than ft and dials in at least 2 of the 3 interacting pairs (a few seconds of joint data must not
   already solve it).
4. chain_sel picks the right order in at least 80 percent of the 15 interacting cases.
1 fails: invalid, repair on development seeds. 2, 3 or 4 fails: dropped. All hold: same test from images with a small
joint-embedding model and planning, then theory (error of adding = second difference of fD in command and change).
