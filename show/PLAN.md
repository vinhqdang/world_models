# Show a few before and after pairs, let the world model work out the task (frozen 2027-01-01, before any test seed)

## Problem
Latent world models are told what to do by one image of the finished scene, or by a set of them (arXiv 2612.01869).
That cannot say "move it 30 cm to the right", "swap these two", "do not touch that one": the right end depends on the
start. Here a task is given by n pairs of images (before, after) from different scenes, no actions, no labels, no text.

## Idea
If position can be read linearly from the latent, all those tasks are linear relations between z_before and z_after.
Relations that hold in every example have small spread compared with ordinary play. Cost = spread-weighted distance to
the relation (closed form). Forms: on z_after (goal set), on z_after - z_before (change set), their sum, on both freely.
The form is chosen by leave-one-out: fit on n-1 pairs, rank the left-out true end among other ends of its scene.
Directions of the latent that never change in play are removed first (share of variance below 1 percent of the largest).

## What is known so far (development seed 901 only, `dev/`)
Ideal search over real end images, 10 pairs, latent size 6: picked form 100 / 100 / 98 / 83 / 52 percent on absolute,
shift, A by B, keep B, swap; goal set 100 / 9 / 98 / 13 / 1. Size 16 without removing dead directions 79 / 31 / 61 / 44 / 26.
First encoders failed (random background: stored only the background; no output normalisation: lost directions).

## Test
World of `pixels.py` (fixed background), latent size 16, closed loop: CEM through the learned predictor, at most 12 steps
of size 0.25, replanned every step, 50 new scenes per task, n = 10 (also 5 and 20, reported only). Seeds 1 to 5.
Tasks: absolute, shift, A by B, keep B, swap, and two never looked at: mirror (A ends at minus its start), between (A ends
midway between the ends of the agent and B). Success: every asked coordinate within 0.2.
Rivals, all in the same latent after the same removal and with the same planner: one goal image, goal set, mean change,
change set, ridge (penalty by leave-one-out, with and without residual precision), nearest example (its change, its end),
small network z_before -> z_after (early stopping). Ceiling: cost on positions read from the latent with labels.
Control: same method with PCA of the images instead of the learned latent (ideal search over real end images for both).

## Rule (means over seeds, n = 10)
1. Valid: the ceiling reaches 85 percent on every task.
2. Picked form at least 60 percent on at least 5 of 7 tasks, and at least 70 on average.
3. Average over the 7 tasks at least 20 points above the best rival.
4. Control at least 15 points below the learned latent on average.
1 fails: invalid, repair on development seeds 901 and above. Any other fails: dropped. All hold: standard benchmark
(Push-T, cube) with released checkpoints, full reading of the nearest work (2612.01869, K-VIL 2209.03277, 2610.19295,
2605.22123), and theory: number of pairs needed, and error when the latent is only nearly linear.

## Amendment before any test seed (2027-01-01)
The ceiling of rule 1 was coded as the proposed method itself applied to true positions, so it failed wherever the method
fails (development seeds 901 / 902: swap and mirror near 60) and said nothing about the planner. Rule 1 now uses the real
rule of each task, with positions read from the latent. The first version stays in the tables as "ceiling". The method,
the rivals, the planner and rules 2 to 4 are unchanged. Development result before the change, n = 10, mean of two seeds:
proposed 88.1, best rival (ridge) 55.6, control gap 66.0.
