# Two-room world, closed loop on fresh scenes: result (2027-01-01)

Run as frozen in `PLAN.md`: seeds 21 (examples) and 22 (starts), 40 starts per task, 5 tasks, 20 pairs, 11 arms, 2200 runs.
The run was stopped once by the two-hour limit of the machine and resumed from the saved runs (every run is seeded). Files: `final/`.

| arm | at the last step | at any step |
|---|---|---|
| labelled place (uses true positions) | 77.0 | 94.5 |
| slow only | 70.5 | 86.0 |
| true picture (the goal image itself, full latent) | 69.5 | 70.0 |
| commanded | 69.5 | 92.0 |
| commanded + 4 slow | 68.0 | 85.5 |
| **chosen** (the method) | **65.5** | **87.5** |
| nearest change | 52.0 | 68.5 |
| nearest change, slow only | 49.0 | 73.0 |
| mean change | 28.5 | 44.0 |
| full latent, pairs | 28.5 | 46.5 |
| one goal image | 5.5 | 18.5 |

## The frozen rules

1. **Valid (true picture end >= 45 and ever >= 75): NO.** End 69.5, ever 70.0. The bar on "ever" is missed by 5 points.
   By the plan the run therefore does not count as a valid repeat. The numbers below are reported as measured, not as a pass.
2. Chosen >= 70 percent of the true picture: yes (94 percent), but see rule 1.
3. Chosen beats each copying rival by >= 10 with the interval above 0: yes.
   Nearest change 13.5 [5.5, 21.5]; nearest change in slow directions 16.5 [8.0, 25.5]; mean change 37.0 [29.5, 44.0].
4. Chosen beats the fit in the full latent by >= 5: yes, 37.0 [27.5, 46.5].

## What it says, and what it does not

- Fitting a map from the pairs beats copying a change, and the full latent fails, as on the cube. Both margins are clear here.
- The choice of coordinates does not matter in this world: chosen 65.5, commanded 69.5, commanded + 4 slow 68.0, slow only 70.5,
  all within each other's intervals. The cube result "both kinds are needed" does not repeat here. One moving dot is the easy case.
- The per-task choice of slow coordinates ("chosen") gives nothing over its parts. It is not supported by this run.
- The goal image in the full latent is a weak reference here: it is reached in 70 percent, and on three tasks in 40 to 58 percent
  (mirror 40, halfway to the door 50, to the middle row 58), while costs in a few coordinates reach the place in 86 to 92 percent.
  So the reference that rule 1 leans on is itself limited by the full-latent cost, which others have already reported
  (costs in slow or predictable directions plan better: arXiv 2611.40497, 2610.26979). This is not our finding.
- Reaching and staying differ again: chosen is at the place at some step in 87.5 percent and at the last step in 65.5.
  The goal image does not show this gap here (70.0 against 69.5).
- Labelled place is above everything, so the ceiling from knowing the true position is not reached.

## Afterwards: can the fitted cost say "stop"? No (development scenes, 2027-01-01)

Idea: the cost from the pairs is in units of its own leave-one-out error, so a bar on it could end the episode at the place.
`stop.py` logged cost and true distance at each of the 50 steps (seeds 11, 12; 100 runs per arm); a zero command holds the dot, so any
stopping bar is read off the log exactly (`stop_read.py`, `stop_dev.txt`).
- No bar helps. Commanded: 70.0 at the last step, best bar 69.0. Commanded + 4 slow: 66.0, best 69.0.
- Even stopping at the step of lowest cost, which no rule can know in advance, gives 72.0 and 69.0, against 89.0 and 85.0 "at any step".
- So "at any step" mostly counts passing through the circle. Where the cost is lowest is not inside the circle in about 30 percent of runs:
  the loss is in where the fitted target lies and how the model reads the place, not in a missing stop. The earlier reading
  "it arrives and then leaves, an execution fault" was wrong for this world and is withdrawn.

## A new plan after every block makes it worse (development scenes, 2027-01-01)

Same scenes, `KEEP=1 stop.py`: plan 5 blocks, execute 1, plan again (10 plans instead of 2). The machine stopped the run at its two-hour limit with
87 of 100 starts per arm done; the difference is large enough that it was not resumed (`replan_dev.txt`).
At the last step: commanded 36.8 (was 70.0), commanded + 4 slow 32.2 (was 66.0), true picture 34.5 (was 75.0).
The cost looks only at the end of the 25-step plan, so the first block of each new plan is free to wander. Executing plans in full, as the authors do, stays.
