# Tasks from before and after pairs on the released Push-T model: stopped, 2027-01-01

Model: LeWM checkpoint quentinll/lewm-pusht, frozen. Images rendered at chosen states. Ideal search over 3000 random real end
images plus 30 correct ones, 30 new scenes, 3 sets of examples, so this is an upper bound: no planning through the predictor.
Success = 20 px and, where asked, 20 degrees. Mean over shift, turn, mirror, to agent, shift with any angle (one fixed pose
works for every arm, even a goal image, and is left out).

| coordinates | 10 pairs | 20 pairs | 40 pairs |
|---|---|---|---|
| one goal image | 1 | 1 | 1 |
| 10 main directions of the latent | 5 | 6 | 11 |
| 10 slowest linear directions, no labels (`slow_tasks.py`) | 6 | 17 | 22 |
| same, graded floor c = 1 (`which_limit.py`) | 14 | 18 | 25 |
| 6 coordinates read with labels, fitted floor | 29 | 49 | 55 |
| 12 directions learned from 150 earlier tasks (`taught.py`) | 28.2 | 36.9 | 39.6 |
| real rule on positions read from the latent | 59 | 59 | 59 |

Readings
1. The inference is not the limit, the coordinates are. Positions are linear in the latent (block 12 px), but the latent
   spreads 5 degrees of freedom over about 80 directions, and examples are spent on the useless ones.
2. The slowest linear directions between neighbouring frames find the block place without labels (R2 0.96 with 16 of 192).
   Networks trained to be smooth and Gaussian were no better (mean R2 0.88 at best against 0.85).
3. Earlier tasks replace labels at 10 pairs, but need about 150 of them (50 tasks: 20.9, 20 tasks: 3.6).

Decision. The bar written in `taught.py` before its first run was a mean of 30 with 10 pairs. The best arm reached 28.2, and it is
the better of two sizes scored on the same test bank. Not met, so stopped; the bar is not moved. The neighbouring frames were made
by small random moves of the state, not taken from video, which favours the slow directions.
Would reopen it: a world model trained with a small latent, where version 1 in `show/` worked (94 to 96).

## Later the same day
- Linear independent components inside the slow directions (`independent.py`), no labels: mean readout R2 0.26 to 0.59, below the
  slow directions themselves. Many flat directions are waves of the place, flatter than the place itself, and get picked first.
- The reopening condition was tested: 64 x 64 images, latent 8, 16 or 32 from the start (`small_data.py`, `small_model.py`).
  Bar written in the code before any result: main setting latent 16, gauss 1, mean of at least 30 with 10 pairs.

| latent, gauss | readout R2 agent / block place / angle | live directions | 10 pairs | 40 pairs | real rule |
|---|---|---|---|---|---|
| 16, 1 (main) | 0.00 / 0.90 / 0.04 | 8 | 7.1 | 6.0 | 9.3 |
| 16, 0.1 | 0.00 / 0.89 / 0.04 | 2 | 6.7 | 8.2 | 11.3 |
| 8, 1 | 0.00 / 0.88 / 0.02 | 8 | 4.0 | 8.7 | 7.3 |
| 32, 1 | 0.02 / 0.90 / 0.05 | 8 | 6.0 | 7.6 | 11.3 |

7.1 against a bar of 30: closed. The models lose the agent, the one thing the action moves, and spend every live direction on the
place of the block, which stands still in 86 percent of the steps and is therefore the easiest thing to predict. The images were
checked: the agent is found within half a pixel of its place, and actions match its moves exactly. Limits: one seed, small
convolutional network, 4000 steps, 15,000 play sequences of 3 frames; even the real rule reaches only 7 to 11 here, so this
shows that small models trained this way are too poor, not that no small latent could work.

Overall: tasks from pairs work in the toy world, where every object moves at every step, and not on Push-T.
