# Dropped on development worlds, 2027-01-01

The five test seeds were never run. Two naive rivals were added in review, before any test seed. One of them, `relay`,
breaks clause 2 of the plan (best naive arm at most 50 percent) on both development seeds.

Success on crossing tasks, percent, seeds 901 / 902, 50 tasks each:

| arm | plan's field (amplitude 1.5) | stronger field (2.5) |
|---|---|---|
| pooled data | 80 / 70 | 66 / 80 |
| chart_orth, the idea | 94 / 76 | 38 / 26 |
| relay: go to a shared frame with one model, hand over to the other, no map | 72 / 80 | 70 / 70 |
| goal_model: the model of the goal's region for everything | 60 / 58 | 4 / 4 |
| A alone | 36 / 36 | not run |

The shared frames already work as a hand-over point, so no map between the latent spaces is needed when the two
models know different places. The map also fails once the wrong model steers clearly wrong. Affine and network maps did
worse on crossing (62 / 32 and 6 / 2) although they fit the shared frames better.
Two seeds only, so the sizes are rough; the relay result is far enough from 50 to decide.
Not tested: models whose knowledge is needed at the same moment (for example different objects), where a relay cannot work.
