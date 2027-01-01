# Cube: bar not met, 2027-01-01
Main arm, 10 pairs, mean of the five tasks that depend on the start: 41.8 percent. Real rule on read positions: 76.7 (valid).
1. At least 60 percent of the real rule: 54.5 percent, **fails** (needed 46.0, got 41.8).
2. At least 30 points above goal image, goal set, mean change: best is 6.2, margin 35.6, holds.
Verdict of `PLAN.md`: closed. The bar is not moved.

| main arm | side | forward | mirror | under arm | half to arm | mean |
|---|---|---|---|---|---|---|
| 5 pairs | 19 | 49 | 18 | 2 | 7 | 18.9 |
| 10 pairs | 63 | 76 | 51 | 3 | 16 | 41.8 |
| 20 pairs | 100 | 92 | 91 | 8 | 24 | 63.1 |
| 40 pairs | 97 | 99 | 99 | 11 | 31 | 67.3 |
| real rule, read | 83 | 97 | 97 | 30 | 77 | 76.7 |

Seen afterwards, so not evidence for a claim
- The three tasks about the cube alone reach 91 to 100 with 20 pairs, a goal image 1 to 9. Both tasks that refer to the arm fail:
  one arm coordinate is read with an error of 9.8 cm, and its directions are not among the slowest.
- Fewer slow directions do better at 10 pairs (4: 52.0, 6: 49.6) and would have met the bar, but 10 was fixed beforehand.
- The slow directions matter: 10 main directions of the latent give 20.4 at 10 pairs and 30.0 at 20.
Limits: one draw of scenes, ideal search over real end images, no planning through the predictor, neighbouring frames made by small
random moves of the state instead of taken from video.
Any restart needs a new plan, fresh scenes, real video neighbours, closed-loop planning, and must report this miss.
