# Object tasks from 20 pairs, closed loop on the released cube model: all four rules hold, 2027-01-01
Plan: `PLAN2.md` with its amendment. 200 fresh scenes (40 per task), run once, 1400 closed-loop runs. Files in `final/`.
This is a restart after a miss (`RESULT.md`: 41.8 percent, 46.0 needed); the scope was narrowed to tasks about the object, 20 pairs.

Percent within 4 cm at the last of 50 steps / at any step:
| | forward 8 | left 10 | mirror | middle line | up 8 | mean |
|---|---|---|---|---|---|---|
| true picture of the end | 68 / 88 | 52 / 78 | 52 / 82 | 48 / 75 | 65 / 75 | 57.0 / 79.5 |
| **pairs** | 48 / 62 | 40 / 75 | 55 / 80 | 50 / 78 | 62 / 85 | **51.0 / 76.0** |
| fixed ridge, same coordinates | 22 / 55 | 40 / 70 | 40 / 75 | 45 / 70 | 68 / 95 | 43.0 / 73.0 |
| nearest change | 30 / 45 | 28 / 65 | 22 / 48 | 28 / 57 | 52 / 82 | 32.0 / 59.5 |
| mean change | 30 / 45 | 20 / 60 | 0 / 8 | 10 / 22 | 55 / 80 | 23.0 / 43.0 |
| pairs, main directions | 2 / 2 | 2 / 8 | 0 / 25 | 8 / 30 | 5 / 18 | 3.5 / 16.5 |
| one goal image | 0 / 15 | 2 / 2 | 2 / 18 | 8 / 32 | 0 / 10 | 2.5 / 15.5 |

1. Valid: 57.0 >= 45 and 79.5 >= 75. Holds. 2. 51.0 is 89 percent of the true picture (70 needed). Holds.
3. Above the best rival, nearest change: 19.0 [11.0, 27.0]. Holds. 4. Ideal search 75.0 against 51.0. Holds.
Secondary: at any step 16.5 [9.0, 24.0] above nearest change; above fixed ridge 8.0 [1.0, 15.0] at the last step, 3.0 [-4.0, 9.5] at any.

Ideal search by number of pairs (5, 10, 20, 40): pairs 38.5, 61.5, 75.0, 83.5; fixed ridge 38.5, 61.5, 70.5, 75.5;
nearest change 41.0, 56.0, 51.0, 66.0. With 5 pairs the method is not better than copying the nearest change.

What this does not show
- For the shifts (left, forward, up) the mean change is as good in ideal search; the gain is in tasks whose change depends on the start.
- Gripper already holds the cube, 5 to 16 cm, one model, one simulator, one draw of coordinates. 10 planner rounds, not the authors' 30.
- Push-T failed earlier and was not repeated with the commanded directions.
- No closed-loop arm with slow directions alone or commanded directions alone.
Novelty, from reading: slow directions of a frozen LeWM latent as a goal score are published (2611.40497, 2612.22322), a related projection
in 2610.26979; reading the action from the change of the latent is used in training (2612.07779, 2610.00727). Ours without retraining is a
small difference. Not found so far: start-dependent tasks given to a world model by before and after pictures. Still to read in full:
2612.24874, 2612.01651, 2610.02398, K-VIL 2209.03277, KCL 2610.19295, 2605.22123.
