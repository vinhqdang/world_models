# Result, 2026-12-31: dropped

Criterion 4 of `PLAN.md` fails in both shapes, and all four were required, so the direction is dropped.
Median error over 15 worlds per shape (0 exact, 3.0 the cap). All 210 runs are in `results.csv`.

| arm | linear, in range | friction, in range | linear, out of range | friction, out of range |
|---|---|---|---|---|
| base | 1.849 | 2.090 | 2.996 | 2.996 |
| wind_all (true wind given) | 0.023 | 0.143 | 0.095 | 0.524 |
| wind_hist (true past wind given) | 1.362 | 1.250 | 2.996 | 2.996 |
| lin26 | 0.924 | 1.068 | 0.932 | 0.303 |
| rnd_mix (12 random carts mixed in) | 1.673 | 2.022 | 2.996 | 2.996 |
| rnd_ft (base, then the 12 random carts) | 0.489 | 0.428 | 2.996 | 2.996 |
| rnd_only (the 12 random carts alone) | **0.053** | **0.198** | 0.209 | 0.397 |

| criterion | linear | friction |
|---|---|---|
| 1. base at least 1.0 | met | met |
| 2. wind_all at most 0.35 | met | met |
| 3. the log holds the answer | not run | not run |
| 4. best random-cart arm at least 0.5 | **fails, 0.053** | **fails, 0.198** |

The published failure is real and is caused by the hidden wind. But the same small network trained only on 12 carts
pushed at random (5 percent of the carts, 280 steps each) gets the effect right; its worst world is 0.29. Mixing the
same 12 carts into the confounded log barely helps, so what matters is to keep them apart from the log.

## What was not run, and changes to the code during the run
- long, jepa, latent7 and the three state-space arms were not run on the test worlds, because criterion 4 already
  decides. On one debugging world (seed 901, strength 1) the joint state-space model reached 0.046 (linear) and 0.052
  (friction) from the log alone, against 0.948 and 1.085 for the best simple fix. One world, not a result.
- `decide.py` needs all 13 arms and was therefore not used; the medians above are applied to the rule by hand.
- A first launch crashed before any fit (wrong interpreter). No numbers came from it.
- wind_all lacked the past wind that the plan asks for. Fixed before the first test run.
- rnd_ft started from the mixed data, not from base as planned. Found in review, fixed, and all 30 runs redone. The
  first partial numbers had been seen by then; the decision rests on rnd_only, which was not changed.
- Only one amount of random data was tried (12 carts).
