# Result of PLAN_FEW, 2026-12-31: dropped

Median error over 15 new worlds per shape (seeds 301 to 305), plain least squares on the n random carts alone:

| n | linear | friction |
|---|---|---|
| 1 | 0.267 | 0.254 |
| 2 | **0.158** | **0.251** |
| 3 | 0.109 | 0.251 |
| 6 | 0.052 | 0.226 |

The rule needs the best simple arm at n = 2 to be at least 0.5 in both shapes. The best arm can only be lower than the
values above, so the network arms were not run on the test worlds. One random cart (280 steps) is already enough; a
joint use of log and experiment has almost nothing left to add here. Refitting only the push coefficient on the random
carts (linres) stays at 0.63 to 1.41, because the other coefficients of the log are biased too.
Also: learning from observational and interventional data together was already proposed in arXiv 2106.14421.
Numbers in `few_linear.csv`, script `few_linear.py`; `few.py` holds the arms that were not needed.
