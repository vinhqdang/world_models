# Kill test for P2: result

Rules: PLAN_kill_p2.md, fixed before the measurements. 418 test pairs, 210 episodes not used before.
**Verdict: dropped.** F3 with the near-contact set doubled recovers r = 0.650 [0.547, 0.746]; the threshold was 0.55.

| Network | Share keeping at least half the true contrast [95%] | Recovered share r [95%] | Order right | Ordinary 5-step error, mean px |
|---|---|---|---|---|
| M (official model) | 0.388 [0.336, 0.443] | - | 0.909 | 8.56 |
| F1 (small network from scratch) | 0.141 [0.110, 0.178] | -0.507 [-0.707, -0.360] | 0.919 | 13.84 |
| F2 (fine-tune, recorded data only) | 0.416 [0.361, 0.478] | 0.059 [-0.039, 0.145] | 0.911 | 7.53 |
| F3 (fine-tune + near-contact data) | 0.600 [0.539, 0.660] | 0.438 [0.314, 0.546] | 0.945 | 7.56 |
| F3q (F3, a quarter of the episodes) | 0.565 [0.507, 0.619] | 0.365 [0.263, 0.467] | 0.938 | 8.93 |
| F3d (F3, near-contact data doubled) | 0.703 [0.649, 0.753] | 0.650 [0.547, 0.746] | 0.947 | 7.58 |
| D (diagnostic with state labels) | 0.019 [0.007, 0.035] | -0.759 [-1.005, -0.577] | 0.775 | - |
| S (simulator from probe pose) | 0.873 [0.835, 0.910] | - | 0.978 | - |
| ceil (probe on encoded true future) | 0.964 [0.939, 0.984] | - | 1.000 | - |

r = (F - M) / (S - M). F3d minus F3 in r: 0.212 [0.100, 0.335].

Steps: confirmation passed (S - M = 0.486 [0.419, 0.550]); the first scoring was undecided (F3, r = 0.438); one doubling of the
near-contact set followed, as written in advance. F3d keeps the ordinary error at 0.89 of the official model's (limit 1.10).

## Near-replay check (F3d), distance from a test start to the nearest training start

| Group | Pairs | r [95%] |
|---|---|---|
| all | 418 | 0.650 [0.547, 0.746] |
| under 5 px | 168 | 0.704 [0.571, 0.833] |
| 5 px or more (the planned split) | 250 | 0.615 [0.486, 0.756] |
| 10 px or more (not planned) | 116 | 0.407 [0.224, 0.596] |

By the planned 5 px split the far group stays above 0.55, so the verdict is not reported as memorisation.

## Limits
- The lower end of the interval for r (0.547) is just under 0.55; the decision rule used the point estimate.
- On starts at least 10 px from any training start r is only 0.41 (small group, cut chosen after the fact): part of the gain may come from near-replays.
- About 185 distinct initial states underlie the 18,685 episodes, so held-out episodes are not held-out situations.
- One seed, one model, one simulated 2D world. The second near-contact start is often close in time to the first.
- The diagnostic network D is too weak to say anything about smooth networks in general. F1 had not fully converged.
- A share of the gap stays open: F3d 0.703 against 0.873 for the simulator.

## Close prior work (found after the first write-up)
The problem is less open than assumed. Fork-JEPA (https://arxiv.org/abs/2611.28350) trains LeWM on pairs of actions from one restored state;
D-JEPA (https://arxiv.org/abs/2609.24749), https://arxiv.org/abs/2609.05461 and https://arxiv.org/abs/2611.30064 study how predicted differences
between similar candidates degrade. None of those read here analyses the touch / no-touch jump specifically.

Run: `kill_p2.py` (split, data, data2, train, score, score2), `confirm_p2.py`, `near_replay.py`.
