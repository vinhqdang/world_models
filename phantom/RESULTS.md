# Physics test of phantom outcomes: result (2026-12-31)

**Verdict under the frozen rule (`PLAN.md`, Amendment 1): KILL, in edge and ridge. The direction is dropped; no proofs are written.**

All 63 planned runs finished. Decision setting: 50000 training points, 10000 candidates, 300 goals, mean of 3 seeds.
Harm = share of goals where the chosen action loses more than 25 percent of the gap between a typical random action and the best one.

| Scene | harm, point prediction (P) | P-long | mixture (M) | P harm on reached / free goals | P harmed picks near a jump | rule |
|---|---|---|---|---|---|---|
| edge | 4.3% | 7% | 0.0% | 0% / 9% | 100% | KILL (below 5%) |
| ridge | 2.7% | 4% | 0.2% | 0% / 5% | 25% | KILL (below 5%) |
| topple | 32.1% | 33% | 0.0% | 0% / 64% | 98% | meets the PASS numbers |

Full table for every size and search budget: `results_phys/decision.txt`.

## Reading
- The effect exists, and in topple it is large. In the other two scenes it is rare.
- It occurs almost only for free goals, which may be unreachable. When a perfect action exists (reached goals), P is almost never harmed.
- The edge result is close to its limit (4.3 against 5 percent, and P-long is above 5). This does not change the outcome: with edge not
  counted as KILL the verdict would be WEAK, and no goal type meets the PASS numbers in two scenes, so the plan drops it as well.
- Harm did not clearly grow with search from 100 to 10000 candidates in any scene (edge 3.9 to 4.3, ridge 4.6 to 2.7,
  topple 34.6 to 32.1 percent), so the draft search-budget statement got no support here.
- Averaging the cost over small action changes removed the harm in edge but not in topple (34 percent). The draft claim that it helps
  needs a radius larger than the strip; a likely reason is that the strip in topple is wider than 5 percent, which was not measured.
- The mixture model had almost no harm from 10000 training points on, in all scenes. This agrees with published
  findings and is not a contribution.

## Limits
Three low-dimensional scenes, one-shot plans, small networks. This does not show that the effect is unimportant in every contact
task; it shows that it was not common enough here to carry a paper under the rule set in advance. Topple alone was not
used to rescue the direction, since picking the one scene that worked after the fact is what the rule was meant to prevent.

## Note on the code
After the runs finished, `decide_phys.py` stopped with an error while printing the seed count (a wrongly indented line). Only that line
was changed; measures and thresholds were not.
