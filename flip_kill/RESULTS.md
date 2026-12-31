# Near-boundary flip test: result

**Decision: dropped.** Matched-pair training does not pass, for either model type. Longer ordinary training closes most
of the gap. The strict KILL rule is met for the direct model (D) but narrowly not for the flow model (F), so the
outcome under the plan is "otherwise dropped", not KILL.

Question: when two first frames are nearly identical but lead to opposite outcomes, do toy video models need a
special loss on matched pairs, or do ordinary data, near-boundary oversampling and training time suffice?

## Numbers (N = 16000 training videos, percent of 900 test pairs with both videos right)
Primary measure: weight on the true outcome at least 0.75 (amendment 1). Ceiling: a classifier that only reads the
outcome from the first frame, 98.4 / 99.1 / 98.0 (mean 98.5). Several numbers in a cell are seeds 0 and 1.

| Training | D, 6000 steps | D, 24000 steps | F, 6000 steps | F, 16000 steps |
|---|---|---|---|---|
| P, ordinary data | 61.1, 71.7 | 94.8 | 62.3, 58.4 | 87.8 |
| B, half near the boundary | 71.1, 82.6 | **97.6** | 61.0, 53.1 | 87.3, 81.8 |
| C, matched pairs + difference loss | 90.0, 93.3 | not run | 25.4 (invalid: easy scenes 84.8) | 72.6 |

- **D:** C learns faster, but P and B come within 4 and 1 points of the ceiling with four times the steps.
- **F:** at equal training length C is 9 to 15 points below P and B. The cause was not investigated.
- **F** stays 10.7 points (P) and 11.2 / 16.7 points (B) below the ceiling at 16000 steps, just outside the 10 point
  KILL limit. Loss was still falling slowly. Oversampling the boundary did not help F over ordinary data.
- PASS needed P and B at least 20 points below the ceiling and C at least 10 above the better of them. With the longer
  controls neither holds in D or F.
- The original ratio score gives low values throughout (it also penalises blur): long D 40, long F 34 to 36,
  C 32 to 33 in D and 17 in long F. C does not lead by 10 points there either, so the verdict is the same.

## What changed during the test
Thresholds were never changed. The measure was replaced before any result existed (amendment 1). The longer
controls, repaired F setup and cancelled runs were decided after seeing some results (amendments 2 to 4 in
`PLAN.md`). Five broken runs are in `results_invalid/`. Absolute error was dropped: one seed failed the easy-scene
check, the other scored 29.6. The planned third seed, N = 1000 and 4000, and condition G were not run.

## Limits
Toy 32x32 scenes, small models, training on the same scene types as the test, and one or two seeds (one for every
long run except B in F). This says nothing about large pretrained video models and does not contradict the Flip Test
paper (arXiv 2611.19822). It only shows no evidence here worth building a paper on.

List all runs: `python3 show.py`.
