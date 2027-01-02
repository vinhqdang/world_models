# Closed loop against the predictable subspace, third fresh set (2027-01-02)
Plan `PLAN4.md`, run once, complete: 300 fresh scenes, 5 arms, 20 pairs, numbers in `final4/`. Percent within 4 cm at the last step / at any step:

| arm | end | ever |
|---|---|---|
| true picture of the wanted end | 58.0 | 87.0 |
| ours (3 commanded + 4 slow) | 52.7 | 84.7 |
| nearest change, same coordinates | 36.7 | 71.7 |
| predictable subspace of 2610.26979, k = 16 | 16.3 | 51.3 |
| slow only (7), no commands | 14.3 | 63.3 |

Rules, as frozen, on the last step:
1. Valid: yes.
2. Ours - predictable subspace >= 10: YES, 36.3 [29.7, 43.3].
3. Slow only - predictable subspace >= 5: NO, -2.0 [-7.3, 3.3].
4. Ours - nearest change >= 10: YES, 16.0 [9.3, 22.7].

What may be said:
- On this use, the coordinates of ours beat the published ones by far. But rule 3 failed, so the gain may be the use of the commands alone: without commands,
  slow directions are no better than theirs at the last step. (At any step they are, 12.0 [5.0, 19.3], which decides nothing.) Theirs reads no commands and was made for another use.
- Learning the task from pairs beats copying the closest example. The three fresh sets gave 19.0, 5.0 (missed) and 16.0; all 700 scenes together 48.5 against 34.8.
  All three must be reported. The coordinates were not fitted the same way in the three sets (by hand, by the rule on our videos, by the rule on the authors' data).
- Ours - true picture is -5.3 [-12.5, 1.7] (by episode). Not a claim that they are equal: no such rule was written, and the interval allows a loss of 12 points.

What the development screen got wrong: ideal search put slow only at 61.6 and far above the rival; in closed loop it is at 14.3 and level with it. Ideal search is
not a stand-in for closed loop here, so nothing that rests on it alone should be claimed.

Added after the results, decides nothing: the 300 starts come from 102 video episodes, so the intervals were redone by resampling whole episodes (`cluster4.py`,
`final4/cluster.txt`). They hardly move: rule 2 [29.5, 43.0], rule 3 [-7.4, 3.3], rule 4 [9.1, 22.5]. All tasks share examples from two videos; that is not covered.
Limits: one environment, one frozen model, one seed for the rival's fit, which is ours from their equations on a fifth of their data.
