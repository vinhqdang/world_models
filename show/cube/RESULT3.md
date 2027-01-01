# Second fresh set, coordinates by rule: the ablations hold, the main margin did not repeat (2027-01-01)
Plan `PLAN3.md`, run once, 40 starts per task, 20 pairs, numbers in `final3/`. The run was stopped by a time limit at 1379 of 1400 and the last 21 were run after;
every run is seeded, so this changes nothing. Percent within 4 cm at the last step / at any step:

| arm | end | ever |
|---|---|---|
| true picture of the wanted end | 61.5 | 84.0 |
| pairs, commanded + 4 slow (auto) | 39.5 | 73.5 |
| nearest change, same coordinates | 34.5 | 60.5 |
| pairs, place read with labels | 22.0 | 70.5 |
| pairs, commanded only | 20.5 | 62.5 |
| pairs, slow only (7) | 17.0 | 61.0 |
| pairs, full latent | 15.5 | 34.5 |

Rules: 1 valid yes. 2 auto >= 70 percent of the true picture: NO (64 percent). 3 auto - nearest change >= 10: NO, 5.0 [-3.0, 13.0]. 4 against slow only: yes, 22.5 [14.5, 30.5].
5 against commanded only: yes, 19.0 [11.0, 27.0]. 6 against the full latent: yes, 24.0 [16.0, 32.5].

So, as written beforehand: the first result (51.0 against 32.0, `RESULT2.md`) did not repeat at the last step. Both sets together, 400 scenes: 45.3 against 33.3.
At any step the margin is there in both sets (16.5 and 13.0 [5.0, 21.0]). The loss is between reaching and staying: the fit reaches the place in 73.5 percent and is
there at the end in 39.5; the true picture loses 22 points the same way, the labelled place 48. Plans are carried out in full, 25 steps, with nothing that says stop.
What holds on both sets: both kinds of directions are needed, neither alone works, and the fit in the full latent fails on the cube.
The coordinates here (canonical pairs) differ from the first run (ridge inverse dynamics, first three commands by hand), so part of the gap may be the method, not only the scenes.
