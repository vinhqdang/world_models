# The rival is given the commands too, fourth fresh set (2027-01-02)
Plan `PLAN5.md`, 300 fresh scenes, 20 pairs, numbers in `final5/`. All arms but the first share the same 3 commanded directions. Percent within 4 cm at the last step / at any step:

| arm | end | ever |
|---|---|---|
| true picture of the wanted end | 59.3 | 88.7 |
| commanded + 4 slow (ours) | 52.3 | 79.0 |
| commanded + 2 predictable | 27.7 | 65.3 |
| commanded + 4 predictable | 27.3 | 65.7 |
| commanded only (extra arm, decides nothing) | 17.3 | 65.3 |

Rules, as frozen, on the last step:
1. Valid: yes.
2. Ours - better rival (k = 2) >= 10: YES, 24.7 [17.7, 31.7]; against k = 4: 25.0 [18.3, 32.0]. Ours is ahead in all five tasks. By whole episode (96 of them) [17.4, 32.3].

What may be said:
- The open point of `RESULT4.md` is settled on this cube: the gain is not only the use of the commands. Given the same commands, the 4 slowest directions add more than the 2 or 4 most predictable ones.
- Both kinds of directions are needed: commanded only 17.3 here, slow only 14.3 in `RESULT4.md` (other scenes), together 52.3.
- At any step: ours ahead by 13.7 [7.0, 20.3], the smaller rival being level with commanded only (65.3). So much of the gain is in holding the end, not only in reaching it.
- Ours - true picture: -7.0 [-14.6, 0.9] by episode at the last step, -9.7 [-15.7, -3.7] at any step. Worse than the true picture at any step; not to be called equal.
- Ours at the last step over the last two sets, same recipe: 52.7 and 52.3.

Limits: one environment, one frozen model, one seed for the rival's fit, which is ours from their equations on a fifth of their data; k above 4 only tried in development, where it was worse.
The rival was made for another use. The run was stopped twice by a time limit and resumed; results were first read after all 1,500 runs were done.
