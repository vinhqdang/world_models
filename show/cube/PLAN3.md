# Coordinates by rule, and which part matters, closed loop. Frozen 2027-01-01 before anything is computed on videos 14 to 17
Repeat of the object-task run on a second fresh set (40 starts per task, 20 pairs, same planner and success measure as `PLAN2.md`), because there the
three commanded directions were picked by hand. Now: canonical pairs between latent change over 5 blocks and summed command, kept when the squared
correlation on held-out episodes of the video exceeds 1/2 (development: 0.98, 0.95, 0.82, 0.05, 0.00, so 3 are kept), plus the 4 slowest directions. The 4 is a
setting chosen earlier on development scenes, not by rule. Slow directions are published work (2611.40497, 2612.22322).
Development, ideal search, 20 pairs: auto 77.5, commanded 59.2, slow only (7) 48.1, nearest change 59.9, full latent 21.5, 7 main directions 5.9, 7 random 4.5,
labelled place 95.1 (place read trained on positions of the video: the ceiling of better coordinates).
Rules, mean at the last step: (1) valid: true picture end >= 45, ever >= 75; (2) auto >= 70 percent of it; (3) auto - nearest change >= 10; (4) auto - slow only >= 5;
(5) auto - commanded >= 5; (6) auto - full latent >= 10; for 3 to 6 the 95 percent paired bootstrap interval must be above 0. 2 or 3 fails: the first result did not
repeat, said so in the paper. 4 fails: the commanded directions are no contribution. 5 fails: the slow ones are dropped and the method is the commanded ones alone.
