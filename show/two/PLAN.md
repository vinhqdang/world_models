# Second environment: the two-room world. Frozen 2027-01-01 before any closed-loop run on seeds 21 and 22

Why this one: on Push-T the released model does not keep the agent (`../pusht/RESULT.md`), so the idea failed there, and that stays in the paper.
The two-room checkpoint of the same authors (quentinll/lewm-tworooms) is frozen. A dot moves in two rooms joined by a door; nothing else moves.
Video for coordinates: 240 episodes of the authors' scripted controller, 4800 frames, positions saved for scoring only. The action scale used in
training is not released: fitted on video by the model's own one-step error (0.047 of the change; mean 0, -0.06, std 0.88).
Tasks (pixels): down 40, left 25, to the middle row, mirror in the middle row, halfway to the door. Start and end in the same room, move 20 to 120.
Success: within 16 pixels at the last of 50 steps (the authors' radius). 20 pairs. Planner as for the cube: 300 samples, 30 elites, 10 rounds, 5 blocks, two plans.

Method, fixed on development scenes of both environments: commanded directions by rule (here 2, held-out squared correlations 0.98, 0.76), the 4 slowest
directions, and of these a slow one is used for a task only if the examples fix it (leave-one-out error below half its variance over the video).
On the cube this keeps all 7 and changes nothing (77.5); here it keeps 3.9 of 6.
Development, ideal search, 20 pairs (`dev.txt`): chosen 78.0, commanded alone 84.5, commanded + 4 slow 71.0, slow only 72.5, nearest change 60.8 (67.5 in slow
directions), mean change 33.2, goal set 4.5 to 9, full latent 53.8, main directions 9.2, labelled place 97.8.
Closed loop was tried on 9 starts only to see that it runs: true picture 8 of 9, chosen 6, full latent 8. So the full latent may be as good here; rule 4 tests it.

Rules, 40 starts per task, mean at the last step, paired bootstrap 95 percent:
1. valid: true picture end >= 45 and ever >= 75.
2. chosen >= 70 percent of the true picture.
3. chosen beats each copying rival (nearest change, nearest change in slow directions, mean change) by >= 10 with the interval above 0.
4. chosen beats the fit in the full latent by >= 5 with the interval above 0. If not: in this world coordinates are not needed, said as such.
1 to 3 hold: the result repeats in a second environment. 2 or 3 fails: it does not, and the paper says so.
Limits known beforehand: one moving thing, no scene change, so this is the easy case; the chosen tasks are mine.
