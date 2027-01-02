# Reacher on fresh scenes. Frozen 2027-01-02, before any scene of seeds 11 and 12 is drawn, encoded or planned on
Question: does the cube's recipe, with nothing re-chosen (commanded directions by the rule c2 > 1/2, + 4 slowest), hold in a second world?
Here the rule keeps 1 direction. Development: `dev2/` (60 scenes) and `dev3/` (100 scenes, sharing those 60), percent at the last step within 3 cm:
ours 60.0; nearest change in the same coordinates 44.0; predictable 4, 8, 16: 35.0, 32.0, 32.0; true picture 70.0 (60 scenes).
Ours - nearest change: 16.0 [3.0, 29.0]; ours - predictable 4: 25.0 [13.0, 37.0].
Known against us: on the 60 shared scenes, nearest change in the 8 slowest directions is only 5.0 [-11.7, 21.7] behind ours, and fitting in those 8 was level with ours.
Scenes: seeds 11 (60 examples per task), 12 (starts), 60 starts x 5 tasks = 300; 20 pairs; planner, measure, authors' fitting data and shading picture as in development.
Arms (7, so 2,100 runs): true picture; ours; nearest change, same coordinates; nearest change, slow 8; predictable 4; commanded + 2 predictable; commanded + 4 predictable.
The last two are untested here; the rival is scored by the best of its three on the fresh scenes themselves, which favours the rival.
Rules, last step, 95 percent paired bootstrap over scenes within task:
1. valid: true picture end >= 55 and ever >= 80. If not, nothing below is read.
2. ours - best rival >= 10, interval above 0. Fails: the choice of coordinates is not shown to matter in a second world.
3. ours - nearest change in the same coordinates >= 10, interval above 0. Fails: fitting is not shown better than copying in a second world.
4. ours - nearest change in slow 8: interval above 0. Fails: the paper must say that copying, with coordinates picked for it, does as well here.
No correction for three tests; each has its own claim. "Ever" is reported and decides nothing but rule 1. One seed for the rival's fit, one example set per start.
