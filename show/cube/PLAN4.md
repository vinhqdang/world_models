# The rival in closed loop, and a third look at the main margin. Frozen 2027-01-02, before any fresh scene is encoded or planned on
Scenes: new videos 18, 19 (example pairs) and 20 to 23 (starts), never used. 60 starts for each of the five cube tasks (300 scenes), 20 pairs, same planner,
same success measure (cube within 4 cm of the right place) as `PLAN3.md`. All coordinates are fitted on the authors' training data (1,960 episodes).
Arms: true picture of the wanted end; ours (commanded directions by the rule c2 > 1/2, here 3, + 4 slowest); nearest change in the same coordinates;
slow only (7), uses no commands; predictable subspace of 2610.26979 with k = 16 (`lp2_authors.npy`; k was the best of six on development scenes, which favours it).
The three "pairs" arms use one and the same fit of the task and the same cost; only the coordinates differ.
Development, ideal search: ours 81.5, slow only 61.6, predictable subspace 34.9.
Rules, percent at the last step, mean over tasks, 95 percent paired bootstrap interval over scenes (within task) above 0:
1. valid: true picture end >= 45 and ever >= 75, otherwise nothing below is read.
2. ours - predictable subspace >= 10. Fails: the coordinates of ours are not shown better than published ones where it counts.
3. slow only - predictable subspace >= 5 (neither uses commands). Fails: any gain in rule 2 may be the use of commands alone.
4. ours - nearest change >= 10. Passed once (19.0), missed once (5.0). Fails: the paper cannot claim that learning the task from pairs beats copying
   the closest example at the last step on the cube.
No correction for three tests; each has its own claim. "Ever" is reported beside every number and decides nothing except in rule 1.
Limits known now: the rival was made for planning to a goal picture, not for this use; its fit is ours, from their equations, one seed, a fifth of their data.
