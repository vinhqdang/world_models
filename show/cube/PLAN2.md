# Tasks from pairs, object tasks only, closed loop on the released cube model. Frozen 2027-01-01 before any fresh scene is made
This is a restart. `PLAN.md` said tasks from pairs would be closed for good if its bar was missed, and it was missed (54.5 percent of the
real rule, 60 needed). The author reopened it with a narrower scope: tasks about the object, 20 pairs, real video, closed loop. Any paper
must report the earlier miss.

Question: can a frozen latent world model, given 20 before and after pictures, carry out a task that depends on the start?
Model: LeWM quentinll/lewm-cube. Start: cube held by the gripper. Tasks: left 10 cm, forward 8 cm, up 8 cm, to the middle line, mirror.
Method, no labels. (a) Coordinates from ordinary video with its commands (videos 0 to 5): 3 linear directions whose change over 5
blocks follows the commanded x, y, z, plus the 4 slowest linear directions between neighbouring frames. (b) Ridge from start to end,
toward nothing or toward no change, chosen by the log determinant of the leave-one-out residuals, whose inverse weighs the cost.
(c) The planner of the model's authors, 300 samples, 5 blocks, executed in full, 50 steps, 10 rounds instead of 30 (30 rounds and
denser replanning were worse for the true picture on development scenes).
Chosen on development scenes (videos 0 to 5): number of directions, span, rounds. Seen there, 20 pairs: ideal search pairs 78.5,
nearest change 59.8, change 40.5, goal set 3.1, one goal image 2.2; closed loop, 30 scenes, end / ever: true picture 60 / 90, pairs 47 / 67,
nearest change 27 / 60, change 23 / 37.
Fresh scenes: videos 10, 11 for examples, 12, 13 for starts, 40 starts per task, each with its own 20 examples. Run once.
Rivals: one goal image; change (mean change, weighed by its spread); nearest change (change of the most similar example, same weight), both
in our coordinates; our inference in 7 main directions of the latent. Goal set in the ideal search only.
Success: cube within 4 cm (three dimensions). Main measure: at the last of 50 steps, because passing by is not doing the task. The
benchmark's own measure, within 4 cm at any step, is always reported next to it.
Rules (means over the five tasks): (1) valid: true picture end >= 45 and ever >= 75; (2) pairs end >= 70 percent of the true picture;
(3) pairs end >= 10 points above the best rival, 95 percent paired bootstrap interval above 0; (4) ideal search, 20 pairs: pairs >= 15 points
above the best rival. 1 fails: invalid. Another fails: dropped. All hold: nearest work read in full, second world, theory of the
number of pairs.

## Amendment before any fresh scene is used (videos recorded, nothing computed on them)
An independent review found no leak and no error that stops the run. It found that plain ridge in our coordinates, fixed penalty 0.1 and equal
weights, is as good on development scenes (76.5 against 78.5); kernel ridge 70.6, local linear 69.4, a per-coordinate sign choice 64.5. So no
claim is made for the choice by log determinant. The claim under test is: these coordinates plus a regression from start to end.
Fixed ridge is added to the run as the simpler form of the same method. It is always reported and does not enter rules 3 and 4, which compare
against ways that do not regress, or regress in ordinary coordinates. If it is as good, the paper uses it. Rules unchanged.
