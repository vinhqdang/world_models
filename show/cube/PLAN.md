# Tasks from pairs on the released cube model, written before any result, 2027-01-01
`show/PLAN.md` named two benchmarks, Push-T and cube. Push-T is closed; cube was never run.
Model: LeWM checkpoint quentinll/lewm-cube, frozen. Images rendered at chosen states: cube on the table (place, yaw), arm anywhere
above it. Ideal search over 3000 random ends plus 30 right ones, 30 new scenes, 3 sets of examples, as for Push-T.
Tasks that depend on the start: 20 cm to the side, 10 cm forward, mirror across the middle line, under the arm, half way to the
arm. One fixed place for reference. Success: cube within 4 cm, the tolerance of the benchmark.
Main arm, the best label-free arm of Push-T at 10 pairs: 10 slowest linear directions, graded floor c = 1, ridge chosen by the log
determinant of the leave-one-out residuals. Everything else is for reading only.
Bar, with 10 pairs, mean of the five tasks: (1) at least 60 percent of what the real rule reaches on positions read from the
latent; (2) at least 30 points above the best of one goal image, goal set, mean change. Valid only if the real rule reaches 50.
Pass: closed-loop planning through the predictor next. Fail: tasks from pairs are closed for good.
