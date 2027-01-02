# The missing rival: predictable-subspace coordinates (arXiv 2610.26979), cube development scenes, 2027-01-02

Question: are our coordinates (commanded directions by canonical correlation + 4 slowest) any better for taking a task from 20 pairs than the
subspace that "Latent Projection for Latent Planning" keeps for its planning cost? If not, the coordinate part of our method is not needed.

What was run (ideal search, 20 pairs, the five cube tasks, same loop and scenes as `auto_dev.txt`; share of held-out starts within 4 cm):

| coordinates | mean | place read from them, rms cm (x, y, z) |
|---|---|---|
| commanded + 4 slow (ours, 7) | 77.5 | 0.9, 1.5, 0.9 |
| slow only (7), from `auto_dev.txt` | 48.1 | |
| their method in full, best k of 2..64 (k = 32) | 24.5 | 2.3, 5.1, 7.4 |
| their method in full, k = 8 | 12.8 | 4.3, 8.3, 7.4 |
| plain least-squares A, lags 1, 4, 8, with and without symmetry, best (lag 4, k = 24) | 25.4 | 4.0, 5.6, 2.2 |
| full latent, from `auto_dev.txt` | 21.5 | |

Files: `lp2.py`, `lp2_dev.txt` (their normal-matrix fit, written from equations 8, 9 and 12 of the paper, not from their code; 96 planes, 4 steps,
AdamW 1e-3, batch 1024, run to a flat loss); `pred.py`, `pred_dev.txt` (the unconstrained variants).

Limits, which decide how far this can be claimed:
- Their matrix is fitted here on our 6,240 video frames, not on the 10,000 training episodes they use. Their Table 5 reports the cube's x and y
  readable with R2 above 0.9 from 2 directions; on our video the place is read to 5.8 and 12.9 cm from 2. So this is "their rule on the same
  small video as ours", not a reproduction of their result. With their data the gap may be smaller.
- Development scenes and ideal search only. No closed loop, no fresh scenes, no rule frozen in advance. It is a screen, not a result.
- Their subspace was built for a planning cost toward a goal image, not for fitting a task map. The comparison is on our use, not theirs.

Reading: on the same small video, the choice of coordinates matters a great deal on the cube (77.5 against 24.5), and the command is what finds
the directions that carry the place. This agrees with the closed-loop ablations in `RESULT3.md` and does not close the direction.

## Repeated with the authors' own training data (2027-01-02)

The first limit above is removed in part: both kinds of coordinates are now fitted on 1,960 of the 10,000 training episodes (80,360 frames at
frame skip 5; `authors.py`, `authors_dev.py`, `authors_dev.txt`). Same development scenes, same ideal search, 20 pairs.

| coordinates, fitted on the authors' data | mean | place read, rms cm (x, y, z) |
|---|---|---|
| commanded + 4 slow (ours, 7) | 81.5 | 0.9, 1.4, 0.9 |
| slow only (7), no commands used | 61.6 | 1.5, 1.8, 7.4 |
| commanded (3) | 60.2 | 0.9, 1.6, 0.9 |
| predictable subspace, best k of 2..64 (k = 16) | 34.9 | 1.7, 3.2, 7.4 |
| predictable subspace, k = 8 | 20.1 | 2.1, 3.5, 7.4 |

- More data helps the rival (24.5 to 34.9) and helps ours a little (77.5 to 81.5). The gap stays: 47 points.
- The command rule keeps the same 3 directions on other data (held-out squared correlations 0.985, 0.953, 0.815, then 0.095).
- Not an equal fight on information: ours reads the commands, theirs does not. The fair action-free comparison is slow only against theirs, 61.6 against 34.9.
- k is picked for the rival on the scenes it is scored on, which favours the rival. One seed for its fit; loss printed only at the end (12,000 steps;
  the smaller fit was flat after about 3,500).
- Still development scenes and ideal search. No closed loop, no frozen rule.

## In closed loop on fresh scenes (2027-01-02)
Done with rules frozen first, see `RESULT4.md`: ours 52.7 against 16.3 at the last step. Without commands the slow directions are level with theirs (14.3), so the
"fair action-free comparison" above (61.6 against 34.9, ideal search) did not hold in closed loop.

## The rival given the commands (2027-01-02)
See `RESULT5.md`: same 3 commanded directions on both sides, ours 52.3 against 27.7 at the last step on 300 fresh scenes.
