# Kill test: near-boundary scenes that flip the outcome

Written and committed before any result was produced.

## Question
The Flip Test (arXiv 2611.19822) shows that video world models predict the same future for two nearly
identical first frames whose true futures differ, although the deciding information is in the frame.
It suggests matched pairs as a training signal and leaves it untested. Before building a method we ask:
**does ordinary training data, or simply sampling more scenes near the boundary, already fix this?**

## Scenes (32x32 RGB, antialiased with signed distances, 8-bit)
One first frame, eight future frames. Colours, positions and sizes vary at random. `m` is the margin
divided by object size; the outcome depends only on the sign of `m`.

| scene | margin m | m > 0 | m < 0 | natural range |
|---|---|---|---|---|
| edge | (box centre - table edge) / box width | tips and falls | stays | -1 .. 1 (support kept under the box) |
| gap | (hole width - ball diameter) / ball diameter | passes | rests on plate | -0.6 .. 0.6 |
| seesaw | (left torque - right torque) / sum | tips left | tips right | -0.6 .. 0.6 |

Because the scene is a program, both outcomes can be rendered for every first frame.

## Training conditions (same number of videos and of optimiser steps)
- **P** natural margins, uniform over the range.
- **B** half natural, half with |m| < 0.25.
- **C** half natural, half in matched pairs (same scene, +m and -m, |m| < 0.25), with an added loss on the
  predicted difference between the two members.
- **G** natural margins with |m| < 0.25 removed. Diagnostic only, never used in the decision.

N = 1000, 4000, 16000 videos (three scenes in equal shares), 3 seeds.

## Models
- **D** deterministic U-Net, first frame to eight frames, squared error.
- **F** flow-matching U-Net with the same backbone, one sample per scene. Run at N = 16000, P and B
  (and C if D does not already kill). This is the family the Flip Test evaluates.
- **R** reader: the same encoder trained to classify the outcome from the first frame, on data of type B,
  N = 16000. It gives the same-information ceiling.

## Measurement
300 fresh pairs per scene, |m| uniform in 0.05 .. 0.15, same scene on both sides of the boundary.
Let e_true and e_alt be the squared distances from the predicted video to the two rendered outcomes.
A video is correct only if e_true / (e_true + e_alt) < 0.1 (for a blend of both outcomes this means at least
75 percent weight on the true one). A pair is solved only if both videos are correct. The reader must
give at least 0.75 probability to the true outcome. Score = pair accuracy averaged over the three scenes.

## Decision
Ceiling = mean pair accuracy of R. The test is valid only if the ceiling is at least 80 percent.
- **KILL** if the better of P and B, at any N, is within 10 points of the ceiling for D, and the same holds
  for F at N = 16000.
- **PASS** if at N = 16000 both P and B are at least 20 points below the ceiling, and C is at least 10 points
  above the better of them on average and higher in every seed, in either D or F.
- Anything else counts as not enough headroom: dropped.

## Known limits
Toy scenes and small networks trained on the test scenes themselves. A kill says that ordinary data suffices
once the scene type is covered; it says nothing about large pretrained video models on unseen scenes.

## Amendment 1 (2026-12-31, runs started, no evaluation result existed yet)
An independent code review showed that e_true / (e_true + e_alt) < 0.1 also fails videos that show the right
outcome slightly blurred: 0.5 pixel of jitter lowers a perfect answer to 27 / 35 / 81 percent (edge / gap / seesaw).
The reader has no such penalty, so the comparison was unfair and could produce a false PASS.
- **Primary measure is now** the weight on the true outcome, w = <pred - alt, true - alt> / |true - alt|^2, with
  w >= 0.75 required. It is the quantity the 75 percent rule was meant to capture. All thresholds stay as they are.
- The original ratio score is still reported next to it. If the two lead to different verdicts, both are stated.
- Recorded details: edge margins are uniform on -1 .. 1 and then capped at 0.45, so 27 percent sit at 0.45;
  seesaw block areas differ by at most about 4 percent, so that scene is mainly a distance comparison.
- Networks use 16 base channels (a choice of cost, made before training).

## Amendment 2 (2026-12-31, AFTER seeing seed 0 of D at N = 16000)
Seen so far: weight score P 61, B 71, C 90, reader 98. But counting only which outcome is closer, the pair accuracy is
P 90, B 94, C 98: the models mostly pick the right outcome and hedge between the two, and the loss was still
falling. Hedging is the known effect of squared error, so two more ordinary fixes must also be beaten:
- **B with absolute error** (same steps), and **P and B with squared error for 24000 steps** (C also, for comparison).
This only makes a PASS harder: PASS now also requires these to stay at least 20 points below the ceiling.
If one of them comes within 10 points of the ceiling in D, that part of the KILL rule is met. F is unchanged; it
samples one future, so it cannot hedge by averaging.
N = 1000 and 4000 are run last, since less data is not expected to help and they matter only for the KILL rule.

## Amendment 3 (2026-12-31, after the first F and absolute-error runs turned out broken)
The first three F runs and two absolute-error runs scored 0 with chance-level outcome choice, for reasons unrelated
to the question. They are invalid, kept in `results_invalid/`, and not used.
- Absolute error from scratch stayed at the static scene (about 8 percent of pixels move; its loss equalled the
  mean absolute residual). It now starts after half of the steps, following squared error.
- F had to pass 24 noise channels through a 16-channel first layer and saw a signal of standard deviation 0.2.
  It now predicts the clean residual, scaled to unit size, and is sampled with the matching Euler steps.
- **Validity check added:** 100 easy pairs per scene with |m| in 0.30 .. 0.45. A run counts only if at least 95 percent
  of easy videos are closer to the true outcome. D runs made before this check already exceed 95 percent on
  the hard pairs, so they pass.

## Amendment 4 (2026-12-31, AFTER seeing the D controls and seed 0 of F)
Weight scores so far at N = 16000: D with B at 24000 steps 97.6 (6000 steps: 71 and 83), against a ceiling of 98.5, so
the D half of the KILL rule is met by longer training alone. F at 6000 steps: P 62, B 61, easy scenes 98 to 99
percent, loss still falling. Only F can still decide, so the rest goes there:
- F with C, seed 0, 6000 steps, and **F with B and with C, seed 0, 16000 steps**, because D showed that 6000 is too short.
- If long B comes within 10 points of the ceiling: KILL. If not, and C leads by at least 10 points, the remaining seeds
  are run before any verdict. This makes a PASS harder, never easier.
- Absolute error is dropped: one seed fails the easy-scene check, the other is far worse than squared error.
- N = 1000 and 4000, and condition G, are cancelled; the KILL rule for D is already met without them.
