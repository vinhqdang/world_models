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
