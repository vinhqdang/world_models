# Measured gaps, LeWM Push-T (plan: PLAN.md, fixed beforehand in 128c23b)

One 15M-parameter model, one simulated 2D world, frozen weights, 150 test episodes. The test episodes are held out from the probe, not from the
model's own training. Validity checks pass: simulator error 0.40 px, one-step prediction 20.8 times closer than "no change", probe error 1.13 px.

| Problem | Planned measurement: gap [95%] | After follow-up checks (not planned) | Status |
|---|---|---|---|
| P1 long rollouts | 0.108 [0.092, 0.127] pooled | none | dropped: small, crowded |
| P2 small change, different outcome | 0.356 [0.308, 0.416] | grows as the change gets smaller, see below | dropped after the kill test (RESULTS_kill_p2.md) |
| P3 knowing when it is wrong | 0.70 (best AUROC 0.651) | supervised error predictor: AUROC 0.835 [0.80, 0.87] | dropped for now: mostly closed cheaply; the attainable maximum is unknown |
| P4 hidden object, 1-2 frames | invalid, see below | replace the frame by the model's prediction: 8.8 / 9.7 px at h=5, visible 7.4 | dropped: trivial fix suffices |
| P5 changed look | invalid: the probe itself fails (up to 97 px) | none | undecided here; crowded (CALI, JEPA-Bisim) |

## P2
The planned offsets (at most 10 px) apply to each of 25 relative actions and add up: paired agents end a median of about 80 px apart. So the planned
measurement did not test a small change. On all pairs the 10 px cut drives the score: order right 0.979, AUROC 0.991.

By offset size (every start counts once; intervals clustered by episode):

| Offset per step | Median end gap of the agent | Order right | At least half the true contrast |
|---|---|---|---|
| up to 2.6 px | 25 px | 0.932 | 0.416 [0.350, 0.491] |
| 2.6-5.1 | 50 px | 0.971 | 0.715 |
| 5.1-7.6 | 71 px | 0.974 | 0.797 |
| 7.6-10.1 | 91 px | 0.983 | 0.836 |

Controls at the smallest offset (232 starts, 97 episodes, one pair each):

| | Order right | Both right, cut 10 px | Both right, cut 20 px | At least half the true contrast |
|---|---|---|---|---|
| Model | 0.922 | 0.224 | 0.409 | 0.379 [0.302, 0.450] |
| Simulator started from the pose read in the context latent | 0.961 | 0.853 | 0.737 | 0.849 [0.779, 0.916] |
| Probe on the encoded true future | 1.000 | 0.940 | 0.858 | 0.961 [0.934, 0.986] |

Reading: the context latent holds enough to tell the outcomes apart and the readout can show it, but the rollout blurs the jump. The direction is
usually right, the size is not. The gap is present under every score except order.

Follow-up: the kill test (RESULTS_kill_p2.md) confirmed the gap on new episodes and then found that fine-tuning with near-contact data recovers most of it.

Limits: the split by offset size was made after seeing the planned result, so it needs confirmation on new episodes. The simulator baseline knows the
true physics and is not a trivial rule. Not tested: whether more near-contact data, fine-tuning or a small dynamics network closes the gap, and whether
it appears in a second model. Even the smallest offset leaves the agents 25 px apart.

## P4 and P5: why the planned numbers are invalid
P4: with the block hidden, the model carries "no block" forward, and the probe was never trained on frames without a block. On true blank frames it is
also about 90-100 px off, so the "share" and "gap" in the raw output mean nothing. The white block also cuts a hole in the green goal in many
frames, so it is not fully hidden. The replacement results use normal readouts and are valid, apart from that leak.
The surprise test flagged all hidden frames and 0.6% of visible ones. P5: the probe fails on recoloured true frames.

## Deviations
P3: the epoch checkpoints could not be loaded; dropout disagreement was used instead. An independent review reproduced P1, P4 and the P2 scores on all
pairs. It did not cover P5, the validity checks, or the P2 tables by offset size and controls, which were added later. For P3 and P4 fixes it read the code only.

Set JEPA_ROOT to the folder with the weights, sources and data. Order to reproduce: `checks.py`, `measure.py p1..p5`, `check_p2.py run/score/size/controls`, `check_cheap.py p3/p4`.
