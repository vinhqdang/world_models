# Kill test for P2 (fixed before any new measurement)

Claim under test: when a small change of the actions flips the outcome (block pushed or missed), the LeWM rollout blurs the jump although the
context latent holds enough to separate the outcomes. The claim came from a split made after seeing data. Try to kill it.

## Data
- All episodes of the 550 already used are excluded from testing. Seed 11 draws from the remaining episodes: 300 test, 4000 training, 400 validation;
  disjoint. The probe (`probe.pt`) stays as it is.
- Test pairs: exactly the rule of `check_p2.py controls`: up to 8 starts per episode with the agent within 80 px of the block, 9x9 grid of offsets,
  neighbouring offsets (at most 2.6 px per step), one member moves the block >= 20 px, the other < 2 px, one random pair per start.
- Set N (near contact), one start within 80 px per training episode: simulate 12 random offsets; keep 4 branches, both members of the closest flip pair
  if there is one, the rest random. Set R (control, same size): the same episodes, 4 random starts, recorded actions, no offset.
  Frames are simulator renders at model steps (3 context, 5 future), encoded with the frozen official encoder.
  Report how many starts contain a flip pair. Validation episodes get both sets in the same way.

## Cheap fixes (encoder frozen, latent mean squared error over all 5 rollout steps, no state labels)
- F1 small network: residual MLP (context latents, 2 past and current action block) -> next latent, trained from scratch on N + R.
- F2 fine-tuned official predictor (action encoder, predictor, output projection) on R only: is the longer rollout loss enough?
- F3 the same on N + R: are near-contact examples enough?
- F3q the same as F3 with a quarter of the training episodes: does more data still help?
Learning rate from {5e-5, 2e-4} and stopping epoch by validation loss on N + R only. Batch-norm statistics stay frozen. Test pairs are scored once.
- D diagnostic, not a fix: a network with state labels, (probe pose, actions) -> final block displacement vector, on N + R. If it blurs too, the
  problem is one of smooth networks in general, not of JEPA rollouts.

## Scores
Main: share of pairs keeping at least half of the true contrast. M = official model, F = fix, S = simulator started from the probe pose.
Recovered share r = (F - M) / (S - M). Also reported: order right, both right at 10 and 20 px, readout ceiling, and the ordinary 5-step block error
on 1500 random starts of the test episodes. Bootstrap intervals clustered by episode, 1000 draws; r is bootstrapped with F, M, S paired.

## Decision
1. Confirmation: S - M >= 0.25 with lower limit above 0.15. Otherwise the problem is dropped.
2. Best of F1, F2, F3 by r: r >= 0.7 -> dropped, a cheap fix suffices. r < 0.4 with upper limit below 0.7 -> survives, go to a second model.
   Anything else -> undecided: double set N once, repeat F3, and decide by r >= 0.55 (dropped) or below (survives, weakly).
3. A fix that raises the ordinary 5-step error by more than 10% does not count.
All results are reported, whichever way they go.

## Amendments (made before any training result was scored on the test pairs)
- Fine-tunes (F2, F3, F3q): at most 30 epochs, stopped after 5 epochs without a better validation loss. F1 and D: 60 epochs, no early stop.
- Step 1 (confirmation) was scored before training, since it does not depend on it: 418 pairs, 210 episodes, S - M = 0.486 [0.419, 0.550]. Passed.
- Rule 3 uses the mean ordinary 5-step block error, network divided by M, limit 1.10. The median is reported but does not decide.
- The data hold many near-replays of the same demonstrations (about 185 distinct initial states in 18,685 episodes), so test starts can lie close to training starts although the episodes differ. Secondary check: r of the best network that passes rule 3, split at 5 px distance (agent, block, angle) to the nearest training start. If r falls below the deciding threshold only on the far group, the verdict is reported as memorisation, not as a fix.
- F1 was still improving slowly at its last epoch, so a low r for F1 is not evidence against small networks.

## First scoring and the undecided branch (written before the doubled set was generated)
- First scoring: r = F1 -0.507, F2 0.059, F3 0.438 [0.314, 0.546], F3q 0.365. Ordinary mean error F3 / M = 0.88. Rule 2 gives "undecided".
- Doubling of set N: a second near-contact start per training episode (seed [11, episode, 2]), 12 new offsets, 4 branches, same selection. Episodes hold few near-contact starts, so the second start is often close in time to the first; the branches differ. Validation set unchanged. Network F3d = F3 on N + second N + R.
- `score2` compares F3d with M and S on the same test pairs. r >= 0.55 -> dropped; below -> survives, weakly. No further rounds.
