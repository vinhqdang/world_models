# Which JEPA world-model problem has a real gap? (fixed before any measurement)

Aim: choose the next research problem from measured gaps. One small public model, one environment, five problems, the same yardstick.
Model: official LeWM Push-T checkpoint (quentinll/lewm-pusht, 15M parameters). Simulator: stable-worldmodel Push-T. Starts and actions:
DINO-WM `pusht_noise` trajectories (the source of the training set). Frozen model, CPU only.

## Conventions
- One model step = 5 environment steps. Context = 3 frames and their action blocks. Actions are z-scored with training statistics; images
  224 px with ImageNet normalisation, as in the official evaluation code.
- Readout: a probe from the encoded latent to agent position, block position and block angle (cos, sin). Trained on encoded latents of real
  frames from episodes not used for testing. The same probe reads encoded and predicted latents.
- Main quantity: error of the block position in pixels of the 512 px board.
- ceiling = probe on the encoded TRUE future frame. model = probe on the PREDICTED latent. simple = a trivial rule, given below.
- recovered share s = (E_simple - E_model) / (E_simple - E_ceiling). gap = 1 - s.

## Validity checks (all must pass, otherwise stop and repair)
V1 the simulator reproduces recorded trajectories (median block error below 2 px after 5 model steps) and recorded video frames;
V2 one-step predicted latents are at least 3 times closer (mean squared error) to the true next latent than the current latent is;
V3 probe error on held-out encoded frames is below 10 px (median) for the block position.

## Problems
P1 Long rollouts. Horizons 1, 2, 5, 10 model steps, starts where the block moves at least 20 px. simple = block stays still.
P2 Small change, different outcome. Pairs with the same context and actions shifted by a small constant offset (at most 10 px in the target
   position), such that the block moves more than 20 px in one and less than 2 px in the other after at most 5 steps.
   Score: share of pairs with both outcomes right (threshold 10 px on the predicted displacement); chance 25%.
   ceiling = the same score with encoded true frames. simple = simulator started from the state the probe reads from the CONTEXT latent; it shows
   whether the deciding information is in the latent. Control pairs: same size of offset, both outcomes equal. gap = (ceiling - model) / ceiling.
P3 Knowing when it is wrong. Rank 5-step rollouts by final block error (worst 20% = failures). Signals without truth: disagreement across epoch
   checkpoints (latenthorizon/lewm-pusht-pymunk) if loadable, sensitivity of the prediction to small latent noise, distance of the latent to
   training latents. simple = norm of the actions, and predicted block displacement. Score AUROC; gap = 1 - (best AUROC - 0.5) / 0.5.
P4 Object out of view. The block is hidden (background colour) in the last 1 or 2 context frames. simple = block at its last visible place.
   ceiling = the model with the block visible. Error at horizons 1 and 5.
P5 Changed look, same physics. Agent colour, block colour, background colour, one at a time. Error at horizon 5.
   ceiling = the same rollouts with the standard look. simple = block stays still.

## Reading
- A problem is a candidate when its gap is at least 0.3 with a bootstrap 95% interval (over starts, clustered by episode) above 0.15.
- Among candidates, prefer the one with the least direct prior work. Known crowded areas: long-horizon planning and hidden dynamics.
- One model and one environment: a gap here is a reason to continue, not a finding. The next step for the chosen problem is a cheap-fix test (does more
  data, a longer context or plain fine-tuning close it?) and a second model. Four earlier ideas died because a trivial baseline sufficed.
- All five are reported.
