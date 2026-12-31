# Follow-up (frozen before results): does plain mixing match the 20-episode hand calibration?
Fresh goals: split dev2, RNG id 4, 100 pairs per split, same construction, planner, network, 20k updates, model seed 100.
Same first 20 NOISY episodes for all arms.
K  = linear hand model (20 noisy eps) + expert puck model A (as in diag.py)
M1 = EXPERT(3000) + 20 noisy, plain concatenation (absolute input, one network)
M2 = same, noisy windows repeated so they are half of the training samples
M3 = 20 noisy episodes only
A  = EXPERT only (reference)
Decision on SHIFTED: STOP if max(M1,M2,M3) >= K - 10 points, or if K < 60%. Otherwise go to novelty reading.
One seed: a screen, not evidence.
