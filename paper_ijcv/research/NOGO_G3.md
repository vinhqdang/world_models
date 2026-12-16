# NOGO_G3: physically irreducible spread (P3 oracle + Jacobian temperature) does not survive its GO/NO-GO

Date: 2026-12-16. Benchmark code: `research/bench_g3/` (criteria frozen in `bench_g3/prereg.txt` before any model
number was computed). Raw outputs: `bench_g3/out/gonogo.json`, `out/analyze.txt`, `out/posthoc.txt` (large `.npz` files
are git-ignored and can be regenerated). Compute used: about 4.6 single-thread process-hours, of which about 1.5 h
went to a first model queue that was discarded because of a target-parametrisation bug (linear extrapolation that was
not folded at the walls). That run is recorded here and was not used.

## Verdict

**NO-GO.** The pre-registered criterion N3 fires: the Jacobian spread estimator is off by more than 2x. A stronger
problem lies outside the pre-registered criteria. Every properly scored baseline *is* far from the physical spread,
so N1 and N2 do not fire, but forcing its spread onto the exact physical spread makes its proper score worse in every
seed. The physical spread is the wrong target for a model that is not already Bayes-accurate. For a model that is
Bayes-accurate, standard proper-score training already targets it. On novelty, the metric side was published between
August and November 2026 (CaliBench, PAWBench, Kernel Physics-IQ, SibPO).

## Setup (as pre-registered)

- Scene: 3 distinguishable discs (one per colour channel), r = 3 px, 48 x 48 box, elastic, frictionless. Binary
  rendering. K = 3 context frames with no collision in the context. H = 30 future frames. Train: 80k clips. Validation:
  1k (temperature tuning, using the single observed future only). Test: 300.
- P3 oracle: an exact uniform posterior over initial states whose rendered context reproduces every observed mask (a
  flat prior, factorised per ball, sampled by rejection). Joint samples are re-filtered by re-rendering the simulated
  context. 1000 samples per scene, pushed through the same simulator.
- Spread s_h = sqrt(trace Cov[6-D positions]). R_h = mean-scene model spread / mean-scene oracle spread. Valid
  horizons: those where the oracle spread is at least 0.5 px (h >= 5).

## Numbers

**Oracle (gate passed).** The mean spread is 0.20, 0.59, 1.25, 2.31, 4.12, 6.57 and 9.38 px at h = 1, 5, 10, 15, 20,
25 and 30. That is 47x growth, superlinear (finite-time Lyapunov regime from ball-ball collisions), and 0.32x the
uniform-over-box spread (29.7 px). The oracle energy score (ES) against the true future is 2.13 px.

**Learned baselines** (80k clips, 8k Adam steps, inputs = centroids, areas and the binary 10x10 patch of every
ball/frame, targets = residual from wall-folded linear extrapolation). R_h at h = 5, 10, 20 and 30:

| model (seeds) | R_h5 | R_h10 | R_h20 | R_h30 | max abs(R-1), valid h | ES (px) | val-tuned tau_h |
|---|---|---|---|---|---|---|---|
| Gaussian NLL (5) | 3.3 | 5.0-5.1 | 4.3-4.4 | 2.9 | 4.29-4.39 | 8.28-8.34 | 0.87-1.0 |
| Deep ensemble, 4 of 5 Gaussians (5 leave-one-out) | 3.3 | 5.1 | 4.4 | 2.9 | 4.38-4.41 | - | - |
| MDN, K = 8 (3) | 4.6-4.8 | 6.2-6.5 | 4.7 | 2.9 | 5.36-5.56 | 8.32-8.33 | 1.0-1.14 |
| Energy-score generator (3) | 5.9 | 7.8-8.2 | 5.0-5.1 | 3.1 | 6.84-7.23 | 8.46-8.47 | 1.0 |
| CVAE (3) | 3.2-3.5 | 3.7-4.0 | 2.9-3.0 | 2.5-2.7 | 2.71-3.06 | 8.84-8.86 | 0.9-1.5 |
| MSE ensemble, 4 of 5 members (5 leave-one-out) | 0.67-0.73 | 0.74-0.79 | 0.33-0.36 | 0.15-0.17 | 0.83-0.85 | 11.3 (single MSE) | - |
| Learned AR simulator + noise injection (3) | 42-45 | 98-106 | 133-137 | 129-137 | >130 (diverges) | 111-121 | - |
| True simulator + bootstrap centroid-error noise | 3.1 | 3.1 | 2.5 | 1.9 | 2.10 | 5.15 | - |
| True simulator + isotropic sigma tuned on validation (sigma = 0.1 px) | 3.3 | 3.3 | 2.6 | 2.0 | 2.33 | 5.14 | - |
| True simulator from N(oracle mean, oracle cov) (control) | 1.00 | 1.00 | 1.00 | 1.00 | 0.005 | - | - |

Scene-level Spearman(model spread, oracle spread) over valid horizons: 0.33 (Gaussian), 0.15-0.18 (MDN),
0.05-0.09 (ES generator), about 0 (CVAE), 0.67 (simulator + noise).

- **N1** (a proper baseline within 20% at all valid horizons for every seed): does not fire. All are 2.5-8x
  *over*-dispersed and seed-robust (the spread across seeds is under 5%).
- **N2** (a validation-tuned per-horizon temperature closes the gap): does not fire. The tuned tau_h is about 1 for
  Gaussian, MDN and the ES generator, and the spread-skill ratio is also about 1. The models' spread already equals
  *their own* error.
- **N3** (Jacobian estimator within 2x of the oracle): **fires.**

| estimator | R_h5 | R_h10 | R_h20 | R_h30 | max abs(log2 R), valid h |
|---|---|---|---|---|---|
| Learned-AR Jacobian, oracle t = 0 covariance (3 seeds) | 0.93 | 0.80-0.81 | 0.46-0.47 | 0.30-0.36 | 1.71 (3.3x) |
| Learned-AR Jacobian, empirical quantisation covariance (3) | 2.98 | 2.69 | 1.58-1.62 | 1.05-1.28 | 1.58 (3.0x) |
| True-simulator Jacobian (FD), oracle covariance (best case) | 1.10 | 1.02 | 1.21 | 2.01 | 1.006 (2.01x, borderline) |
| True-simulator Jacobian, empirical quantisation covariance | 3.51 | 4.02 | 5.45 | 9.13 | 3.19 (9.1x) |

The estimator works only with both the true simulator and the oracle posterior covariance, which removes its reason to
exist ("simulator-free"). The covariance from "known quantisation" (centroid error) overstates the pixel posterior by
2.6x at h = 1, because the full mask carries sub-pixel information. A learned dynamics Jacobian under-amplifies
collisions (0.3x at h = 30).

**Decisive extra test** (`posthoc.py`, diagonal-Gaussian moment approximation for both arms). The table compares each
model's ES at its own spread with its ES when the spread is rescaled per scene and horizon to the *exact* oracle
spread. This is a perfect G3 temperature.

| model | ES own spread | ES at physical spread | ES with oracle mean, own spread |
|---|---|---|---|
| Gaussian (5 seeds) | 8.29-8.35 | 9.17-9.22 (worse) | 4.15-4.18 |
| MDN (3) | 8.90-8.92 | 9.79-9.82 (worse) | 4.46-4.50 |
| ES generator (3) | 9.18-9.22 | 9.79-9.82 (worse) | 4.79-4.91 |
| CVAE (3) | 8.98-9.01 | 9.22-9.23 (worse) | 3.39-3.49 |
| True simulator + noise | 5.24 | 5.86 (worse) | 2.93 |
| Oracle (Gaussian approximation) | 2.21 | - | - |

The predictors' deficit is in the *mean*. Their mean error is about 11 px because the direct models do not learn
ball-ball collisions, and the AR model diverges. The spread around that mean is honest. Shrinking it to the physical
level makes the predictors overconfident.

## Why the method claim is dead (theory, classical)

In a procedural scene the P3 oracle *is* the Bayes posterior predictive p(future | context pixels) under the
data-generating prior. Every strictly proper scoring rule (log score, CRPS, energy score) is minimised in expectation
by exactly this distribution (Gneiting and Raftery 2007). So:

1. A model trained with a proper score on enough data from the true process already targets the "physically
   irreducible spread". No new objective is needed.
2. A model that has not reached it is miscalibrated relative to physics *because its mean is wrong*. Its correct
   predictive spread is then physics plus its own error, and that is what proper training and validation-tuned
   temperatures already give (tau about 1 above). Imposing the physical spread is harmful (table above).

The P3 oracle therefore separates "accuracy deficit" from "spread deficit", but the spread-skill / CRPS decomposition
used in ensemble weather forecasting already does this. A Jacobian temperature schedule has no regime where it beats a
validation-tuned temperature: it is worse when the model is inaccurate, and redundant when it is accurate.

## Novelty check (web search, 2026-12-16)

- CaliBench (Sadeghi et al., arXiv 2608.16829, Aug 2026): physically calibrated stochastic outcomes of video world
  models, Galton boards included, with closed-form reference distributions and total variation (TV) distance.
- PAWBench (Pu et al., arXiv 2608.27345, Aug 2026): "probabilistic alignment" over 50 scenarios, 25 of them with
  analytic references.
- Kernel Physics-IQ (Li and Wang, arXiv 2611.25632, Nov 2026): Physics-IQ rewards collapse, and a two-sample kernel
  score fixes it. This is the "scored against one future" gap stated in GAPS.md G3.
- SibPO (Li et al., arXiv 2611.24512, Nov 2026): a proper post-training objective for outcome frequencies.
- Rout, Haber and Gaudreault (arXiv 2508.01101): physically consistent initial-condition perturbations, scored with
  CRPS.
- HAUWM (Wan et al., ICLR 2026): horizon-calibrated uncertainty for world models.
- Certified World Models [85]: Jacobian/Lyapunov horizons.
- Ephrati and Woodfield (arXiv 2508.21664) and Pacchiardi et al. (arXiv 2112.08217): CRPS- and energy-score-trained
  generators on chaotic Lorenz systems.

## What survives (small)

- The P3 oracle, an exact pixel-posterior push-forward, as a *continuous, horizon-resolved* reference distribution for
  procedural scenes. It complements the discrete closed-form outcomes of CaliBench and PAWBench, and it is a benchmark
  component, not a method. Two findings come with it: (a) the oracle spread here is well approximated by a Gaussian
  posterior pushed through the true dynamics (R = 1.00), and (b) centroid-based "quantisation" covariances overstate
  the pixel posterior about 2.6x. Neither carries an IJCV paper alone.
- The diagnostic "excess spread = accuracy deficit, not physics" (ES with oracle mean vs. own mean) could be an
  evaluation section in another direction's paper.

## Caveats

- Track-level (state) predictors with pixel-patch inputs were used, not pixel generators. The argument above is
  representation-free. A pixel diffusion model would also be judged against the same posterior predictive.
- The learned models are weak in the mean (they do not learn collisions in 8k steps). Better models move toward the
  oracle by the proper-score argument. They do not open a gap for a spread-specific method.
- The learned AR simulator diverged in rollouts (one-step error 0.52 px on true states). Its Jacobian numbers are
  therefore pessimistic. The true-simulator Jacobian (best case) is still borderline 2.01x at h = 30.
