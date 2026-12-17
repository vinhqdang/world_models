# NOGO_G4: exposure-integrated world models and the blur-kinematics consistency metric do not pass their GO/NO-GO

Date: 2026-12-17. Benchmark code: `research/bench_g4/`. The criteria were frozen in `bench_g4/prereg.txt` before any
model or metric number existed. Raw outputs: `bench_g4/out/analyze.txt` (method claim), `out/bkc_synth.json` and
`out/bkc_synth_strict.json` (metric on synthetic data), `out/analyze_real.txt` and `out/bkc_real_*.json` (metric on
real and generated video), `out/val_blur.txt` (blur-estimator validation). The data (`out/data.npz`, 56 MB) and the
downloaded videos (`bench_g4/ext/`, 2.3 GB) are not for the repository.

## Verdict

**NO-GO on both claims.**

- **(A) Method claim, killed.** Under the pre-registered test, the exposure-integrated (EI) world model wins on none
  of the 7 S2 tests. The plain frame-predictive baseline B0 matches or beats it on every one of them. B0 is not told
  the duty cycle, and in S1 it never saw any duty cycle other than 0.5. It still does not degrade under a duty-cycle
  shift. The two context frames already show the blur, and B0 carries that appearance forward. Blur is a second-order
  term in pixel loss, and a 2-frame supervised CNN identifies velocity better than any latent probe. G1 to G3 died the
  same way: the trivial baseline already does the job, and a single seed would have shown a spurious win.
- **(B) Metric claim, killed.** Three things fail. On synthetic data, BKC does no better than the blur-length
  statistic alone, and it breaks under noise. On real data, blur is undetectable in 70 to 88% of the generated clips
  and in 80% of the real Physics-IQ clips. BKC does not separate real from generated clips: AUROC is 0.38 for
  Cosmos3-Super and 0.48 for Kandinsky-WM, against the 0.7 threshold.
- **Novelty.** Nominally intact: no exposure-integrated world model and no blur-kinematics metric for generated video
  was found. It is thin, though. Neural-ODE exposure integration inside dynamic 3DGS (MoBGS, Deblur4DGS, CoMoGaussian)
  and interval-mean blur models (PickMoment, NeurIPS 2026; blur2vid, arXiv 2512.19817) are the same mechanism.
  Since nothing survives the benchmark, novelty does not rescue the direction.

## (A) Method claim

**Setup (as pre-registered).**

- Scene: 1 ball, r = 3 px, 32x32 box, per-clip gravity g ~ U[0.05, 0.2] px/frame^2, restitution 0.9.
- Rendering: frames rendered as linear exposure integrals over [k, k+tau], 32 temporal supersamples, noise 0.02.
  Context is 2 frames.
- Training: 20k clips, 3000 Adam steps, batch 64.
- Models: identical encoder, latent (16) and MLP decoder. EI has a latent ODE, and its decoder renders sharp frames,
  quadrature-averaged over the exposure (M = 6). B0 is a discrete transition that renders the blurry frame directly
  (in S2 this is baseline (iii), the augmentation baseline). BC is B0 conditioned on tau (baseline (ii)). CNNv is
  baseline (iv).
- Settings: S1 trains at tau = 0.5 only. S2 trains at tau in {0.25, 0.5, 1}, tested at held-out 0.1 and 0.75.
- Seeds: 3 seeds per model, except EI-S1 (see the deviations).

**S2 (decisional). Mean ± SD over 3 seeds.**

| metric | test tau | EI | B0 (aug., no tau) | BC (tau-cond.) | EI wins? |
|---|---|---|---|---|---|
| M1 frame MSE h=1..10 (x1e-3) | 0.1 (OOD) | 6.58 ± 0.10 | **6.37 ± 0.01** | 7.00 ± 0.17 | no (worse) |
| | 0.75 (OOD) | 6.22 ± 0.06 | 6.25 ± 0.01 | 6.40 ± 0.02 | no (0.5% better) |
| | 0.5 (ID) | 6.24 ± 0.06 | 6.30 ± 0.00 | 6.53 ± 0.01 | (ID check ok) |
| M2 centroid err h=21..30 (px) | 0.1 / 0.5 / 0.75 | 10.1 / 10.2 / 10.3 ± 0.4 | **9.4 / 9.4 / 9.4 ± 1.5** | 10.2 ± 3.0 | no |
| M3 velocity probe RMSE (px/frame), 256 labels | 0.1 | 0.639 ± 0.046 | **0.610 ± 0.042** | 0.641 ± 0.023 | no |
| | 0.75 | 0.608 ± 0.047 | **0.585 ± 0.055** | 0.637 ± 0.034 | no |
| CNNv 2-frame, 256 labels / 20k labels | 0.1 | 0.694 / **0.448** | | | |
| | 0.75 | 0.673 / **0.294** | | | |

The pre-registered decision, A-GO = False, comes from `analyze.py`.

**S1 (non-decisional, as pre-registered).** Training was at tau = 0.5 only, so B0 has never seen another duty cycle.

| M1 (x1e-3) | 0.1 | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|
| EI seed 0 | 6.51 | 6.28 | 6.21 | 6.39 | 6.69 |
| EI seed 2 (partial log, see the deviations) | 6.60 | 6.37 | 6.29 | n/a | n/a |
| B0 (3 seeds) | 6.17 ± 0.11 | 6.17 ± 0.11 | 6.18 ± 0.10 | 6.18 ± 0.10 | 6.19 ± 0.11 |

The case that should have favoured EI by construction goes the other way. B0 is flat across tau, while EI degrades
by 5 to 8% at tau 0.1 and 1.0. The duty cycle is visible in the context frames, so "B0 cannot know tau" was a false
premise. The 1-frame speed CNN trained at tau = 0.5 does break under the shift: RMSE 0.34 at 0.5, 1.04 at 0.1 and
1.03 at 1.0. With the duty cycle as an input it gives 0.81, 0.60 and 0.35 at tau 0.1, 0.5 and 1.0. Motion-from-blur
from one frame needs the shutter, but that is classical and is not a world-model result.

**Other diagnostics.**

- **Short horizon.** Mean centroid error over h = 1..5 is 0.45 to 0.56 px for every model in S2, with no ordering.
- **Long horizon.** M2 is about 9 to 10 px for everyone, roughly the mean distance between two random positions in
  the free 26 px box. All the models lose the ball within 20 frames (bounces), so this test is uninformative rather
  than a tie.
- **Acceleration.** The g-probe R^2 is below 0 for every model. This was predicted analytically. Over the exposure,
  the time-averaged position differs from the mid-exposure position by a·tau^2/24, which is at most 0.008 px here.
  Acceleration from 1 to 2 blurred frames is not identifiable at realistic g/frame^2. The "acceleration from blur
  asymmetry" sub-claim in GAPS.md is physically empty at these scales.
- **Single-seed trap.** Seed 0 alone would have reported EI beating B0 by 9% on M2 (9.82 vs 10.83 px, BC 13.66) and
  by 11% on M3 (0.566 vs 0.638). Over 3 seeds, both reverse. B0's seed SD on M2 is 1.5 px.

## (B) Metric claim

**B1, synthetic data (400 clips per class, 16 frames, tau ~ U[0.25, 1]).** The estimator is
L = sqrt(12(lambda_max − lambda_min)) of the intensity covariance, and displacement d comes from centroids. The clip
score is MAD/median of rho = L/d. The table gives the AUROC of each inconsistent class against consistent clips.

| condition | L rel. err (median) | frame-wise speed mismatch: BKC / L-only / d-only | blur from const. velocity: BKC / L-only | blur rotated 90°: BKC / BKC+direction (exploratory) | constant x0.5/x2 mismatch: BKC |
|---|---|---|---|---|---|
| clean | 6% | 0.79 / 0.79 / 0.50 | 0.59 / 0.33 | 0.48 / 0.93 | 0.42 |
| noise sigma 0.05 | 142% | 0.47 / 0.51 / 0.52 | 0.52 / 0.52 | 0.49 / 0.68 | 0.44 |
| gamma 1/2.2 | 64% | 0.85 / 0.86 / 0.51 | 0.61 / 0.34 | 0.49 / 1.00 | 0.45 |
| r = 1.5 px | 6% | 0.83 / 0.83 / 0.52 | 0.60 / 0.37 | 0.48 / 0.96 | 0.47 |

- **Pre-registered test.** BKC must beat both L-only and d-only by at least 0.05 in 3 of 4 conditions. It fails: it
  ties L-only on speed mismatch. On constant-velocity blur, the flipped L-only score (0.63 to 0.67) beats BKC.
- **Undetectable by construction.** A constant blur/motion scaling is indistinguishable from a different shutter
  unless tau is known. Without a known tau, BKC cannot see the commonest failure, a globally wrong amount of blur.
- **Post hoc strict frame selection** (d > 1 and L > 1 px) does not help (`bkc_synth_strict.json`).
- **What survives is the direction check.** Blur axis against the displacement direction gives AUROC 0.93 to 1.00 on
  rot90, but this check is classical.

**B2, real vs generated (data obtained).**

- Data: Physics-IQ real test continuations (public GCS bucket, 30 fps, 4K) and released Physics-IQ-Verified
  continuations of Cosmos3-Super (HF `deepkyu/cosmos3-physicsiq-verified-i2v-prompt-upsampling`, run_0, 720p 24 fps)
  and Kandinsky-WM 1.0 (HF `Messimm/Kandinsky-WM-1.0-Physics-IQ-Verified`, seed 32768, 464p 24 fps). The same 66
  scenario ids were used for each (every third take-1 id).
- Pipeline: 360p gray, inverse sRGB, Farneback flow, and an edge-ramp blur-length estimator.
- Estimator validation: the first estimator (gradient isotropy) failed validation on real frames. The edge-ramp
  estimator replaced it before any real or generated BKC value was seen. Re-blurring real frames by a known line
  kernel gives the edge-ramp estimator a valid estimate on 67% of patches and Spearman 0.38 with the true length.
  Median estimates are 0.3, 1.1, 3.6, 6.3 and 5.8 px for true lengths 0, 2, 4, 8 and 12. It is weak, and no better
  ground-truth-free estimator was available at this budget.

| set | clips with motion | blur detectable (median L ≥ 1 px) | median L | median d | median rho |
|---|---|---|---|---|---|
| real Physics-IQ | 51/66 | **20%** | 0.08 px | 2.4 px | 0.02 |
| Cosmos3-Super | 57/66 | **12%** | 0.00 px | 2.6 px | 0.00 |
| Kandinsky-WM 1.0 | 61/66 | **30%** | 0.31 px | 2.8 px | 0.10 |

| AUROC generated vs real (score high = generated) | Cosmos3 | Kandinsky |
|---|---|---|
| BKC (pre-registered) | **0.375** | **0.476** |
| L dispersion | 0.393 | 0.475 |
| d dispersion (motion only) | 0.614 | 0.706 |
| median displacement | 0.490 | 0.557 |

Both kill conditions fire: AUROC is below 0.7, and blur is undetectable in more than half of the clips. Even the best
post hoc direction of any blur statistic stays at 0.64 or below. The real reference was filmed with short exposures
(median rho 0.02), so this benchmark contains no blur to be consistent with. A generator that renders no blur is, on
this data, as "physical" as the camera.

## Deviations (dated, all 2026-12-16 to 2026-12-17)

1. **Training-loss fix.** The v1 models (4 EI runs) sat on the predict-background plateau, with loss 0.0245 at 750
   steps. They were stopped, and their logs are in `out/discarded_v1/`. Version 2 adds a decoder bias initialised to
   −4 and a foreground-weighted MSE (weight 10 where target > 0.05), identical for every model. This was checked on a
   1000-step B0/EI pilot (`out/pilot_*.txt`) before the main queue. The pilot showed only training losses and one B0
   test line. No EI-vs-B comparison had been seen.
2. **EI-S1 seeds 1 and 2 lost.** A container restart killed both near the end. Seed 2 had already printed M1 at tau
   0.1, 0.25 and 0.5, and those values are used above. They were not rerun because of the compute budget. S1 is
   non-decisional by pre-registration.
3. **B1 inconsistency classes.** The pre-registered "scaled by 0.5 or 2" was run both as a clip-constant scale
   (undetectable by construction) and as a per-frame scale. The direction-aware score is exploratory.
4. **B2 estimator.** The isotropy blur estimator was replaced by the edge-ramp estimator after it failed validation,
   before any B2 statistic was seen.
5. **Download size.** The download came to 2.3 GB, against the planned ≤ 2 GB, because the Cosmos3 clips are larger
   than listed.
6. **Compute.** About 7.0 single-thread process-hours against the 6 h budget. That is 4.75 h of completed training,
   about 1.0 h in the two lost EI runs, 0.5 h of discarded v1 runs and pilots, 0.6 h of real-video analysis, and
   0.15 h of simulation.

## What survives (for the record, not as a paper)

- A negative measurement: on Physics-IQ, neither the real camera nor two current generators produce measurable motion
  blur at 360p. A blur-consistency metric has nothing to measure on this benchmark. A benchmark would first need to be
  shot with long exposures.
- The analytic point: acceleration is not identifiable from the blur of 1 to 2 frames (offset a·tau^2/24).
- The direction-alignment check (blur axis against the motion direction) works on clean synthetic data. It is
  classical and cheap, and it is not a contribution.

## Novelty sources checked (2026-12-16)

- blur2vid (arXiv 2512.19817, TOG 2025)
- PickMoment (NeurIPS 2026)
- MoBGS (arXiv 2504.15122, AAAI 2026)
- Deblur4DGS (arXiv 2412.06424)
- CoMoGaussian (arXiv 2503.05332)
- shutter-speed-controllable T2V (arXiv 2511.17844)
- DeltaCam (arXiv 2605.25266)
- motion-consistency metrics FVMD (2407.16124), direct motion models (2505.00209), VMBench (ICCV 2025) and
  artifact-aware evaluation (2601.20297)
- AI-video detection with motion cues (2607.00948)

None measures blur-kinematics consistency of generated video, and none puts an exposure integral inside a world model.
