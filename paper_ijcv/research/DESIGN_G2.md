# Design: pi-gauge world models (pi-WM) and the similarity-orbit defect (SOD) (G2, v2)

Date: 2026-12-16 (v2; v1 of the same date is in git history, commit a0f93f4). Status: **not frozen. Recommendation:
do not run the kill test of this design; abandon pi-WM as the method of G2** (Section 0). Builds on `GAPS.md` G2, `LITREVIEW.md`,
the G1 post-mortem (`results/kill/KILL.md`, `notes.md`) and the referee report `research/REVIEW_design_G2.md`. All v2
measurements come from `research/bench_g2/` (v2 scripts: `data2.py`, `train2.py`, `ev2.py`, `eval2.py`, `analyze2.py`,
`sod2.py`, `gauge2.py`, `noise_sweep.py`, `noise_eval.py`, `pixel_gauge.py`, `mj_render.py`, `mj_merge.py`,
`mj_finalize.py`, `decide.py`, `test_decide.py`; outputs in `bench_g2/results2/`). Every changed number or rule since v1
is recorded in `research/DEVIATIONS_G2.md` with what had been seen when it changed.

---

## 0. Verdict of the v2 benchmark (read this first)

The v2 benchmark was run to settle review item B-1 before any criterion was rewritten. It settles more than B-1.

1. **v1's pi-WM numbers came from a lucky training run.** The committed v1 script reproduces v1 bit for bit
   (final loss 1.19590, ID error 0.369), but the same script and data with training seed 1 gives ID 0.984, and
   the v1 script on the v2 data draw gives 1.006. Over 11 measured pi-WM trainings (10 at 6000 steps: v1 code seeds 0, 1;
   v1 code on the v2 data; v2: seeds 0, 1, 2 at ID 0.987, 1.039, 0.983; lr 3e-4: seeds 0, 1; contact-gated residual:
   seeds 0-2; one at 24 000 steps), exactly one (v1 seed 0) leaves a training plateau at ID ~1.0 radii. The oracle-gauge O, calibrated-metric B4
   and calibrated-Froude B5 models, which share pi-WM's hard-coded gravity, sit on the same plateau (O and B4 on all three
   v2 seeds, ID 0.97-1.04; B5 on two of three, 0.74 on seed 2), and so does A3 (learned gravity in the pi gauge) on seeds 1
   and 2. Run to 24 000 steps, pi-WM goes
   from 1.28 (6k) to 0.85 (12k) and then **diverges** (7.2 at 24k); B4 diverges too (NaN). The plateau is a
   contact-learning failure of the hard-coded-gravity substep models (Section 10.2), not a property of the gauge.
2. **Test-time striding (B-1) and longer training (S-5) remove the extrapolation gap that v1 reported.** The
   gauge-conditioned baseline A2 run on the canonicalised clip (stride 2 when the estimated T* > 3.5 frames, zoom to
   r_px = 3.7; rule fixed before any model was evaluated) goes at F+ from 1.88 to 0.56 radii (6k steps, 3 seeds); trained for
   24k steps it reaches ID 0.229, F+ 0.274, L+ 0.321, Z- 0.370, lower than every pi-WM run ever measured, including the
   lucky one (ID 0.368, F+ 0.375, L+ 0.361, Z- 0.500).
3. **What survives.** (a) The gauge itself: a classical, exactly equivariant canonicaliser read from gravity and object size
   is what carries extrapolation, whether it is used to normalise (pi-WM), to condition (A2) or to resample the clip at
   test time (TTS); TTS with that gauge also improves unconditioned models (A0-aug at F+: 1.74 -> 1.31; at Z-: 1.14 -> 0.79;
   3 seeds).
   (b) The gauge-error law (Prop. 2(c)) and the measured noise law of the gauge (Step 0c: linear in tracker noise; the v2
   estimator holds the 2% requirement up to 3x the clean-render noise at r_px >= 3.7, not at r_px = 1.5). (c) The
   two-shift reduction (C1) with its corollary that calibration without similarity fails only along physical size
   (B4 at L-: 1.49 against 1.04 at Z-, 3 seeds). (d) SOD on test-camera clips predicts the *extrapolation gap* (Spearman
   0.88; ID error: -0.19) and adds information beyond ID error (partial Spearman 0.85, 90% CI 0.76-0.89), but it fails the
   pre-set ranking test of total shifted error (0.56 < 0.6, CI 0.40-0.71; 139 checkpoints; Section 10.5).
4. **Decision function on the benchmark** (dry run of `bench_g2/decide.py` with the benchmark as input, Section 8.6):
   headline **INVALID** (the positive control O fails P1 at F+ in the plateau regime: a pipeline/training fault, not a
   scientific outcome); with that control waived, **INCONCLUSIVE** (model gate: E_ID(pi-WM) = 1.00 > 0.6, 3 seeds); with the model
   gate waived as well, **KILL** (P4 fails at every condition against A2-ttsz, and P5 fails). For pi-WM's best case
   (the v1 lucky weights against the 3-seed 6k baselines) the headline would be M3 (P2 ratios 0.53 / 0.54): the claim
   depends entirely on the training lottery and on the 6k budget, and the 24k baseline (one seed) removes it.

**Recommendation: do not freeze and do not run the kill test of v2. Abandon pi-WM (a normalised world model) as the
method claim of G2.** A narrower follow-up (G2', not designed here) could study test-time *physical canonicalisation*
(the gauge as a plug-in for any conditioned or pretrained predictor) with SOD-gap as its diagnostic, but its novelty over
canonicalisation (Kaba et al. 2023), Wang-Walters-Yu's magnitude normalisation (2021) and gravity rulers is thin, and it
should be judged as a new idea with its own review, not as a rescue of G2. If the team nevertheless wants one more G2
iteration, Section 8 is the corrected kill test, and Section 10.8 its budget; it must first pass the trainability gate
of 8.3 (pi-WM reaches ID <= 0.6 on 3 of 3 seeds without divergence), which no recipe tried here does.

---

## Changelog v1 -> v2: every review item

Legend: **fixed** (design and code changed), **measured** (answered with new data), **rejected** (with reason),
**moot** (made irrelevant by the verdict but fixed anyway so that the design is complete).

| Item | Review point (short) | v2 resolution | Where |
|---|---|---|---|
| B-1 | No test-time-striding (TTS) baseline; P2/K1 untested | **Measured and fixed.** TTS, TTS-long and TTS-zoom (canonicalisation) variants of every uncalibrated and SI-calibrated model; pre-fixed rule b = 2 iff T_hat > 3.5, zoom a = 3.7 / r_hat, cubic spline through the last 3 strided context frames and the strided predictions; exact actions (test clips have an 11-frame time-reversed pre-context and even-frame impulses). TTS joins U and Cal. Result (3 seeds): against typical pi-WM, TTS baselines win at every condition; against pi-WM's best case they remove about half of v1's F+ margin at 6k (ratio 0.29 -> 0.53) and all of it at 24k (Section 0, 10.3). | 5.1, 6.1, 10.3, `ev2.py`, `data2.py` |
| B-2 | P5 passed by ID error; zoo clustered; wrong clips | **Fixed and measured.** SOD on test-camera clips through the label-free canonicalising transform; noise re-injection for a < 1; P5'(i) Spearman(SOD, X) >= 0.6 and (ii) partial Spearman given ID validation error >= 0.3 with 90% method-block-bootstrap lower bound > 0; zoo of 139 checkpoints of 24 method variants (3 checkpoints, up to 3 seeds, lr and gate variants, wide models); within-non-equivariant statistics reported. Result: (i) 0.56 FAIL, (ii) 0.85 PASS; SOD vs gap 0.88. | 3.7, 8.4, 10.5, `sod2.py` |
| B-3 | Outcome table not total; optional redraw | **Fixed.** `decide.py` maps every input vector (2^5 x 3^10 = 1 889 568) to exactly one headline; `test_decide.py` enumerates them all and checks monotonicity and reachability; no redraw (INC withholds a claim, no second draw); K3 has no "bug hunt" clause. | 8.5, `decide.py` |
| B-4 | E2 not rendered; "3-D" | **Fixed.** E2 is now rendered with MuJoCo EGL (96 px, 8x MSAA) and tracked from pixels, with the box measured from the wall/floor pixels; relabelled "planar MuJoCo scene, rendered, sliding ball" (no "3-D", no "rolling"); gates re-derived from the rendered numbers (gauge ok 0.65-0.91 and median error 1.2-2.3% on gated conditions: v1's synthetic-noise 0.84-0.97 / 0.2-1.7% were optimistic). | 6.3, 10.6, `mj_render.py` |
| S-1 | Prior art; over-claims | **Fixed.** Canonicalisation (Kaba et al. ICML 2023; Puny et al. ICLR 2022), Lie-derivative equivariance error (Gruver et al. ICLR 2023), Wang-Walters-Yu ICLR 2021 checked in full text: they *do* use a coupled space-time-magnitude scaling (w -> lambda w(lambda x, lambda^2 t)) and a data-derived MinMax magnitude normalisation, so v1's delta was overstated. Prop. 3 relabelled "triangle inequality"; "new metric" withdrawn. | 2, 4 |
| S-2 | No wide-training reference | **Measured.** A0w, A2w, B3w trained on log-uniform [0.4, 2.5] in each factor (seed 0); zoom range of the "augp" augmentation widened to [0.25, 4]. Coverage helps the calibrated model most (B3w ID 0.65, F+ 0.66) but none of the wide models beats 6k A2-ttsz at the shifts. | 5.1, 10.3 |
| S-3 | B3/B4 not the strongest calibrated models | **Fixed and measured.** B5 = calibrated Froude (tracked radius as length unit, T* = f sqrt((r_hat/s)/g)) added; P3 now "pi-WM beats SI-unit calibrated models along size", P3b "parity with B5". B5 sits on the same plateau as pi-WM (ratio 0.99-1.04 at every condition). | 5.1, 8.4 |
| S-4 | Gravity prior vs normalisation; A2/B3 weaker augmentation | **Measured.** A3 (pi gauge, learned gravity) at seed 0: ID 0.78, flat (0.69-0.90): better than plateau pi-WM, worse than A2. A2p/B3p get the same "augp" augmentation (zoom [0.25, 4] plus x1.5/x2 spline upsampling) as A0-aug+ (A0augp). | 5.1, 10.2 |
| S-5 | 6000 steps unconverged | **Measured; decisive.** 24k steps: A2 ID 0.484 -> 0.229, A0-aug 0.736 -> 0.325, pi-WM diverges (7.2), B4 diverges (NaN). | 10.4 |
| S-6 | Seed variance unmeasured; thresholds tuned | **Measured and fixed.** 3 training seeds for pi, O, A3, B5, B4, A0-aug, A2, B3, P1, P2 (baseline seed sd 0.01-0.09 radii; pi-WM bimodal, 1 escape in 11 runs); criteria now decided by 90% hierarchical bootstrap intervals (contexts paired across methods, seeds resampled), PASS/FAIL/INC; v1 effect-size thresholds (1.3, 1.1, 0.7) kept as set before any v2 number; the two tuned additive constants removed (DEVIATIONS D-7). | 7, 8.4 |
| S-7 | Excess definition decides an outcome | **Fixed.** X_c = median_i (e_i(M) - e_i(R-sim)) (paired); linear, quadrature and raw-E versions reported as a robustness line (they agree on the worst P1 condition in the benchmark). | 7, 10.2 |
| S-8 | Medians hide abstentions | **Fixed.** p90 per condition and flagged fraction reported; fallback (T* = 2.5) kept but its error counted (F- flagged 16-18%). | 7, 10.2 |
| S-9 | NC2 confounded; NC3 unusable; G5 tautological | **Fixed (design) and measured.** NC2 uses O on E1d: L-degradation present and F-degradation absent, each judged against P1's bound; NC3 dropped ("one non-similar control"); G5 redefined on transformed, re-rendered clips with independent noise (not yet implemented). Measured: O on E1d is *not* flat along F (X ratio 0.25 at F-, 1.65 at F+), so E1d's test law is non-stationary in T* (C6) and NC2 is uninterpretable until E1d uses fixed-Froude-length contexts. | 8.2, 10.7 |
| S-10 | No vision content; noise fixed | **Measured.** Step 0c noise sweep (x1, x3, x10): the v1 estimator fails at x3 (F+ 8.5%, Z- 11%); new v2 estimator (geometric free-flight segments + noise-adaptive fallback) holds 1.3% at F+ x3. Model-level: best-case pi-WM stops beating the best baseline at x3 for r_px = 1.48 and at x10 for r_px = 3.7. Step 0b pixel gate: a learned crop localiser + classical fit passes (0.06-0.24% at ID/Z+/L+); an end-to-end CNN gauge head fails by 10x (2.7% ID, 11% Z+, 19% L+). Box measured from pixels in E2. Actions stated as px/frame (calibrated interface for controllers). | 3.2, 8.1, 10.1, 10.6 |
| S-11 | SOD hides noise; cannot see finer time bases | **Fixed with stated limit.** SOD on test-camera clips reaches finer-than-training time bases (F+ and L+ clips are strided into range); noise re-injection for zoom-out; zoom-in cannot remove noise (equivariant models have SOD = 0 exactly at Z-/L-), stated. | 3.7 |
| S-12 | L- provenance; reproducibility | **Fixed.** `gauge_check.py` uses lambda = 0.4 and keeps lambda = 0.25 as a reported row; `DEVIATIONS_G2.md` records D-1 to D-7; every v2 table is produced by a committed script from fixed data seeds (2000/2100/2200 for E1/E1d/wide, 31/41/42 for E2, 4242 noise, 12345 bootstrap) and training seeds; v1 reproduced bit for bit. | 10, DEVIATIONS |
| M-1 | A1 not a competitor | **Fixed.** A1 moved to ablations, not in U. | 5.1 |
| M-2 | Train/test window mismatch | **Stated.** Test contexts start at a fresh state with one context impulse; training windows start anywhere in 2x episodes with 3 impulses; equal for all methods. | 6.1 |
| M-3 | Inconsistent gauge-ok values | **Fixed.** All gauge numbers regenerated by `gauge_check.py` / `data2.py`. | 10.1 |
| M-4 | Caches built before LS refinement | **Fixed.** All v2 caches built with the committed estimator. | 10 |
| M-5 | SOD perception floor asserted | **Measured.** SOD of the equivariant-by-construction models on test clips: 0.04-0.09 radii at Z+/F+/L+ (the floor), 0 at Z-/L-. | 10.5 |
| M-6 | Stationarity check | **Fixed.** G6 automatic (E2 realised tau_l 2.58-2.62 on gated conditions). | 8.1 |
| M-7 | "Rolling ball" | **Fixed.** "Sliding ball, no rotational DOF, heavily damped contacts". | 6.3 |
| M-8 | Commit decision code first | **Fixed.** `decide.py` + test exist and were run on the benchmark (8.6). | 8.5 |
| M-9 | Pixel SOD and noise | **Stated** with S-11. | 3.7 |
| A-1 | Per-seed vs averaged | Seed-averaged for every method, pi-WM included; intervals hierarchical. | 7 |
| A-2 | lr for E1d/E2 | Per-method lr selected on E1 D_val, reused. | 8 |
| A-3 | Steps x 2 for whom | No "steps x 2" fix exists any more (no redraw). | 8.3 |
| A-4 | A0-aug+ spec | Time factor u in {1/2, 1, 3/2, 2} with p {.3, .3, .2, .2}; target and context spline-upsampled together; impulse after frame k -> after frame u k (integer because impulses are on even frames), magnitude / u; gauge/calibration metadata scaled; effective T* up to 7 frames. | 5.1, `train2.py` |
| A-5 | P2x4 | Dropped (wide references answer the coverage question better). | 5.1 |
| A-6 | D_sod placement and members | SOD on the test clips themselves; zoo = every saved checkpoint (1.5k/3k/6k, 12k/24k) of every trained method and seed. | 3.7 |
| A-7 | SOD aggregation | Per model: mean over Z-, Z+, F+, L-, L+ of the median per-context SOD; X likewise; no clip needed (medians). | 3.7 |
| A-8 | E2 tracker details | Colour weights, coverage-based box edges, box from every third context frame (median), symmetric fill of a missing edge, unrecoverable boxes kept (error counted). | 6.3 |
| A-9 | E2 launch rounding | tau_l ~ U[2.4, 2.8] with stochastic rounding to frames of the context-end parity. | 6.3 |
| A-10 | Fallback | T* = 2.5 for pi-WM and the TTS rule (b = 1 then); A2 receives the same fallback gauge; O and B5 never fall back. | 3.2 |
| A-11 | Floors | R-sim from the tracked context with true gauge, true e, geometry (and drag on E1d); E2 floor not in any criterion. | 7 |
| A-12 | Bootstrap structure | Contexts resampled jointly across methods, seeds resampled per method, 1000 reps. | 7 |
| A-13 | G3 at 2.1% | Gates are mechanical; a gate failure is INVALID (rerun the whole pipeline after a recorded fix), no knob. | 8.1 |
| A-14 | Camera roll | Upright camera assumed (gravity along image y); stated in S2. | 4 |
| A-15 | Frames per context | Error is per context (RMS over its own N = ceil(8 T*) frames), then median. | 7 |

---

## 1. Problem statement and corrections (unchanged in substance; relabelled)

An action-conditioned world model reads a K-frame clip of a gravity-driven rigid scene and predicts the future track
(full study: frames). Test cameras have unknown zoom and frame rate; scenes have unknown physical size. Question: can
the physical similarity of such scenes be built in so that the model extrapolates across these shifts without
calibration, and does the same symmetry give a label-free test of any world model?

C1-C6 of v1 stand as statements, with these labels. **C1** (zoom, frame rate and size act on an uncalibrated model only
through (r_px, T*)) is an *elementary restatement* (dimension counting), not a finding, and the paper does not attribute a
"three shifts" premise to the literature. **C2** (SOD_cam needs no physics assumption) stands. **C3** (gauge must be
within about 2%) stands and is the basis of the gauge-error law. **C4** is *withdrawn*: "augmentation cannot reach finer
time bases" is true of training-time augmentation only; test-time striding reaches them (B-1, Section 10.3). **C5**
(Froude-consistent MuJoCo needs scaled timestep, solref and solimp) stands. **C6** (stationarity of the test law) stands
and is now checked automatically (G6).

---

## 2. Prior art and what is new (S-1)

Checked 2026-12-16 against the abstracts or full texts named here (the LITREVIEW protocol still applies before any paper).

| Ingredient | Status | Closest prior, and the delta |
|---|---|---|
| Froude/Buckingham similarity | classical | Dimensional analysis. |
| Units-equivariance = functions of dimensionless groups | classical | Villar, Yao, Hogg et al., JMLR 24 (2023), arXiv 2204.00887: units are given. |
| Estimating a group element from the input and acting in the gauge-fixed slice | classical (**canonicalisation**) | Kaba, Mondal, Zhang, Bengio, Ravanbakhsh, "Equivariance with learned canonicalization functions", ICML 2023, arXiv 2211.06489; Puny, Atzmon, Ben-Hamu, Misra, Grover, Smith, Lipman, "Frame averaging for invariant and equivariant network design", ICLR 2022, arXiv 2110.03336. pi-WM *is* canonicalisation with a classical, exactly equivariant canonicaliser for the two-parameter camera group; TTS-z is a discrete canonicalisation with the same canonicaliser. The delta is the physics-derived canonicaliser (time unit from gravity, length unit from size), not the construction. |
| Coupled space-time-magnitude scaling in learned dynamics | classical | Wang, Walters, Yu, "Incorporating symmetry into deep dynamics models for improved generalization", ICLR 2021, arXiv 2002.03061 (full text read): scaling T_lambda w(x, t) = lambda w(lambda x, lambda^2 t), implemented as magnitude equivariance (MinMax normalisation of the input: a data-derived canonicaliser) or as group correlation over scales. **v1 under-stated this prior.** Delta: their group is the one-parameter similarity of one PDE on a grid with known units; ours is the two-parameter camera group acting on clips of unknown units, collapsed with the one-parameter Froude similarity of the scene, the time unit read from gravity. |
| Equivariance error as a metric | classical | Gruver, Finzi, Goldblum, Wilson, "The Lie derivative for measuring learned equivariance", ICLR 2023, arXiv 2210.02984 (infinitesimal equivariance error). Wang, Walters, Yu, "Approximately equivariant networks for imperfectly symmetric dynamics", ICML 2022, arXiv 2201.11969 (cited for approximate equivariance; the abstract does not define an equivariance-error metric). SOD is a finite-transformation equivariance error of a black-box world model; "new metric" is withdrawn. Specific: the cam/sim split, evaluation on test-camera clips through the label-free canonicalising transform, and the zoo test of what it adds beyond ID error. |
| fps / size conditioning | standard practice | Frame-rate embeddings of video generators; A2/B3 are the stand-ins and receive every augmentation and test-time resampling. |
| Gravity as a ruler | classical | Bieler et al. [71], Dabral et al. [72], 2512.02016 [32]. |
| Recent | monitor | Kin-pi, arXiv 2612.18220 (verified: "Kin-pi: physics-normalized policies for zero-shot humanoid control", state level, known units); "World models' last exam in physics", arXiv 2610.08791 (verified: 40-task measurement benchmark). |

**What would be new** (if any G2 paper is written): the gauge-error law and its in-box constant (Prop. 2(c)); the
measured noise law of the physical canonicaliser and the estimator that meets it (Step 0c); the Froude-consistent MuJoCo
protocol and the stationarity requirement (C5, C6); the empirical map of which mechanism (normalisation, conditioning,
training augmentation, test-time resampling, calibration, wide data, more steps) handles which shift; SOD-gap on
test-camera clips. Not new: C1, Prop. 1(ii)-(iii) (canonicalisation characterisation), Prop. 3 (triangle inequality).

---

## 3. The algorithm (v2 changes only; unchanged parts as v1 3.1-3.8)

### 3.1 Observation model
As v1. Actions are velocity impulses **in px/frame**: a calibrated interface for a controller that issues metric
commands (it needs (s, dt) to convert). "Calibration-free" holds for action-free prediction and for actions already given
in image units; the paper must say so. Upright camera (gravity along image y) assumed.

### 3.2 Gauge estimator v2 (`gauge2.estimate_gauge_v2`; DEVIATIONS D-5)
1. r_hat = median tracked radius over the context.
2. **Geometric free flight.** Interval [k, k+1] is contact-free if the tracked centre is farther than
   0.1 r_hat + (largest displacement of the intervals k-1, k, k+1) from contact with every wall at both ends (wall
   distance is affine in position; a contact inside the interval needs a path at least that long). All thresholds are in
   units of r_hat or of the track itself: exactly zoom-equivariant, frame-rate free.
3. Maximal contact-free runs of >= 3 frames, impulse-corrected vertical track, common-curvature LS fit (offset and slope
   per segment); ok iff >= 4 frames and g_hat > 0.
4. **Fallback (fast time bases, many contacts):** the v1 dynamic inlier rule with a noise-adaptive tolerance
   (3 x the robust sd of the horizontal second differences) and a geometric veto.
5. Still failing: T* = 2.5 frames (training median), flagged, error counted (A-10).
Measured (Step 0c, Section 10.1): at clean-render noise 0.25-1.2% median (v1 rule: 0.22-0.93%); at 3x noise 0.64-4.1%
(v1 rule: 0.64-11%); at 10x 2.2-11% (v1 rule: 2.4-60%, mostly flagged).

### 3.4 Dynamics, 3.5 training
As v1 (substep MLP, hard-coded gravity -1 in pi units, curriculum, Adam, cosine, batch 64, clip 1.0). **Measured
pathology (Section 10.2):** the hard-coded-gravity variants (pi-WM, O, B4, B5) usually stop on a plateau at loss ~2.2
(ID ~1.0 radii) and diverge late at 24k steps; the learned-gravity variants do not. Neither lr 3e-4 nor a contact-gated
residual (the MLP correction multiplied by a smooth wall-proximity gate, `models_g2.SubstepWM(gate=True)`) fixes it.
No recipe that makes pi-WM reliably trainable is known; Section 8.3 gates on it.

### 3.7 SOD v2 (`sod2.py`; B-2, S-11)
For a test clip C with estimated gauge (r_hat, T_hat), the **canonicalising transform** T_C is: zoom a = 3.7 / r_hat about the
canvas centre, then stride b = 2 if T_hat > 3.5 frames (else 1). It moves every test clip into the training range of the
gauge except F- (finer time base than the clip has; excluded).

    SOD(M; C) = RMS_j || T_C^{-1}[M(T_C C)]_j - M(C)_{matched j} || / r_hat(C)       (label-free)

For a < 1 the transformed context gets extra Gaussian noise so that its per-axis tracker noise equals the measured noise
of a camera with radius a r_hat (law fitted to the Step-0c measurements). For a > 1 noise cannot be removed: models that
are exactly zoom-equivariant have SOD = 0 at Z- and L- whatever their noise sensitivity (stated limit). Per model:
SOD_m = mean over {Z-, Z+, F+, L-, L+} of the median per-context SOD; X_m likewise from the paired excess; E_val = median
error on a training-law validation set. Sandwich check |e(TC) - e(C)| <= SOD <= e(TC) + e(C) on every context (control SC).
The **certificate** e(C) <= e(T_C C) + SOD needs e(T_C C), which for a deployed model is estimated from labelled
validation at the canonical gauge (in-range), and SOD from the unlabelled test clip.

---

## 4. Theory (relabelled)

Assumptions S1-S4 of v1; S2 adds "upright camera".

- **Prop. 1** (similarity reduction): (i) classical (Froude); (ii) the canonicalisation characterisation (Villar et al.
  for units; Kaba et al. / Puny et al. for estimated group elements), *elementary restatement*; on discrete clips only the
  semigroup of integer strides and zooms is available (review point), which is why TTS can only coarsen a clip;
  (iii) weakened: three consecutive free-flight frames are *sufficient*, and necessary only for pure-gravity scenes with
  no other known dimensionless acceleration; it says nothing about accuracy under noise (Step 0c does).
- **Prop. 2** (a) lemma (the transfer property of an invariant parameterisation; its hypotheses fail under tracking noise,
  whose law in radii scales as 1/r_px); (b) elementary; **(c) the gauge-error law, the one quantitative theory result**:
  RMS free-flight error tau_H^2 delta_T / sqrt(5) = 28.6 delta_T at tau_H = 8, in-box about 0.3x of it; it combines with
  the floor in quadrature (0.048 -> 0.061 at 0.5%).
- **Prop. 3** is the triangle inequality for a map that commutes with an isometry: *lemma*, cited as the standard
  equivariance-error bound. It bounds the extrapolation *gap*, which is what the zoo shows SOD predicts (Section 10.5).

---

## 5. Baselines and references (v2)

### 5.1 Methods (all track-level methods share windows, curriculum, steps, batch, hidden 128; ids as in `train2.py`)

| Id | Method | Calibrated? | Set |
|---|---|---|---|
| pi | pi-WM, estimated gauge, gravity hard-coded | no | method |
| O | oracle gauge | oracle | positive control |
| A3 | pi gauge, learned gravity (S-4) | no | ablation |
| B5 | calibrated Froude: L = r_hat, T* = f sqrt((r_hat / s) / g) (S-3) | yes | P3b reference |
| B4 | SI-unit metric (fixed R0) | yes | Cal |
| A0, A0aug, A0augp | raw px/frames + GRU; no aug / aug (zoom [0.5, 2], stride) / augp (zoom [0.25, 4], time factor {1/2, 1, 3/2, 2}) | no | U |
| A2, A2p | gauge (log r_hat, log T_hat) as an input; aug / augp | no | U |
| B3, B3p | calibration (log s, log f) as an input; aug / augp | yes | Cal |
| P1, P2 | pixel-space AR GRU; plain / aug | no | U |
| X-tts, X-ttsz | any of A0*, A2*, B3*, P* on the strided (and zoom-canonicalised) clip, spline-interpolated (B-1) | as X | U or Cal |
| X-ttsL | TTS on the 12 strided frames of the 23 observed frames (pre-context; more information than pi-WM gets) | as X | reported only |
| A0w, A2w, B3w | no augmentation, trained on the wide law [0.4, 2.5]^3 (S-2) | as X | reference only |
| A1 | length gauge only | no | ablation (M-1) |
| piL, B4L, A2L; piG, A2G | lr 3e-4; contact-gated residual | | trainability checks |
| piV1 | the committed v1 seed-0 pi-WM weights (evaluation only) | no | pi-WM's best case |

U = {A0, A0aug, A0augp, A2, A2p, P1, P2} and their -tts / -ttsz variants; Cal = {B3, B3p, B4} and their -tts / -ttsz variants.

**TTS rule (fixed before any model was evaluated):** b = 2 iff T_hat > 3.5 frames (the largest training T*), else b = 1;
for -ttsz additionally a = 3.7 / r_hat for every clip; context = the 6 strided frames of the standard 12-frame context
(frames 12, 14, ..., 22), impulses x b x a, gauge/calibration metadata transformed (T_hat / b, f / b, r_hat a, s a);
strided predictions at frames 24, 26, ... mapped back; cubic spline through the last 3 strided context frames and the
predictions, evaluated at every future frame. Interpolation floor with the *true* strided positions: 0.037 (F+), 0.069
(L+), 0.131 (ID) radii median (the reviewer's 0.039 / 0.071 / 0.14 reproduced).

---

## 6. Environments (v2 changes)

### 6.1 E1 (box2d)
Training data and law as v1 (4000 episodes, data seed 2000). **Test clips (D-3):** 500 per condition (data seed 2050),
each with 23 observed frames: frames 11-22 are the standard context and start at a fresh state drawn from the v1 law;
frames 0-10 are its past, simulated backwards in time (velocity reversed, restitution 1/e; pasts that gain unbounded
energy, 1.4% at F-, none at T* >= 2.5, are flagged and TTS-long falls back to TTS there). Impulses on even global frames
({12, 14, 16, 18} in the context, two in the future). The gauge is estimated on frames 11-22 only. Validation set of the
training law: 500 clips. M-2: test contexts start at a fresh state with one context impulse, training windows start
anywhere in 2x-long episodes with three impulses; identical for every method.

### 6.2 E1d: drag 2.1 /s, as v1 (data seed 2100).

### 6.3 E2: planar MuJoCo, rendered (B-4)
MuJoCo 3.11, EGL, 96 x 96 RGB, 8x MSAA; ball without rotational DOF (sliding, heavily damped soft contacts: damping ratio
0.15 is the stability limit), arena with walls, ceiling and a fixed ramp; Froude-consistent solver scaling (C5). **Every
frame is rendered and tracked from pixels**: colour-weighted centroid and radius; box edges from the coverage of the
green walls and grey floor on every third context frame (median), a missing edge filled by symmetry about the image
centre (camera centred on the arena by construction), unrecoverable boxes kept with their error counted (Z+ 3%, L+ 1.7%).
Launch (D-4): tau_l ~ U[2.4, 2.8] Froude units, stochastically rounded to frames of the context-end parity, so that
E[tau_l] = 2.6 at every gated condition (realised 2.58-2.62); all impulses on that parity (stride-2 exact). K = 16.
Training: 3000 rendered episodes (seeds 41, 42; 220k frames, 5.0 ms/frame). Test: 300 per condition (seed 31).
Gauge on rendered tracks: Section 10.6. Labels: "planar MuJoCo scene, rendered, sliding ball"; not 3-D.

### 6.4 E2u (unscaled solver): dropped from the kill test (v1 showed it is too weak to be a control).

---

## 7. Metrics (v2)

1. e_i(M): RMS over the context's own N = ceil(8 T*) future frames of the centroid error in true radii (A-15).
   E_c = median_i e_i. **X_c = median_i (e_i(M) - e_i(R-sim))** (paired; S-7); robustness line: linear
   (median E - median floor), quadrature, raw E. Tails: p90 of e_i and flagged fraction per condition (S-8).
2. Seeds: every method's statistic is the mean of its per-seed statistics (A-1).
3. Intervals: 90% hierarchical bootstrap (1000 reps; contexts resampled jointly for all methods, seeds resampled per
   method). Criterion status: **PASS** iff the whole interval of the statistic is on the passing side of the threshold,
   **FAIL** iff it is wholly on the failing side, **INC** otherwise. Equivalence claims (parity) are one-sided bounds on
   the ratio (TOST-style).
4. Gauge: ok rate, median and p90 abs(T_hat/T* - 1), abs(r_hat/r_px - 1), per condition and noise level.
5. SOD v2 as 3.7; zoo statistics with method-block bootstrap.

---

## 8. Kill test (corrected; **not recommended to run**, Section 0)

Scenes E1 (P1-P5), E1d (NC2), E2 rendered (P6). Training seeds 0, 1, 2 for every learned method; lr grid {1e-3, 3e-4}
selected per method and seed on D_val; **steps: 24 000** (S-5; 6000 is on the steep part of every learned-gravity curve).

### 8.1 Step 0 (gates; a failure means INVALID: record the fix in DEVIATIONS, rerun everything)
| Gate | Requirement | Benchmark |
|---|---|---|
| G1 | E_ID(B0) >= 5 radii | 15.3 |
| G2 | E_c(R-sim) <= 0.30 every c | max 0.233 (Z-) |
| G3 | v2 estimator, clean renders, every c: ok >= 0.80, median dT <= 2%, median dr <= 2% | ok >= 0.82 (F-), dT <= 1.2% (Z-), dr <= 0.7% |
| G3n (Step 0c) | at 3x tracker noise: median dT <= 2% on ID, Z+, F+, L+ (Z-, L-, F- reported) | 0.96 / 0.64 / 1.28 / 0.68% |
| G0b (Step 0b) | pixel localiser + v2 fit: median dT <= 2% on ID, Z+, L+ | 0.24 / 0.06 / 0.08% (end-to-end head: 2.7 / 10.8 / 18.9%, reported) |
| G4 | E2 Froude-consistency median deviation <= 0.05 radii | 0.000 (v1) |
| G5 | SOD_sim of the exact simulator on *transformed, re-rendered* clips with independent noise: E1 <= perception floor + 0.05, E1d >= 0.3 | not yet implemented (v1 G5 was tautological, S-9) |
| G6 | E2 realised mean tau_l equal within 0.1 Froude units over gated conditions | 2.58-2.62 |
E2's gauge (Section 10.6) is reported, not gated: its failures are part of what P6 tests.

### 8.2 Step 1 (controls; misbehaviour = INVALID)
PC: O passes P1 on E1. NC1: pi-WM with the fixed mid-camera gauge violates P1 at >= 4 of 6 conditions. SC: zero sandwich
violations. **NC2 (attribution, not a validity control):** on E1d, O (no estimator bias) has max_{L-, L+} X_c/X_ID >= 1.3
and max_{F-, F+} X_c/X_ID <= 1.3 (PASS iff both intervals on the right side).

### 8.3 Step 2: model and **trainability gate**
E_ID(pi-WM) <= 0.6 and X_ID(pi-WM) <= 1.25 X_ID(B4) on each seed, and no seed diverges (final validation error within
1.5x its minimum over checkpoints). Failure = INCONCLUSIVE, no redraw. Benchmark: fails (0.99 on v2 seed 0; 24k
diverges).

### 8.4 Step 3: criteria (thresholds from v1, set before any v2 number; status by 7.3)
- **P1** flatness: X_c(pi)/X_ID(pi) <= 1.3 for the six shifted conditions.
- **P4** parity: X_c(pi) <= 1.1 min over U (incl. TTS) at all seven conditions, and X_c(pi) - X_c(O) <= 0.13 radii
  (the gauge-error law at the 2% gate) at all seven.
- **P2** gap: X_c(pi) <= 0.7 min over U (incl. TTS) at F+ and L+.
- **P3** size: X_c(pi) <= 0.7 min over Cal (incl. TTS) at L- and L+.
- **P3b** calibrated-Froude parity: X_c(pi)/X_c(B5) <= 1.1 at all seven.
- **P5'** SOD: Spearman(SOD_m, X_m) >= 0.6 and partial Spearman(SOD_m, X_m | E_val) >= 0.3 with 90% block-bootstrap lower
  bound > 0. K3: Spearman < 0.4.
- **P6** E2 rendered, raw E (floor ill-defined): E_c(pi) <= 1.15 E_ID(pi) and E_c(pi) <= 1.1 min over the E2 baselines
  incl. TTS, on ID, Z+, F+, L+.
- **V** = G0b; **R**: P4 holds at 3x tracker noise on ID, Z+, F+, L+.
- **K2**: X_c(pi) > 2 X_ID(pi) + 0.1 at a gated condition on any seed.

### 8.5 Decision function (B-3): `bench_g2/decide.py`
Inputs: gates, controls, model (bool), K2, K3 (bool), P1, P4, P2, P3, P3b, P5, P6, NC2, V, R (PASS/FAIL/INC).
Precedence: INVALID (gates or controls) > INCONCLUSIVE (model/trainability gate) > KILL (K2, or no method level and no
metric level) > method level M3 (P1, P4, P2, P3) / M2 (P1, P4, P3) / M1 (P1, P4), "+SOD" if the metric level is reached
(P5 PASS and not K3) > METRIC. Modifiers (B5 parity, NC2 attribution, R, P6, V) restrict the wording of the claim, never
the headline. Claims for each headline are strings in the code. `test_decide.py` enumerates all 1 889 568 input vectors:
each maps to exactly one headline, every headline is reachable, and improving any criterion or clearing a kill flag never
lowers the headline. No redraw: INC withholds a claim and is reported as INC.

### 8.6 Dry run on the benchmark (what the decision function says now)
| Input | Typical pi-WM (v2 seed 0, 6k) | Best case (piV1 weights, 6k baselines) |
|---|---|---|
| gates | pass (G5 not implemented) | same |
| controls | **PC fails** (O: X_F+/X_ID = 1.36) | PC with the v1 O weights on the v2 tests passes (X ratios 0.50-1.08) |
| model gate | **fails** (E_ID 0.99) | passes (0.37; ratio to B4 0.31 because B4 is on the plateau) |
| P1 / P4 / P2 / P3 / P3b | INC (F+ 1.36) / FAIL (2.1-2.7x A2-ttsz) / FAIL / FAIL / INC | PASS / PASS (0.41-0.73) / PASS (0.49, 0.53) / PASS (0.45, 0.50) / PASS |
| P5 / K3 | FAIL (0.51) / no | same |
| P6 (E2, one seed) | INC: pi-WM flat (1.02-1.05) and 6-10% below the best baseline incl. TTS on point estimates, but the context-bootstrap intervals straddle 1.1 | same |
| NC2 | FAIL (O not flat along F on E1d: non-stationary test law, 10.7) | same |
| V / R | PASS / FAIL | PASS / FAIL (Z-, L- at 3x) |
| **Headline** (`python dryrun.py`, `results2/dryrun.json`) | **INVALID** (INCONCLUSIVE with the control waived; KILL with the model gate also waived) | **M3** at 6k; removed by the 24k baselines (A2-ttsz at 24k beats piV1 at every condition) |

---

## 9. Full study
Not specified further: it is conditional on a kill test that this design recommends not running. If G2 continues in any
form, the E3 pixel-level part must first benchmark its step time (the 72 process-hour estimate of v1 is an extrapolation)
and the end-to-end gauge head must be redesigned (it fails G0b by 10x).

---

## 10. Benchmark v2 (measured)

Environment: torch 2.15 CPU, MuJoCo 3.11 EGL, one torch thread per process, 4-9 concurrent processes on 4 cores (see
10.8 for what that did to step times). Training seed 0 unless stated; 500 test clips per E1 condition, 300 per E2 condition.

### 10.1 Gauge and tracker (E1; `data2.py`, `gauge_check.py`, `noise_sweep.py`)
Clean renders (v1 estimator on the v2 caches / v2 estimator): median |dT/T| ID 0.25/0.33%, Z- 0.93/1.2%, Z+ 0.22/0.22%,
F- 0.24/0.24% (ok 0.84/0.82), F+ 0.37/0.44%, L- 0.58/0.76%, L+ 0.22/0.22%. Tracker per-axis noise 0.012 px (r_px 3.7),
0.024 (1.48), 0.008 (9.25). L- at lambda = 0.25 (v1's first choice): median 2.3%, ok 0.78 (D-1).

Noise sweep, median |dT/T| (gauge ok) at x1 / x3 / x10 tracker noise:

| Cond | v1 estimator | v2 estimator |
|---|---|---|
| ID | 0.25% / 0.99% / 9.5% (0.21) | 0.33% / 0.96% / 3.3% (0.90) |
| Z- | 0.93% / 11.0% (0.43) / 60% (0.00) | 1.2% / 4.1% (0.88) / 10.7% (0.78) |
| Z+ | 0.22% / 0.64% / 2.6% | 0.22% / 0.64% / 2.2% |
| F- | 0.24% / 0.70% / 2.4% (0.59) | 0.24% / 0.70% / 2.3% (0.87) |
| F+ | 0.37% / 8.5% (0.94) / 27% (0.06) | 0.44% / 1.3% / 4.3% |
| L- | 0.58% / 5.4% (0.57) / 22% (0.00) | 0.76% / 2.4% (0.84) / 9.4% (0.62) |
| L+ | 0.22% / 0.65% / 6.8% (0.67) | 0.22% / 0.68% / 2.2% |

Errors grow linearly with noise; the 2% requirement holds to about 3x at r_px >= 3.7 and fails at 3x for r_px = 1.48.

Pixel gate (Step 0b, `pixel_gauge.py`, 2000 + 1500 steps, 35 min on one contended core): learned crop localiser
(CNN with an intensity-centroid prior; integer-level detection given) matches the classical centroid (0.0153 vs 0.0155 px
at ID) and passes G0b (0.24 / 0.06 / 0.08% at ID / Z+ / L+); an end-to-end CNN gauge head over the 12 crops fails it by an
order of magnitude (2.7 / 10.8 / 18.9%; 58% at F+, 130% at F-). The honest "visual" claim is therefore
"learned localisation + classical physical fit", not "a network reads the gauge from pixels".

### 10.2 E1 separation, seed variance and the training plateau

Seed 0, 6000 steps, median E / paired excess X (radii); floor ID 0.045, Z- 0.233, Z+ 0.014, F- 0.033, F+ 0.103, L- 0.152,
L+ 0.020:

| Method | ID | Z- | Z+ | F- | F+ | L- | L+ |
|---|---|---|---|---|---|---|---|
| pi (v2 s0) | 0.987/0.813 | 1.042/0.670 | 0.948/0.787 | 0.916/0.634 | 1.310/1.103 | 0.938/0.703 | 1.085/0.941 |
| piV1 (v1 s0 weights) | 0.368 | 0.500 | 0.326 | 0.392 | 0.375 | 0.374 | 0.361 |
| O | 0.998 | 1.024 | 0.955 | 0.887 | 1.331 | 0.946 | 1.107 |
| B5 (calibrated Froude) | 0.992 | 1.021 | 0.952 | 0.905 | 1.326 | 0.948 | 1.111 |
| B4 (SI metric) | 0.982 | 1.006 | 0.943 | 0.921 | 1.298 | 1.539 | 1.252 |
| A3 (pi gauge, learned g) | 0.775 | 0.884 | 0.756 | 0.781 | 0.897 | 0.690 | 0.826 |
| A0 | 0.750 | 1.565 | 1.287 | 1.775 | 1.673 | 1.154 | 1.419 |
| A0aug | 0.736 | 1.169 | 0.732 | 0.732 | 1.761 | 0.956 | 1.080 |
| A0aug-ttsz | 0.736 | 0.759 | 0.713 | 0.732 | 1.252 | 0.726 | 0.963 |
| A2 | 0.484 | 0.843 | 0.468 | 0.744 | 1.909 | 0.810 | 0.656 |
| A2-tts | 0.484 | 0.843 | 0.468 | 0.744 | 0.603 | 0.813 | 0.710 |
| **A2-ttsz** | 0.483 | **0.572** | 0.454 | 0.744 | **0.602** | **0.516** | 0.592 |
| A2-ttsL (23 frames) | 0.484 | 0.843 | 0.468 | 0.744 | 0.554 | 0.813 | 0.583 |
| A2p (augp) | 0.748 | 1.074 | 0.663 | 0.896 | 0.967 | 1.093 | 0.683 |
| B3 | 0.489 | 0.800 | 0.487 | 0.708 | 1.922 | 0.858 | 0.655 |
| B3-ttsz | 0.489 | 0.542 | 0.460 | 0.708 | 0.604 | 0.574 | 0.758 |
| A2w (wide) | 0.776 | 1.028 | 0.768 | 0.931 | 0.839 | 1.041 | 0.713 |
| B3w (wide) | 0.646 | 0.976 | 0.629 | 0.915 | 0.660 | 1.039 | 0.543 |
| P1-tts | 0.753 | 1.310 | 0.920 | 1.766 | 0.942 | 1.445 | 1.401 |

(Full table with every variant and seed: `results2/tables_grav_T6000_c6000.txt`.)

**Seeds (S-6).** Three training seeds, 6000 steps, median E (seed sd); `results2/tables_grav_T6000_c6000.txt`:

| Method (seeds) | ID | Z- | Z+ | F- | F+ | L- | L+ |
|---|---|---|---|---|---|---|---|
| pi (3) | 1.003 (0.031) | 1.030 (0.045) | 0.980 (0.037) | 0.838 (0.071) | 1.245 (0.064) | 0.937 (0.030) | 1.102 (0.018) |
| O (3) | 1.004 (0.036) | 1.040 (0.045) | 0.981 (0.043) | 0.863 (0.048) | 1.291 (0.042) | 0.951 (0.021) | 1.111 (0.011) |
| B5 (3) | 0.925 (0.161) | 0.959 (0.151) | 0.882 (0.189) | 0.856 (0.052) | 1.155 (0.221) | 0.879 (0.129) | 1.022 (0.165) |
| B4 (3) | 1.003 (0.019) | 1.035 (0.026) | 0.987 (0.038) | 0.833 (0.076) | 1.232 (0.057) | 1.487 (0.076) | 1.249 (0.013) |
| A3 (3) | 0.959 (0.162) | 1.026 (0.128) | 0.939 (0.161) | 0.825 (0.044) | 1.140 (0.212) | 0.884 (0.171) | 1.023 (0.172) |
| A0aug (3) | 0.774 (0.036) | 1.143 (0.057) | 0.768 (0.034) | 0.738 (0.006) | 1.735 (0.025) | 0.978 (0.031) | 1.137 (0.058) |
| A0aug-ttsz (3) | 0.774 (0.036) | 0.793 (0.031) | 0.740 (0.024) | 0.737 (0.006) | 1.311 (0.054) | 0.731 (0.006) | 1.039 (0.069) |
| A2 (3) | 0.497 (0.025) | 0.796 (0.041) | 0.503 (0.032) | 0.736 (0.008) | 1.876 (0.034) | 0.775 (0.033) | 0.657 (0.019) |
| A2-tts (3) | 0.497 | 0.796 | 0.503 | 0.736 | 0.566 (0.036) | 0.776 | 0.691 (0.019) |
| **A2-ttsz (3)** | 0.496 (0.025) | 0.568 (0.020) | 0.465 (0.027) | 0.736 (0.009) | 0.564 (0.036) | 0.515 (0.001) | 0.596 (0.029) |
| B3 (3) | 0.498 (0.016) | 0.768 (0.029) | 0.498 (0.013) | 0.704 (0.004) | 1.900 (0.023) | 0.855 (0.013) | 0.683 (0.048) |
| B3-ttsz (3) | 0.498 (0.017) | 0.541 (0.020) | 0.463 (0.022) | 0.703 (0.005) | 0.572 (0.041) | 0.555 (0.018) | 0.684 (0.086) |
| P1-ttsz (3) | 0.767 (0.016) | 0.829 (0.029) | 0.685 (0.012) | 1.814 (0.073) | 1.024 (0.089) | 1.111 (0.025) | 1.193 (0.122) |
| piV1 (1, best case) | 0.368 | 0.500 | 0.326 | 0.392 | 0.375 | 0.374 | 0.361 |

Per-seed ID errors of the hard-coded-gravity models: pi 0.987 / 1.039 / 0.983; O 0.998 / 1.043 / 0.972; B4 0.982 / 1.013
/ 1.013; B5 0.992 / 1.042 / **0.741**; A3 (learned g) **0.775** / 1.080 / 1.022. The baselines' seed sd is 0.01-0.09
radii, small against every effect in the table; pi-WM's run-to-run variation is bimodal (0.37 or ~1.0), far larger than any
threshold of Section 8, so margins "in units of seed sd" are meaningless for pi-WM until its training is reliable.
Criteria with 3 seeds (typical pi-WM): P1 INC (worst F+ 1.24, interval straddles 1.3), P4 FAIL (X ratio to the best of U
incl. TTS 1.17-2.69), P2 FAIL (2.48, 1.82), P3 FAIL (2.07, 1.65), P3b INC (1.08-1.12), model gate FAIL (E_ID 1.00), K2 not
fired. Best case (piV1 against the 3-seed baselines): P2 0.53 (0.49-0.61) at F+ and 0.54 (0.50-0.59) at L+, P3 0.47 / 0.48,
P4 0.41-0.73: all PASS. Excess definitions agree (worst P1 condition F+ under paired, linear, quadrature and raw E:
1.24 / 1.19 / 1.24 / 1.24). Tails: pi-WM p90 2.1-2.8 radii; flagged 16.4% at F-, <= 1% elsewhere.

**The plateau.** Hard-coded-gravity models: final training loss 2.18-2.19 (pi, O, B4, B5; v2 s0), 2.22 (pi, v1 code,
s1), 2.09 / 2.27 (lr 3e-4, s0 / s1; ID 0.73 at s0), 1.96-2.01 (contact-gated, s0-s2; ID 0.99-1.00); only v1 s0 reached
1.20 (ID 0.37). Learned-gravity models: 1.36-1.70. Diagnosis: the plateau model's error is already larger *before* the
first contact (0.27 vs 0.11 radii) and is mostly vertical (0.85 vs 0.33 mean over the first 20 frames, horizontal equal);
gating the residual to near-wall regions removes the free-flight bias but not the plateau (contact learning fails at the
floor and side walls). Contact-gated A2 is worse than A2 (ID 0.58 vs 0.48).

### 10.3 Test-time striding (B-1)
- At 6k steps (3 seeds), the best uncalibrated predictor at every shifted condition except F- is a TTS variant (A2-ttsz;
  at F- A0aug-ttsz), and it beats typical pi-WM everywhere (X ratio pi/best 1.17-2.69).
- TTS alone (stride, no zoom) fixes F+ for A2 (1.876 -> 0.566) but not L+ (0.657 -> 0.691: at L+ striding moves T* to 1.98
  but leaves r_px at 9.25); adding zoom canonicalisation (-ttsz) fixes Z- and L- as well (A2: 0.796 -> 0.568,
  0.775 -> 0.515). The canonicalising transform, not striding alone, is what matters.
- Against pi-WM's best case (piV1), TTS does **not** close the whole gap at 6k: X ratios piV1 / best of U incl. TTS
  0.53 (F+), 0.54 (L+), 0.73 (Z-), 0.56 (L-), 0.41 (F-), with 0.67 at ID. Part of the advantage is in-distribution, part
  is flatness: X_c / X_ID of A2-ttsz is 1.12 (F+), 1.37 (L+), 1.35 (F-); of piV1 0.89, 1.10, 0.81. With the v1 rule (no
  TTS) the F+ ratio would be 0.29: B-1 removes about half of the v1 F+ margin even in the best case.
- At 24k steps (seed 0), A2-ttsz reaches ID 0.229, F+ 0.274, L+ 0.321, Z- 0.370 (A2 without TTS: F+ 1.349): below piV1
  at every condition. A0aug at 24k: ID 0.325 (F+ 1.36 without TTS).
- Information-matched TTS (6 strided frames) loses little against TTS-long (12 strided frames from 23 observed; seed 0):
  A2 at F+ 0.603 vs 0.554, L+ 0.710 vs 0.583 (A2-ttsz: 0.592), so the comparison is not decided by context length.
- Wide training (S-2, seed 0): A2w, B3w do not beat A2-ttsz at the shifts at 6k (they spend capacity on the whole range);
  B3w is the best seed-0 model at L+ (0.543) and close at F+ (0.660) without any test-time logic.
- Any TTS rule needs a time-base estimate to choose b (a fixed "always stride 2" rule would push F- to T* = 0.5, out of
  range); the rule used here reads it from the same gravity gauge as pi-WM. What TTS shows is that the *gauge* carries the
  extrapolation and that a normalised architecture is not needed to exploit it.

### 10.4 Convergence (S-5), seed 0
| Model | 6k | 12k | 24k |
|---|---|---|---|
| pi (ID / F+) | 1.283 / 1.668 (24k-schedule ckpt) | 0.853 / 1.195 | **7.18 / 6.81 (diverged)** |
| A2 (ID / F+ / F+ ttsz) | 0.484 / 1.909 / 0.602 (6k run) | 0.467 / 2.189 / - | 0.229 / 1.349 / 0.274 |
| A0aug (ID / F+) | 0.736 / 1.761 | - | 0.325 / 1.360 |
| B4 (ID / F+ / L-) | 1.135 / 1.576 / 1.655 (24k-schedule ckpt) | 0.960 / 1.238 / 1.466 | **NaN (diverged)** |

### 10.5 SOD v2 (zoo of 139 checkpoints, 24 method variants, seeds 0-2)
Zero sandwich violations. Spearman(SOD, X) = **0.56** (90% method-block bootstrap 0.40-0.71): P5'(i) FAIL;
Spearman(E_val, X) = 0.67; Spearman(SOD, E_val) = -0.10. Partial Spearman(SOD, X | E_val) = **0.85** (0.76-0.89):
P5'(ii) PASS. Spearman(SOD, X - X_ID) = **0.88**; Spearman(E_val, X - X_ID) = -0.19. Within the models that are not
equivariant by construction: 0.71 (SOD), 0.75 (E_val), partial 0.85. (An earlier pass over 86 checkpoints gave 0.51 /
0.83 / 0.87; the criterion was fixed in `sod2.py` before either pass.) Reading: SOD measures the extrapolation gap, as Prop. 3
says it bounds, and is nearly orthogonal to ID error; it does not rank total shifted error. The gap formulation was
reported in v1 as secondary; making it the criterion now would be post hoc and is recorded as such: any future use must
pre-register it on a new zoo. Equivariant-by-construction models: SOD 0.04-0.09 at Z+/F+/L+, exactly 0 at Z-/L- (S-11).

### 10.6 E2 rendered (seed 0, 6k)
Perception (`results2/e2_render.json`): tracker error 0.042 px (r_px 3.5), 0.034 (7.0), 0.084 (1.75); radius bias -3.1%,
-1.9%, -5.8% (scale-dependent: real rendering breaks exact zoom-equivariance of r_hat); box error 0.06 px; v2 gauge ok /
median |dT/T|: ID 0.65 / 1.9%, Z+ 0.67 / 1.2%, F+ 0.88 / 2.3%, L+ 0.91 / 1.2%, Z- 0.52 / 11%, L- 0.27 / 42%, F- 0.11 / 2.0%.
Render + track 4.4-10.5 ms/frame under contention (5.0 uncontended-ish for training).
Errors (median E): pi 0.552 / 0.580 / 0.565 / 0.561 (ID / Z+ / F+ / L+); O 0.504 / 0.545 / 0.549 / 0.526; B4 0.524 / 0.552 /
0.557 / 0.622; A2 best variant 0.630 / 0.615 / 0.630 / 0.609; A0aug best 0.634 / 0.605 / 0.629 / 0.599. E2's pi-WM did not
plateau (loss 1.14). On rendered tracks pi-WM is flat and 6-10% below the best uncalibrated baseline incl. TTS at F+/L+,
at parity with O and B4 (one seed; 6k).

### 10.7 E1d (NC2), seed 0
O on E1d (median E): ID 0.534, Z- 0.576, Z+ 0.552, F- 0.244, F+ 0.797, L- 0.632, L+ 0.637; X ratios to ID: Z- 0.81,
Z+ 1.02, **F- 0.25, F+ 1.65**, L- 1.06, L+ 1.36. NC2 = FAIL, but not for the reason NC2 tests: the oracle-gauge model is
not flat along *frame rate*, a pure camera shift. With drag, the fixed 12-frame context spans 11 Froude units at F- and
1.8 at F+, so the dimensionless state at the context end (how much speed drag has removed) depends on T*: the C6
non-stationarity, strong in E1d and absent from its v1 analysis. NC2 cannot be read until E1d uses contexts of fixed
Froude length (K = ceil(4.4 T*) frames) or a launch-before-context-end design like E2. pi-WM on E1d (seed 0): ID 0.570,
F- 0.619, F+ 0.853, L- 0.636, L+ 0.681.

### 10.8 Compute actually used, and the re-estimate
Used in this revision: 19.2 process-hours of recorded training (57 runs, `results2/train_*.json`), about 4 more for
runs not in that tally (the stopped A2p 24k run, three v1-reproduction runs, the E1d baselines), and about 4 for rendering
(E2: 220k training frames + 50k test frames), the pixel gate (0.6 h), evaluation of 163 checkpoints with TTS variants,
and SOD on 139 checkpoints: **about 27 process-hours, 4.5 h wall**, against the review's 15-20 extra process-hours. Per-step times rose from v1's 100-128 ms to 145-250 ms
(substep models) and 300-330 ms (augp, wide) because up to 9 processes shared 4 cores; with exactly 4 processes pi-WM ran
at 152 ms/step (1.4x v1's figure).

Re-estimate for running Section 8 (if it were run): E1 24k steps x 3 seeds x 2 lr for pi, O, A3, B5, B4, A0aug, A2, B3
(+p variants for A0/A2/B3) = 66 trainings x 24k x 0.20 s = **88 process-hours**; P1/P2 6 x 24k x 0.06 s = 2.4; E1d
O/pi/A0aug/B4 x 3 seeds = 12 x 24k x 0.2 s = 16; E2 rendered pi/O/A0aug/A2/B4 x 3 seeds = 15 x 24k x 0.12 s = 12;
rendering 1 h; evaluation incl. TTS and the SOD zoo (~200 checkpoints x 1-2 min) 5 h; pixel gate 1 h. Subtotal about
125 process-hours; with the G1/G2 history of 1.4-4x overruns, budget **about 250 process-hours (2.6 days wall on 4
cores)**, against v1's 18. The training-reliability problem (8.3) is not budgeted because no fix is known.

---

## 11. Risks (v2)
1. "pi-WM is canonicalisation" (true; Section 2) and "TTS with the same gauge does as well" (true at 24k; Section 10.3).
2. Training fragility of hard-coded-gravity substep models (10.2): unexplained; any G2 continuation must solve it first.
3. Noise: best-case pi-WM loses its advantage at 3x tracker noise for small objects (r_px 1.5) and at 10x for r_px 3.7
   (`results2/noise_eval.json`; its two-frame initial velocity amplifies noise that GRU baselines average).
4. Rendering breaks exact equivariance (scale-dependent radius bias, 10.6).

## 12. Implementation constants (v2 deltas)
| Item | Value |
|---|---|
| E1 test clips | 500 per condition, 23 observed frames (11-frame time-reversed past), impulses on even global frames, context 11-22 |
| Gauge | `gauge2.estimate_gauge_v2` (margin 0.1 r_hat, motion-aware, >= 4 frames; fallback adaptive tol 3 sigma_d; then T* = 2.5) |
| TTS | b = 2 iff T_hat > 3.5; a = 3.7 / r_hat (-ttsz); spline through 3 strided context frames |
| augp | zoom logU[0.25, 4]; time factor {1/2, 1, 3/2, 2} p {.3, .3, .2, .2} |
| Wide law | lambda, s/s0, f/f0 log-uniform [0.4, 2.5] |
| Steps | 24 000 (kill test); benchmark 6000 and 24 000 |
| E2 | rendered 96 px, K = 16, tau_l ~ U[2.4, 2.8] stochastic rounding, box from pixels |
| Seeds | data 2000/2050 (E1), 2100/2150 (E1d), 2200 (wide), 31/41/42 (E2), 4242 (noise), 12345 (bootstrap); training 0, 1, 2 |
