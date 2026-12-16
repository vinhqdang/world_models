# Referee report: DESIGN_G2.md (pi-gauge world models and the similarity-orbit defect), pre-registration review

Reviewer role: hard, fair referee (IJCV / NeurIPS level), reviewing before any kill test is run.
Materials read: `research/DESIGN_G2.md` (all), `research/bench_g2/` (all scripts, `results/*.json`, job lists, log names),
`results/kill/KILL.md`, `results/kill/notes.md`, `research/LITREVIEW.md` (grep for the relevant rows).
Checks I ran myself (no project file edited): recomputed every criterion margin from `results/*.json`; re-ran
`bench_g2/gauge_check.py`; computed within-family Spearman values from `results/grav_sod.json`; computed the interpolation
floor of a test-time-strided baseline with `box2d.py` (numbers quoted below).

Item labels: B = blocking (do not freeze until fixed), S = serious (fix before freeze, or the claim must be weakened),
M = minor, A = ambiguity an implementer would have to guess.

---

## 0. One-paragraph verdict (details at the end)

The G2 design learned the right lessons from G1 (scene not solvable from the context, no learned perception, per-step
timings measured under contention, positive and negative controls). Its theory is correct but elementary, and the
design says so honestly. The risk is elsewhere. (i) The method claim that carries the paper, "augmentation cannot reach
finer time bases", is false for the obvious fair baseline: a model trained on coarser time bases can be run on the
temporally subsampled clip at test time, and interpolating its output costs only 0.04 radii at F+ and 0.07 at L+. That
baseline is missing, so P2 and K1 do not test what they claim. (ii) P5, the only evidence for the metric claim, is passed
by plain in-distribution validation error with a higher correlation than SOD, and is not run on the conditions that
matter. (iii) The outcome table is not total, so the verdict is not mechanically decidable. (iv) E2 as specified
(rendered, colour tracker) is not what was benchmarked (projected state plus synthetic Gaussian noise), and the L-
condition was moved from lambda = 0.25 to 0.4 after the committed gauge script showed it failing the gate. (v) The
thresholds were set from the same single-seed run that they are then "tested" on, with seed variance unmeasured, so the
kill test is largely a replication that is likely to pass, except exactly where the missing baselines would bite.
The vision content is, as specified, close to nil in the kill test and unspecified and unbudgeted in the full study.
Verdict: **freeze after fixes** (substantial fixes: B-1 to B-4 and S-1 to S-6 are a redesign of Sections 5, 8 and
the P5 test, not a patch). Not "abandon": the benchmark shows a real effect (the normalised model is flat across
shifts where plain and augmented models are not), and a paper with an honest narrower claim is plausible.

---

## 1. Novelty and theory

### Assessment

pi-WM is non-dimensionalisation with a clip-estimated gauge, plus a hard-coded gravity prior, plus a classical tracker.
The design admits this ("modest algorithmic novelty", Section 2). I agree; a referee will say it in the first paragraph.
What is defensible as new is (a) the explicit statement of the (r_px, T*) reduction for pixel world models, (b) the
quantified gauge-error law, (c) the empirical map of where each baseline family fails. Everything else is classical.

Proposition-by-proposition check:

- **Prop. 1(i)** (Froude similarity): correct, classical.
- **Prop. 1(ii)**: the "if" direction is fine. The "only if" direction is the standard slice/section argument; it needs
  the action of G on clips to be free, which holds. Two caveats the proof sketch hides.
  (1) G = R_+^2 does not act on *discrete* clips: stride b exists only for integer b >= 1 (coarsening), zoom is
  continuous. The statement is about the *family* of physical clips (parametrised by camera and size), not about an
  operation on a given clip. That is exactly why strided augmentation cannot produce finer time bases, and it is also
  why SOD can only probe coarser time bases (see S-11). The text should say "G acts on the generative parameters; on clips
  only its semigroup of integer strides and zooms is available".
  (2) The characterisation is Villar et al. with units *estimated*. Estimating a group element equivariantly and then
  normalising is **canonicalisation** (Kaba et al., "Equivariance with learned canonicalization functions", ICML 2023;
  Puny et al., frame averaging, ICLR 2022; both verify). Those, not only Villar, are the closest priors for "gauge
  estimated from the input, network acts in the gauge-fixed slice". The delta over Villar et al. stated in Section 2
  (units are unknown and are read from the clip) is real but is precisely the canonicalisation delta; cite and say so.
- **Prop. 1(iii)**: "T* identifiable iff three consecutive free-flight frames" is overstated as an "iff". Other motions with
  known dimensionless acceleration also identify it (the text mentions pendulum and ramp), and with noise "identifiable"
  says nothing about the 2% accuracy that C3 demands. Also "any T* consistent with the clip" without free flight ignores
  that contacts with known restitution do not carry time, which is right, but rolling on the ramp in E2 does. Weaken to
  "sufficient, and necessary for pure-gravity scenes without other known dimensionless accelerations".
- **C1 ("two shifts, not three")**: correct and elementary (dimension counting: three camera/scene numbers, two enter).
  It is not a finding; do not list it among the new results. Two consequences should be stated: (a) "physical size" is
  not a third axis for uncalibrated models, so L- and L+ are diagonal points of the (r_px, T*) plane and P3 is not a test
  against uncalibrated models at all; (b) the premise in GAPS of "three shifts" is a straw man that the paper should not
  attribute to the literature.
- **Prop. 2(a)**: true by definition of the parameterisation, and its hypotheses never hold in the experiments (tracking
  noise in radii scales as 1/r_px, so Z- has 5x the noise in radii of the training law; this is visible as the floor
  0.238 at Z-). Call it a lemma. **Prop. 2(c)**: I checked the proof. It is correct: with D read from the track,
  P_hat(k) - P(k) = (k + k^2)(h^2 - h_hat^2)/2 = delta (k h)^2 + delta k h^2 + O(delta^2); RMS over [0, tau_H] is
  tau_H^2 / sqrt(5) = 28.6 delta at tau_H = 8; "0.45 delta tau_H^2" and the "6 radii at 20%" in C3 follow. Note that the
  in-box sensitivity (0.3x) combines with the floor in **quadrature**, not additively (0.048 -> 0.061 at 0.5% is
  sqrt(0.048^2 + (0.3 x 0.143)^2) = 0.064). This matters for S-7.
- **Prop. 3**: correct (isometry, triangle inequality, Minkowski) and trivial. It holds because Y is the true future of
  the same episode, so Y(TC) = T Y(C) is automatic for camera transforms. The "certificate" language ("e(TC) <= e(C) +
  SOD") is an upper bound on the error at a transformed camera, requires a labelled error at C, and says nothing about
  conditions that cannot be reached by T (finer time bases). It is the standard "equivariance error" of a learned map.
  **"New metric" is an over-claim**: cite the Lie-derivative equivariance metric (Gruver, Finzi, Goldblum, Wilson,
  ICLR 2023, arXiv 2210.02984, verify) and equivariance-error evaluations in Wang, Walters, Yu (ICML 2022, arXiv
  2201.11969, verify). The novel part is the cam/sim split and its application to action-conditioned world models.
- **Delta over Wang, Walters, Yu (ICLR 2021)**: Section 2 describes it as "space-time scale equivariance". Check what
  group that paper actually uses (I recall scaling of the *magnitude* of the velocity field and a separate spatial scaling
  for fluids; not a Froude-type coupled space-time scaling). If so the sentence is wrong and the delta is bigger and easier
  to state ("they have no coupling of length and time scales through g"); if they do include coupled scaling, the delta is
  smaller. Resolve by reading the paper before freeze; the entry is currently tagged "(verify)".
- **Gravity-as-ruler** (Bieler, Dabral, 2512.02016): the delta (ruler fixes the time gauge of a predictive model per
  clip) is honest but thin; the estimator is the same idea.
- **Missing practical prior**: fps / size conditioning is standard practice in video generators (frame-rate embeddings).
  B3 and A2 are the stand-ins; say so, it strengthens the baselines' legitimacy.

### B-1 (BLOCKING). The central baseline claim is not tested: a test-time-strided baseline closes F+ and L+

C4 and P2 say augmentation cannot reach finer time bases, so F+ and L+ are "where the gap is". That argument is about
*training-time* augmentation. At test time any model trained on coarser time bases can be applied to the temporally
**subsampled** clip (stride b chosen from the estimated T* so that the strided T* is inside the training band; this
uses the gauge that A2 already receives, or even no gauge at all), then its predictions at the strided frames are
interpolated. In E1 impulses sit on even frames, so stride 2 is exact for actions. F+ (T* = 6.25) becomes T* = 3.1 and
L+ (T* = 3.95) becomes 1.98, both inside A0-aug's training band [0.9, 3.5].
The only cost is interpolation. I measured it with `box2d.py` (300 contexts, cubic spline through the even frames of the
*true* trajectory, same horizon and RMS-in-radii metric): median RMS error **0.039 radii at F+**, 0.071 at L+, 0.14 at
ID (p90 0.057 / 0.115 / 0.219). So a strided baseline whose in-band excess is about that of A2 or B3 at ID (0.44)
would score about 0.48-0.52 at F+ and 0.51 at L+, against pi-WM 0.36 and 0.35. The ratio is about 1.4, so P2 (<= 0.7)
fails, and K1's U-half (X(B) <= 1.2 X(pi-WM)) is close to firing. The benchmark's 0.25 at F+ and 0.48 at L+ are
ratios against baselines that were not allowed to do this. (Whatever advantage remains is the in-distribution advantage
of the hard-coded gravity, 0.32 vs 0.44, and that is a different claim.)
**Fix.** Add TTS variants of the strongest uncalibrated models: A0-aug-TTS and A2-TTS (and B3-TTS in Cal). Rule, fixed
in advance: stride b = smallest integer in {1, 2} such that the estimated (or, for A0-aug-TTS, a context-derived) T*/b is
<= 3.5 frames; context built from the strided clip, impulses only on frames divisible by b (true for the E1 generator),
cubic-spline interpolation of the strided predictions to all frames, error measured on all frames. Put them in U.
Restate P2 as "pi-WM <= 0.7 x best of U including TTS". Expect the likely outcome to be O-R1 (P2 fails); write the
paper claim for that outcome now ("calibration-free, no range selection, no test-time resampling logic, and the only
method that extrapolates in size without calibration"), because it is what the data will probably support.

### S-1 (SERIOUS). Prior-art framing

Add the canonicalisation and equivariance-error priors above; relabel C1, Prop. 1(ii)-(iii), Prop. 3 as "elementary
restatements"; drop "new metric" for SOD; say that the new content is the cam/sim split, the clip-estimated gauge, the gauge
error law (C3/Prop. 2(c)), the Froude-consistent MuJoCo protocol (C5) and the empirical map. Resolve the Wang-Walters-Yu
group before freezing. Also note that every "(verify)" citation in Section 2 must pass the LITREVIEW protocol before the
paper, not only before the kill test.

---

## 2. Baselines: which are built to fail, and the strongest fair versions

Facts from the code (`run_sep.py`, `models_g2.py`):
- A0 family: fixed units 3.7 px / 2.5 frames, gravity learned (`known_g=False`), GRU(6->32) context code, fixed per-frame
  integration (4 substeps of 0.1).
- A2: gauge enters as two un-normalised log values concatenated to the GRU code; `cond` is transformed consistently
  under augmentation (good), but only stride/zoom augmentation (no upsampling).
- B4: length unit s R0 and time unit f sqrt(R0/g) with **R0 fixed**; the physical size lambda enters only through the
  `rad/L` input.
- Augmentation: zoom log-uniform [0.5, 2] about the canvas centre on top of a +-25% training law; stride 2 with p = 0.5.
- pi-WM: no augmentation, 6000 steps; the same steps for all.

### S-2 (SERIOUS). The test regime is chosen so that data coverage fails; add the wide-training reference

Training law is lambda, s, f each log-uniform on [0.8, 1.25] (+-25%), tests are 2.5x outside. The problem statement says
"without rendering every scale", but no baseline is trained on the full range. Rendering/simulation is nearly free here
(0.05 ms/frame). Add **A0-wide / A2-wide / B3-wide**: same architecture and budget, training law widened to cover all test
conditions (log-uniform [0.4, 2.5] in each factor, no extrapolation). Report their X_c as a reference line, not as a P-criterion:
it answers "what does coverage buy vs. the prior", which is the first question of any referee. Also widen the
augmentation of A0-aug to log-uniform zoom [0.25, 4] (so that Z+ and Z- are not near the tail of the zoom distribution;
the current [0.5, 2] x training box leaves Z- (r_px 1.48) in a thin tail: density near the edge of [1.2, 11.6]). Note L+ has
T* = 3.95, only 13% above the training maximum 3.5, so the "no augmentation reaches L+" row in 6.1 is mostly the joint
(r_px, T*) direction, not a large time-base shift; the 2.5x "shift" in L is 1.58x in T*.

### S-3 (SERIOUS). B3/B4 are not the strongest calibrated models, and the outcome text misattributes

A calibrated model can compute r_m = r_px / s and T* = f sqrt(r_m / g) itself, which is exactly the oracle gauge: that
model is O (benchmark: X 0.207 at L-, 0.346 at L+, equal to pi-WM). B4 fails along lambda because it normalises by a
fixed R0 and must learn the lambda dependence from +-25% data, not because it is calibrated. So (i) P3 is a test of
"similarity structure vs SI-units structure", (ii) outcome O-R2's explanation "calibration handles size" can never be the
reason P3 fails, (iii) the honest calibrated comparison is pi-WM vs O (price of estimating the gauge: 0.30 vs 0.23 at Z-,
otherwise parity). **Fix.** Add **B5 = calibrated Froude** (gauge from calibration and measured radius; = O with the
tracked radius) as the strongest calibrated baseline and the reference for P4(b); keep B3/B4 as "calibration without
similarity". Rename P3 accordingly; the claim becomes "pi-WM matches calibrated Froude without calibration and beats
SI-unit models in size".

### S-4 (SERIOUS). Separate the gravity prior from the normalisation; strongest fair gauge-conditioning baseline

The ID advantage (X 0.32 vs 0.44 for A2) is caused by gravity -1 being hard-coded, not by normalisation. The code already
has `pi_noG` (normalised, learned gravity); it is not in the Section 5 table. Add it as **A3 = pi-gauge, learned gravity**
(a): it isolates the normalisation; (b) it is the strongest fair version of "gauge as an input": all network inputs
dimensionless, h_f from the gauge, outputs scaled back. A2 as built (log gauge values appended to un-normalised
px features, F+ gauge input out of the training range of the conditioning inputs: log T* = +0.92 vs max +0.34) tests
naive conditioning; keep it, but label it so. Also give A2 and B3 the A0-aug+ upsampling augmentation (currently only A0 gets
it), otherwise "A2 fails at F+" is "A2 was not given the augmentation A0 got".

### S-5 (SERIOUS). 6000 steps is on the steep part of every learning curve

Benchmark ID medians at 1500 vs 6000 steps: pi-WM 1.09 -> 0.37, A0-aug 1.48 -> 0.78, A2 1.39 -> 0.49, B4 1.18 -> 0.35.
Nothing is converged; the augmented baselines see a wider input distribution with the same steps, and pi-WM has a
prior that speeds learning. Part of the measured gap can be sample efficiency. Fix: a convergence control (24 000 steps,
one seed, lr from the grid winner) for pi-WM, A0-aug, A2, B4 and the TTS baseline; report X_c at 6k and 24k; P2/P3/P4
are evaluated at 6k (frozen) but the paper must state whether the ordering is stable at 24k. P2x4 (4x episodes, same
steps and batch) tests only data diversity, not training time; say so.

### M-1. A1 is not a competitor
A1 (length gauge only) is an ablation that is guaranteed to fail on F; it sits in U and so in `min_B in U`. It cannot be the
minimum where it matters, so harmless; move it to ablations.

### A0-aug+ specification gap (see A-4)
Cubic-spline upsampling x1.5 puts impulses at non-integer frames and smooths velocity kinks; the design says "inexact
at contacts" but impulses are inexact too, and how impulses are placed after upsampling is unspecified.

---

## 3. Scene design and the "visual" claim

### What I checked
- Can the test signal be read from the context? The B0 ballistic extrapolation is 15-21 radii off and the simulator
  from the tracked context is 0.01-0.24, so the horizon is not trivial and not unpredictable. Good; L1 is answered.
  Two caveats. (a) The learning problem is tiny: one restitution constant, four walls, known impulses, geometry given
  exactly. pi-WM's ID error (0.37) is 7x the floor (0.048), so the criteria operate on the noise of an undertrained
  network, not on the physics. (b) The box geometry passed to every model is the exact simulator box (`data_g2.py`:
  `box` from `to_px`), not detected from the wall channel; Section 3.1 says "scene geometry from the scene channel as pixel
  extents". Same for the impulses, given exactly in px/frame.
- Train/test windows differ in the dimensionless law: test contexts are the first K frames of an episode (fresh initial
  state, 1 impulse in the context, 2 in the future); training windows start at random times of a 2x episode with 3
  impulses spread over the whole length. Equal for all methods, so not unfair, but "E1 is near stationary" is asserted
  from O's ratios (0.81-1.16), not designed. M-2: state it.

### S-10 (SERIOUS). The vision content of the kill test is nil; the full-study pixel component is unspecified and unbudgeted

- Kill test: classical centroid tracker, exact box, exact impulses, no pixel model. The tracker noise (0.010-0.057 px)
  comes from a clean anti-aliased disk with Gaussian noise 0.02. By Prop. 2(c) the gauge must be within 2%; at F+
  (g_px = 0.095 px/frame^2) that requires sub-0.01-px centroids. Real video has about 10x the centroid noise, and the
  classical estimator's error scales roughly linearly with it (I can show this analytically from the second-difference
  noise; the F+ error would go from 0.37% to several percent). **The result is therefore a statement about a noise level
  that was chosen by the designer and is not varied.** Fix (cheap, no training): add a Step-0 sweep of tracker noise
  {x1, x3, x10} for the classical gauge, reporting the median gauge error per condition, and one pi-WM evaluation at x3
  (reuse trained weights). State the noise level at which pi-WM stops beating the best baseline.
- Actions are specified in px/frame. That is a calibrated interface: a controller issues metric commands and needs (s, dt)
  to convert. "Calibration-free" is true for action-free prediction and for actions already expressed in image units; state
  it, or define actions in Froude-normalised units and say who supplies the conversion.
- Full study: E3 (pixel level) is described in five lines (B6, B7, B8, pi-WM with a "small CNN" gauge head and a frame
  decoder); no architecture, loss weights, resolution handling, or training recipe. The gauge head must reach a median
  2% error from pixels, which is the hardest single number in the paper (regressing curvature to 2% from 12 frames;
  the classical estimator is itself at 0.3-1% on noise-free renders) and it is regressed against the classical estimate
  (so it can at best match the tracker pipeline). The cost estimate (72 process-hours) is an extrapolation from G1 with a
  documented 4x history of overruns. For an IJCV vision issue this is the part reviewers will read first, and it is the
  part with no evidence.
- **Fix.** Add one small pixel-level gate to the kill test (Step 0b, about 2 process-hours): a CNN gauge head on E1
  frames (cropped window around the tracked blob is acceptable but state it), trained on the training law, evaluated at
  all conditions; gate = median |T*_head/T* - 1| <= 2% on ID, Z+ and L+ (and report the rest). If it fails, the paper's
  vision claim is "tracks only" and the design should say now what the title and abstract become. Also replace the exact
  box with a measured box from the wall channel (a 10-line detector) so the pipeline is end-to-end in the kill test.

### B-4 (BLOCKING). E2 as specified is not E2 as benchmarked
`mj_data.py` builds the E2 tracks as the camera projection of the simulated state plus **Gaussian noise** with
sd = max(0.02, 0.1 / r_px) px and a synthetic radius r_px (1 + N(0, 0.01)). There is no rendering and no colour tracker in
the data pipeline that produced every E2 number in Section 10.4 and the P6/G3' thresholds; rendering (`mj_scene.render_track`)
was only used in `mj_bench.py` on 40 contexts, with a different scene (12 frames, ball from frame 0, no launch impulse)
and white-noise-free errors (centroid errors on real renders are correlated across frames, which matters for second
differences). The claim in 10.1 "0.2-1.6% with launch impulse" is on projected tracks with synthetic noise.
Moreover E2 is planar (slide joints, orthographic camera): it is a **second physics engine with soft contacts and a ramp,
not a "rendered 3-D simulator"** (P6 title, Section 11 item 3).
G3' for F+ is 1.6% against a 2% gate (20% margin) on that synthetic-noise basis; with no knob and "failure presumed a
bug", a legitimately worse real-render gauge would stall the test.
**Fix.** Before freezing, run the real rendered pipeline (400 contexts per gated condition) through the exact gauge
code, report G3' and the E_c table from it, and set P6 and G3' from those numbers; or relabel E2 "second engine,
synthetic-noise tracks" and remove the word "rendered" and "3-D". Also state where the budgeted 0.7 process-hours of
rendering is spent, since no code path currently renders.

### Other scene facts to fix
- **L- moved after a failed gate (S-12 / provenance).** `gauge_check.py` as committed uses lambda = 0.25 for L-
  (r_px 0.93, T* 1.25). Running it today: ok 0.807, median |dT/T| **2.2%**, tracker error **0.057 px**. That fails G3 (<= 2%)
  and is the origin of the "0.057 px" quoted in the L2 row of the changelog. `data_g2.py` and the design use lambda = 0.4
  (r_px 1.48, T* 1.58), and Section 10.1's L- row (0.56%, ok 0.982) cannot be produced by the committed script. The
  scene condition was therefore changed after the gauge failed, which is legitimate design iteration but must be
  recorded (DEVIATIONS-style), the script made to match, and the E1 sensitivity to the smallest r_px (0.93 px: gauge
  error 2.2%, flagged 19%) stated as a limit. Two other table inconsistencies: gauge-ok at F- is 0.837 in 8.1 and 0.848
  in 10.1 (rerun: 0.840); see M-3.
- **E2 stationarity.** The launch frame is the even frame obtained by `floor(.../2)*2`, not "closest". At ID this adds up
  to 2 frames (0.8 Froude units), so realised time-since-launch is U[2.8, 3.0] plus 0-0.8 at ID, 0-1.6 at F-, 0-0.4 at F+
  (and is clipped at frame 0 at F+). The stationarity that C6 depends on is therefore only approximate and condition
  dependent. Either launch at odd/even-free frames or state the realised distribution as a check (G6: the realised
  tau_l distributions at ID/F+/L+ differ by <= 0.1 Froude units).

---

## 4. Criteria: consistency, decidability, tuning to the benchmark

Margins recomputed from `results/*.json` (single seed 0, lr 1e-3, 300 contexts; pi-WM numbers use the unrefined estimator
that the design says it will replace):

| Criterion | Benchmark value | Threshold | Margin | Comment |
|---|---|---|---|---|
| P1, worst (F-) | X 0.383 | 1.3 X_ID + 0.05 = 0.467 | 0.085 (18%) | ratio 1.19 vs 1.3 (9% on the ratio) |
| P1 at Z- with raw E | 0.537 | 0.530 | **-0.007** | only passes because the floor 0.238 is subtracted |
| P1 at Z- with floor in quadrature | ratio **1.31** | 1.3 | slack 0.045 abs | decided by the X definition (S-7) |
| P4(b) at Z- | X 0.299 | 1.3 X_O + 0.05 = 0.349 | 0.050 (the additive constant) | 1.3 x 0.230 = **0.299**: point estimate equals the multiplicative bound |
| P2 at F+ | 0.25 | 0.7 | 64% | not tested against TTS (B-1) |
| P2 at L+ | 0.48 | 0.7 | 32% | same |
| P3 at L+ | 0.52 | 0.7 | 26% | B4 is not calibrated Froude (S-3) |
| P6 at L+ / F+ | 0.81 / 0.79 | 0.9 | 10% / 12% | synthetic-noise tracks (B-4) |
| NC2 at L- (E1d) | 0.78 | >= 0.7 | 11% | confounded (S-9) |
| Model gate | 1.06 | 1.25 | 15% | |
| G3 F- gauge ok | 0.84-0.85 | >= 0.80 | 4-5 points | with n = 500 the sampling sd is 1.6 points |

### B-3 (BLOCKING). The outcome table is not total, and some conditions are not mechanical

Enumerating pass/fail vectors shows undefined cells:
- P2 and P3 both fail without K1 firing (K1 needs both halves; also P2/P3 ratios between 0.7 and 0.83 fail P but do not
  fire K1): no row. Same for P2 fail with P5 fail, P3 fail with P5 fail, P4 fail with anything.
- K1 fires, P5 neither passes (< 0.6) nor fails K3 (>= 0.4): O-metric needs P5, O-kill needs K1 and K3 both; the band
  0.4 <= rho < 0.6 with K1 fired has no row.
- P6 failing together with any other failing criterion: no row (O-2D requires "E1 criteria pass").
- K3 contains "any sandwich violation that survives a bug hunt": not mechanical, and the sandwich is a theorem, so a
  violation is by definition a bug and has no information. Remove it from K3 and keep it as control SC.
- NC2 "misbehaves" and a P fails: order of precedence of O-attrib vs O-R1/R2 undefined.
- The inconclusive-band iteration ("steps x 2, n_te x 2, fresh seeds, same rules") gives failing criteria a second
  draw while passing criteria are not redrawn (optional stopping; benefits pi-WM when its borderline criteria are the
  ones that fail). It also leaves unsaid whether steps x 2 applies to all methods.
**Fix.** Write the decision function as code **now** (inputs: the vector of P/K/NC/gate booleans and the ratios), enumerate
all 2^k combinations in a test, assert every one maps to exactly one outcome with a stated claim, and commit it with the
design. Replace the rerun by: either pool both runs for every criterion, or rerun *everything* once and decide on the
pooled data. Apply the "steps x 2" fix to all methods.

### S-6 (SERIOUS). Statistics: seed variance is unmeasured and the margins are thin and tuned

- The thresholds (1.3, 0.05, 0.7, 0.9, 1.25) were set on the same single-seed run to which they are compared, with the
  additive 0.05 evidently chosen to clear Z- (P4(b) equals the multiplicative bound exactly) and F- (P1). This is not
  wrong, but then the kill test is largely a replication that is likely to pass, and the criteria where failure is
  plausible (P2, K1, P5) are exactly those where baselines were missing (B-1, S-5) or the criterion is weak (B-2).
- Seed variance of an MLP trained for 6000 steps on 4000 episodes is unknown. P1's margin at F- is 9% on the ratio; P4(b) at
  Z- is 0.05 on a quantity (0.30) whose seed sd I would expect to be of that order. About 35 inequalities (P1: 6 conditions x
  2 seeds; P4(b): 7 x 2; P4(a): 4; P2, P3, P6) must hold simultaneously; the probability that all pass is plausibly well under
  1 even if the effect is real. Conversely, for the claims that could fail (P2) the threshold has a 3x margin against the
  wrong baseline set. That is neither "near-guaranteed pass" nor "near-guaranteed fail": it is unknown, which is the problem.
- Bootstrap intervals over contexts capture test-set sampling but not training-seed variance; they are "reported next to"
  point estimates and used by nothing.
**Fix.** (1) Before freeze, run the benchmark for a second seed (and a third for pi-WM, A2, B4, A0-aug on E1; about 12
trainings = 2.6 process-hours, 40 minutes wall on 4 cores) and re-derive each margin as (threshold - mean) / seed sd.
Frame thresholds so that passing under the null "no effect" is improbable and under the benchmark effect probable:
state the target power. (2) Decide by a rule that uses the interval: pass = point estimate under the threshold **and** the
90% interval (hierarchical: bootstrap contexts within seed, then seeds) not above the threshold; "inconclusive" otherwise.
(3) Report the realised seed spread in the paper. (4) Use 3 seeds in the kill test for pi-WM and the top-2 baselines per
criterion if the compute for it is accepted (about +3 process-hours).

### S-7 (SERIOUS). The excess definition decides at least one outcome

X_c = E_c - E_c(R-sim) subtracts a floor that varies 17x across conditions (0.014 at Z+, 0.238 at Z-). Errors combine in
quadrature (Prop. 2(c), the 0.048 -> 0.061 example), not additively. Using raw E, pi-WM fails P1 at Z- by 0.007. Using the
quadrature excess sqrt(E^2 - floor^2), the Z- ratio is 1.31 (P1 would be at 0.045 slack). Z- is also the condition where P4(b) is
tightest. The choice was not made independently of these numbers. Fix: pick one definition now, argue it (quadrature is
the better-founded for independent error sources; or a per-context paired difference, which has no sign problem), re-derive
the thresholds with a second seed, and report P1 and P4(b) under the three definitions (linear, quadrature, raw E)
as a robustness line. Because the median of per-context RMS errors is not additive across sources, the per-context paired
form (median of e_i(M) - e_i(R-sim)) is safest.

### S-8 (SERIOUS). Medians hide the failure mode the design most worries about

All criteria use the median over contexts. At F- 15-16% of contexts abstain and receive T* = 2.5 frames (the mid-camera
value; the true T* is 1.0): a catastrophic error for them. The median ignores them, "no selective reporting" is formally
satisfied but the abstention is invisible to every criterion. The fallback itself is not equivariant (it injects a fixed
camera). Fix: add per-condition criteria on the 90th percentile (or mean clipped at 10 radii) and on the flagged fraction;
P1 on E_c(90%) with a looser constant; replace the fallback by something equivariant or by explicit abstention (the model
outputs "no prediction") and report coverage-conditional error.

### S-9 (SERIOUS). The negative controls are weaker than described

- **NC2 is confounded.** On E1d the estimated-gauge pi-WM degrades on F- and F+ (ratios 1.5, 1.8), which are *similar*
  shifts, because the gauge estimator assumes pure gravity (design 10.3). The L- and L+ degradation therefore mixes
  non-similarity with estimator bias, and "advantage disappears" has two explanations. Use the oracle-gauge model O on
  E1d (it removes estimator bias) and compare its L degradation to its F degradation on the same scene: only the
  former should be present. The NC2 threshold (X(pi-WM) >= 0.7 X(A0-aug)) reuses the 0.7 of P2/P3 with a benchmark margin
  of 11% at L- (0.78) and depends on the strength of the drag (Pi_c shifts only 0.15 -> 0.095/0.237); with a weak drag the
  ratio stays below 0.7 for reasons unrelated to attribution. Also the baseline moves: A0-aug's L+ excess ratio is 1.3 in E1
  and 1.1 in E1d, so the ratio of ratios (0.36 -> 1.05) is as much baseline as pi-WM.
- **NC3 (E2u) is admitted unusable**, so the claim "two non-similar controls" (L5) is one.
- **G5 is tautological in E1.** `sod_eval.truth_sod()` compares two simulations with the *same* dimensionless initial state
  and the *same* h_f; with `pic = 0` they are identical, so "0.000 in E1" is code, not evidence; the E1d value (0.704) says
  how different two drag constants are. It never applies the zoom/stride transforms of Section 3.7 to rendered tracks.
  Fix: G5 should render both clips (lambda = 1 at camera A, lambda = 1/4 at the camera that realises Fr_{1/4}) with
  independent noise draws, run the exact simulator from the tracked contexts, and report SOD (expect about the perception
  floor in E1, > 0.3 in E1d).
- **NC1** (fixed mid-camera gauge must violate P1 at >= 4 of 6 conditions) is near-certain (gravity -1 in the wrong units
  is wrong by a factor 6 at Z-) and uninformative; harmless. `pi_noG` is the informative one (S-4).

### B-2 (BLOCKING). P5 does not test the metric claim

- In the benchmark's 18-model zoo, Spearman(SOD, e(TC)) = 0.76 but Spearman(**ID validation error**, e(TC)) = **0.85** and
  Spearman(ID error, SOD) = 0.41. A trivially available label-based quantity beats SOD as a predictor of the error at the
  transformed condition, so P5 = 0.6 can be passed without SOD adding anything. The criterion must be "SOD predicts the
  extrapolation gap or X_c beyond what ID error predicts".
- The zoo is clustered: pi-WM, O and B4 have SOD about 0 on Z by construction; 3 clusters (equivariant by design,
  augmented, plain) explain most of the rank correlation. Among the 13 non-equivariant models the correlation with e(TC)
  is 0.70 (with the gap 0.79; at 6000 steps 0.96 with n = 5 or so). With 72 models (12 methods x 3 checkpoints x 2 seeds) the
  effective sample size is about 12; pooled Spearman is anti-conservative; use a block bootstrap by method.
- P5 uses the same transforms as the augmentation of A0-aug/A2/B3/P2 (zoom, stride 2): those models are trained to be
  invariant to them, so SOD measures training coverage, not the capability to extrapolate.
- SOD is computed on ID contexts only (D_sod). The claim in 8.5 ("certifies their extrapolation gap") concerns
  unseen conditions. For a time base finer than training, T = S_b cannot be applied to a training-camera clip; the
  certificate must be computed on **unlabelled clips from the test camera**: e(F+) <= e(S_2 F+) + SOD_{S_2}(F+ clips),
  with the first term known from the labelled validation at T* = 3.1 and the second computed label-free on F+ clips. That is
  the test that should be pre-registered.
- Mechanical coupling: SOD <= e(TC) + e(C) and SOD >= |e(TC) - e(C)|, so a positive correlation with e(TC) is partly
  guaranteed by Prop. 3 itself.
**Fix.** P5': over the zoo, (i) Spearman(SOD_cam on the *test-condition clips* via the in-range transform, X_c) >= 0.6, (ii) the
partial rank correlation of SOD with X_c controlling for ID validation error is >= 0.3 (or SOD's Spearman exceeds ID error's by a
stated margin), (iii) reported with a method-level block bootstrap interval, (iv) pre-state which checkpoints/lrs enter.
K3 then fires when (i) < 0.4.

### Other criteria remarks
- P4(a) only tests Z-, Z+, F-, L- against U (benchmark worst 0.72). OK once TTS and wide references are added.
- P6 mixes E with X (justified by floors), uses A0-aug for F+ and B4 for L+ whereas P2/P3 use min over sets; the E2
  baseline set is {A0-aug, A2, B4}, so "best uncalibrated" in E2 is not best. Use min over the E2 set for both and add the
  TTS variant.
- K2 (> 2 X_ID + 0.1) is 1.7x the largest benchmark ratio; it can essentially only fire on a pipeline fault. That is fine
  for a *kill*, but it means the only real decision happens in P1-P6, where the margins are thin (S-6).
- O-metric text "pi-WM is the reference model with SOD near 0" is false in the benchmark: pi-WM's mean SOD_cam is 0.17
  with S2 0.34 (A0-aug: 0.45; O: 0.31). Zoom SOD is 0 only because noise is scaled with the track (S-11).

---

## 5. Statistics checklist

- Seeds: 2 for the kill test, unmeasured variance. See S-6.
- Contexts: 500 per condition; median CI is fine; paired by context. Same contexts for all methods: good.
- Multiple comparisons: the P criteria are an intersection (no inflation of false pass), but (a) `min over B` of noisy
  seed-averaged estimates is biased low (winner's curse), which is conservative against pi-WM; (b) pi-WM must pass per seed
  against two-seed baseline means, again conservative; (c) the inconclusive-band redraw is anti-conservative. Net effect
  unknown; the clean fix is S-6 plus B-3.
- `mean` entries in the benchmark clip at 100 radii (`run_sep.evaluate`), the design says "mean" with no clip; P5 uses means
  (heavy-tailed) while the primary metric is the median. State the clip and the aggregator for the zoo.
- No equivalence margin is stated for "parity" claims (P4: "no loss elsewhere"); 1.1 is the margin, state it as an
  equivalence bound (TOST on the paired difference).

---

## 6. Compute: is 18 process-hours credible?

Arithmetic checks: 36 x 6000 x 0.13 s = 7.8 h and 12 x 6000 x 0.021 s = 0.42 h: correct. Per-step times were measured with
4 concurrent single-thread processes (`queue.sh` uses `xargs -P 4`), so the "contention factor 1.0" claim rests on actual
runs; I accept it. The G1 overrun causes (grid x hidden 256 x 3-9x oversubscription) are addressed.
What is missing or optimistic:
- **A0-aug+** upsamples to T* up to 7: horizons up to 56 frames x 4 substeps per frame for the raw models (4 substeps per
  frame regardless of T*), so about 2-2.8x the substep count for those samples; the 0.13 s/step figure does not cover it
  (+0.3-0.5 process-h).
- New items required by this review: TTS baselines (no extra training, inference only), A3 (pi_noG) 4 trainings, B5 4,
  wide-range versions of A0-aug/A2/B3 6, convergence control 5 x 4x steps (about 4.4 h), second/third benchmark seed (2.6 h),
  pixel gauge-head pilot (about 2 h), noise sweep (minutes), real-render E2 (0.7 h + integration). Realistic total
  **about 30-35 process-hours**, 8-9 h wall on 4 cores, times the 1.3 factor already included in the 18; budget 40.
- The evaluation script that Section 8 says is frozen "with the commit" does not exist (`summarize.py` prints a table).
  Freezing a spec before running its decision code on the benchmark outputs is how G1's notes.md accumulated
  operationalisations. Implement `eval_g2.py`, run it on the benchmark outputs, and only then freeze (B-3).
- E2 cost: 3000 training episodes x 2x length + 3500 test + E2u has 1.4-1.5M frames if E2u re-renders (the estimate 0.8M
  covers one scene); and none of this code path exists (B-4).
- Schedule: Dec 17 freeze, Dec 18-19 implement, Dec 20 verdict is not credible with these additions; plan 5-6 days.
- Full study: 150-160 process-hours with the E3 pixel-level estimate unbenchmarked (S-10). Gate E3 on a measured step time
  before freeze of the full study, and say what is dropped if the gate (<= 100 process-hours) fails.

---

## 7. Ambiguities an implementer would have to guess

- **A-1.** P4(b)/P1: is X_c(O) and X_ID(pi-WM) per seed (paired) or seed-averaged? Text only fixes baselines as seed-averaged.
- **A-2.** E1d and E2: "lr from E1": which lr (per method, per seed, selected on D_val of E1)? Does E2 use a tuning grid?
- **A-3.** "Steps x 2" in the model gate and in the inconclusive band: for pi-WM only, or all methods?
- **A-4.** A0-aug+: how are impulses mapped under x1.5 upsampling, is the target upsampled too (spline smears contacts), is
  the horizon in training windows upsampled, which fraction of training windows are upsampled, and does the gauge metadata
  for A2/B3 transform with it? What is the effective T* range (T* up to 7 requires up to 56-frame rollouts)?
- **A-5.** P2x4: 4x the episodes with the same 6000 steps and batch 64?
- **A-6.** D_sod: context placement (the benchmark puts the base context end at frame 22, not 11, so contexts differ from
  D_te), which lr/checkpoint is in the zoo (lr-selected per method and seed, but are checkpoints of the *non*-selected lr
  runs included?), cam vs sim metadata for B3.
- **A-7.** "Mean e(TC)" and "mean SOD" aggregation across the four transforms and across contexts; clipping of outliers;
  is Z_2 (needs upsampling on pixels) in the track-level mean? (yes in the benchmark).
- **A-8.** E2 tracker on rendered frames: threshold on the colour weight, handling of frames where the ball merges with the
  blue ramp or the green wall, treatment of radius when partially clipped, ceiling contacts; none is specified because
  the benchmark used synthetic noise.
- **A-9.** E2 launch time rounding (even-frame floor vs "closest"); K = 16 at F- gives 3-4 frames of flight, hence the
  ungated status: what is reported for ungated conditions in the criteria (not used) and in P6?
- **A-10.** Fallback when `gauge_ok = 0`: T* = 2.5 for pi-WM and O? O uses the true gauge (no fallback). For A2, what
  gauge input does a flagged context get?
- **A-11.** Floors: R-sim "with the true gauge" and known e and geometry; for E1d it must include drag; for E2 the floor
  is MuJoCo itself started from the tracked state (mj_floor.py), which is not "the true simulator" (soft contacts amplify
  the noise); is the E2 floor in any criterion? (No: P6 uses E.) State it.
- **A-12.** Bootstrap: resample contexts jointly across methods (paired) within a seed, and then how are the two seeds
  combined for the interval? ("Reported", not decisive; see S-6.)
- **A-13.** What happens at G3 if the median dT is 2.1%: "presumed bug, fix and rerun" with no knob (6.3 says no knobs for
  E2). Define who decides and what may change; otherwise the gate is a hidden degree of freedom.
- **A-14.** Camera roll and gravity direction: gravity is assumed along image y (upright camera). Say so (S2 is only about
  projection and plane).
- **A-15.** `n_fut = ceil(8 T*)` frames: at F- only 8, at F+ 50; the RMS is over frames, so conditions weight Froude time
  equally; but frames per context differ 6x. State that the error is per-context.

---

## 8. Minor items

- **M-1.** A1 belongs to ablations (above).
- **M-2.** State the train/test window and impulse-count mismatch (Section 3).
- **M-3.** Inconsistency 8.1 "min ok 0.837 (F-)" vs 10.1 0.848 vs rerun 0.840; and Section 6.1 L- lambda 0.4 vs
  `gauge_check.py` 0.25.
- **M-4.** The design's own caveat (E1 caches built before the LS-refinement; pi-WM numbers use the unrefined estimator)
  means the thresholds were derived with code that is not the frozen code. Rebuild the E1 caches with the refinement
  and re-derive every margin before freeze (this fits with the second benchmark seed, S-6).
- **M-5.** Perception floor of SOD: "0.15 residual" in the text; the table of SOD in the results shows S2 and Fr SOD of
  0.31-0.37 for pi-WM/O, 0.3 for B4 cam: the exact-simulator SOD from tracked contexts is not reported; compute it (R-sim from
  tracked contexts under S_2) so the floor is a measured number, not an asserted one.
- **M-6.** C6 stationarity claim: report the realised tau_l and the oracle ratios as an automatic Step-0 check.
- **M-7.** The E2 stability limit (damping ratio >= 0.15 for solref time constant 0.01 sqrt(lambda)) means the contacts
  are heavily damped; the "ramp and rolling" scene is a sliding ball without spin (no rotational DOF). Say so in the claims
  ("sliding ball in MuJoCo"), not "rolling".
- **M-8.** Section 8 says "Steps 0-2 are committed before Step 3 is evaluated": add that the *decision code* is committed
  and tested first.
- **M-9.** SOD on pixels (full study): area resampling reduces noise while zoom-out of a real camera does not; the
  track-level Z_{1/2} scales the noise with the track, so SOD_Z cannot detect the noise sensitivity that makes Z- hard
  (floor 0.238). Re-inject noise appropriate to the transformed camera or state that the Z SOD is noise-free by design (S-11).

### S-11 (SERIOUS, SOD validity). SOD transforms hide the noise and cannot reach the interesting direction
Z_{1/2} applied to noisy tracks scales the noise; a real camera at half zoom has the same noise in pixels, i.e. twice
the noise in radii. SOD_Z of pi-WM is therefore 0.01 while the real Z- shift costs 0.30. And the only time-base transform is
coarsening. So SOD cannot see the two failure directions of Section 10 that matter (finer time bases and noise at small
scale). State this limit, add noise re-injection to the transformed tracks (sd in px of the *target* camera, from the
measured tracker-noise-vs-radius law), and compute SOD on test-camera clips as in B-2.

### S-12 (SERIOUS, provenance). Record the L- change and make the committed code reproduce the table
See Section 3: the committed `gauge_check.py` gives an L- gate failure (2.2%, ok 0.807). Record the change of lambda
(0.25 to 0.4) and its reason in `DEVIATIONS_G2.md` and fix the script; otherwise a reader of the repository cannot
reproduce Section 10.1 and the pre-registration appears tuned (it was, mildly; say so).

---

## 9. Proposed minimal revised criteria (for the freeze commit)

1. Baselines: add TTS (A0-aug-TTS, A2-TTS, B3-TTS), B5 calibrated Froude, A3 (pi_noG), wide-range references (reported), 24k-step
   convergence control, A2/B3 with the same augmentation as A0-aug+; put them in U / Cal as appropriate.
2. X definition: per-context paired difference to R-sim, or quadrature; one choice, robustness line for the others.
3. P1 unchanged in form; add tail criterion (90th percentile) and flagged fraction; thresholds re-derived from >= 3 benchmark
   seeds as mean + 2 sd of seed noise.
4. P2 against U including TTS; P3 against Cal including B5 (parity), plus "beats B3/B4".
5. P5' as in B-2; K3 on P5'.
6. NC2 with O on E1d, F vs L on the same scene; G5 with real transforms.
7. Decision function as a tested program; total over all pass/fail vectors; K3 without "bug hunt".
8. Step 0b: pixel gauge-head gate; Step 0c: noise sweep for the classical gauge; E2 rendered pipeline or relabelled.
9. Deviations record for L-; DEVIATIONS file template committed.

---

## 10. Verdict

**Freeze after fixes (major).** Not "major redesign": the experimental skeleton (E1 scene, gauge estimator, substep
network, floors, SOD implementation) is sound and mostly built. Not "abandon": the benchmark shows a real effect that
any reader can check (normalised model flat across 2.5x shifts; plain and augmented models not). But four items must be
resolved before a number is produced: the missing test-time-striding baseline (B-1) which is likely to change P2/K1 and with
it the headline claim; the P5 test that ID validation error would pass better than SOD (B-2); the non-total outcome table (B-3);
and the E2 spec/benchmark mismatch (B-4). Then the serious items: the wide-range and calibrated-Froude references (S-2,
S-3), the gravity-prior ablation (S-4), the convergence control (S-5), seed variance and margin re-derivation (S-6),
the floor definition (S-7), tail criteria (S-8), the confounded controls (S-9), and a minimal pixel-level gate with a noise
sweep (S-10) because the claim for a vision venue currently rests on a hand-engineered tracker on a clean synthetic
render. Written honestly, the paper that this design most likely supports (outcome O-R1 or O-metric) is: a clean symmetry
analysis of pixel world models (two-parameter gauge, quantified gauge-error law, Froude-consistent simulator protocol),
a calibration-free normalised world model that matches calibrated Froude models and beats SI-unit models in size, and a label-free
consistency diagnostic with a precisely stated scope. That is publishable at a good venue as a focused study; it is not
a "world model that extrapolates where augmentation cannot", and the design should be edited so that it cannot be read as promising
that. Estimated additional cost to be ready: 2-3 days of implementation plus about 15-20 extra process-hours; this is
cheaper than another post-mortem.
