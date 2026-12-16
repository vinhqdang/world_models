# Design: pi-gauge world models (pi-WM) and the similarity-orbit defect (SOD) (G2, v1)

Date: 2026-12-16 (v1). Status: specification for review, then freeze. Builds on `GAPS.md` G2 (lines 181-245),
`LITREVIEW.md` (bracketed numbers such as [32] are rows there; works marked "(verify)" are not in the 108 verified rows and
must pass its verification protocol before they are cited) and the G1 post-mortem (`results/kill/KILL.md`, `notes.md`).
Benchmark and sanity-separation scripts are in `research/bench_g2/`; their outputs are in `bench_g2/results/` and quoted in
Section 10.

**Freeze scope (on review).** The commit that freezes this version freezes Sections 7 (metrics), 8 (kill test), 9 (full
study criteria), 12 (implementation constants), the scene definitions of Section 6 and the evaluation script that computes
Section 8 mechanically. Any later change to a threshold, split, condition, metric or constant is a separate dated commit
made before the run it affects, with its reason in `research/DEVIATIONS_G2.md`.

---

## Changelog: lessons from the G1 kill and how G2 answers them

| G1 lesson (KILL.md, notes.md) | Consequence for G2 | Where |
|---|---|---|
| L1. The E1 query frames already contained the event, so simple amortised heads predicted y within 1.5-3 px. | The test signal is the future *after* the context, over a dimensionless horizon tau_H = 8 that contains several wall/floor contacts and two unseen action impulses. A context-only extrapolator (B0, ballistic fit in the estimated gauge) has 15-21 radii error, the information floor (true simulator from the tracked context) 0.01-0.24 radii, so the scene is neither trivial nor unpredictable. Step 0 gates both numbers. | 6.1, 8.1, 10 |
| L2. The literal keypoint autoencoder gave keypoints offset 6-10 px from the objects; a distilled encoder was needed (D1). | No learned perception in the kill test. Every method receives the same tracks from a classical tracker (intensity-weighted centroid and radius) whose error is measured in Step 0 (0.010-0.057 px in E1, 0.03-0.08 px in E2). Learned perception (pixel models, a learned gauge head) is full-study only, behind an alignment gate. | 3.1, 6, 9 |
| L3. Compute was about 4x the budget (tuning grid x hidden 256 x oversubscription). | The budget in Section 10 is built from per-step times measured *under 4-process contention*, includes the tuning grid (2 learning rates, hidden fixed at 128), and runs at most 4 single-thread processes. | 10 |
| L4. Flattened simple baselines were strong. | Baselines are architecture-matched (the same substep network; only the units and inputs differ), include wide augmentation, the estimated gauge given as an *input* (conditioning, A2), known camera calibration (B3, B4) and an oracle gauge. The outcome table (8.5) fixes in advance what is claimed if augmentation or calibration matches pi-WM. | 5, 8.5 |
| L5. G1's positive and negative controls passed, which is what made its K2 verdict trustworthy. | Kept: positive control (oracle gauge), negative controls (gauge removed; two non-similar physics scenes), and a mechanical check of the SOD sandwich inequality (zero violations) precede the criteria. | 8.2 |

---

## 0. Glossary

| Symbol | Meaning |
|---|---|
| r_px | ball (object) radius in pixels; the length unit of the pi-gauge |
| g_px | gravitational acceleration in px/frame^2 = s g dt^2 (s px/m, dt s/frame) |
| T* | Froude time unit in frames, T* = sqrt(r_px / g_px) = f sqrt(r_m / g) |
| h_f | dimensionless frame step 1 / T*; h_sub dimensionless integration substep, in (h0/2, h0], h0 = 0.1 |
| lambda | physical size factor (all lengths of the scene times lambda; Froude-consistent dynamics) |
| a, b | camera zoom factor and temporal stride (frame interval times b) |
| Z, F, L | zoom, frame-rate and physical-size shifts of the test camera/scene |
| pi-units | positions / r_px, time / T*, velocities x T*/r_px; gravity = (0, -1) exactly |
| tau_H | prediction horizon in Froude time units (8) |
| E_c(M) | median over test contexts of the RMS centroid error over the horizon, in true radii, condition c |
| X_c(M) | excess error E_c(M) - E_c(R-sim), R-sim = true simulator from the tracked context and the true gauge |
| SOD_T(M) | similarity-orbit defect of model M under transform T (radii) |

---

## 1. Problem statement (in vision terms)

An action-conditioned world model reads a short clip (K = 12 frames) of a gravity-driven rigid scene and a sequence of
actions, and predicts future frames (in the kill test: the object's image track). Deployed models see clips from
cameras with unknown zoom and frame rate, of scenes of unknown physical size. A model trained on one range of these
nuisances fails outside it (measured: Section 10, A0 grows from 0.77 to 2.06 radii at a 2.5x frame-rate change). The
question is whether the physical similarity of gravity-driven scenes can be built into the model so that it is
correct *by construction* across these shifts, without calibration and without rendering every scale, and whether
the same symmetry gives a label-free test of any world model.

### 1.1 Corrections to GAPS.md G2 (found while designing and benchmarking)

- **C1 (two shifts, not three).** For a model that sees only pixels, zoom (s), frame rate (f) and physical size
  (lambda) act on the clip only through (r_px, T*): zoom moves r_px, frame rate moves T*, physical size moves both
  (r_px x lambda, T* x sqrt(lambda)). In a gravity-only world a lambda-scaled scene is pixel-identical to the
  original scene filmed by a different camera (Prop. 1). The test grid is therefore a grid in the (log r_px, log T*)
  plane; "physical size" is a diagonal direction in it. Physical size becomes a *separate* axis only for models that
  are told the camera calibration (B3, B4), and only similarity makes them extrapolate along it.
- **C2 (SOD under camera transforms needs no physics assumption).** A zoomed or temporally strided clip of a scene is
  a valid clip of the same scene, whatever the physics. For an uncalibrated model, SOD under camera transforms is
  therefore valid for drag, soft contacts or anything else. The similarity assumption enters only when the
  transformed clip is read as a *different physical scene under the same calibration* (SOD_sim, Section 3.5). GAPS'
  "drag must raise the defect" applies to SOD_sim and to pi-WM's extrapolation along lambda, not to SOD_cam.
- **C3 (the gauge must be far more accurate than 20%).** A relative error delta in T* produces a position error of
  about delta tau^2 radii in free flight (Prop. 2(c)), RMS 0.45 delta tau_H^2 over the horizon; at tau_H = 8 a 20%
  error costs about 6 radii RMS in free flight. Inside the E1 box (bounces bound the vertical range) the true simulator
  driven with a wrong T* has median error 0.061 / 0.095 / 0.174 radii at delta = 0.5 / 1 / 2% (0.048 at delta = 0),
  i.e. about 0.3x the free-flight law. The requirement is delta <= 2%; the classical estimator achieves a median of
  0.2-1.0% in E1 (Section 10). GAPS kill criterion (b) is replaced by the Step-0 perception gate (8.1).
- **C4 (the gap must be measured against the strongest baseline in each direction).** GAPS kill criterion (a)
  ("baseline error grows >= 2x") ignores augmentation and calibration. Temporal augmentation by integer striding can
  only *coarsen* the time base; zoom augmentation of tracks is exact and free. Hence augmentation can reach Z-, Z+ and
  F- but not finer time bases (F+, L+). The method claim is concentrated where augmentation cannot reach exactly and
  on calibration-free operation; elsewhere pi-WM is compared for parity.
- **C5 (simulators hide dimensional constants).** MuJoCo is Froude-consistent only if the timestep, the solref time
  constant and the solimp width are scaled (sqrt(lambda), sqrt(lambda), lambda). Measured: with scaling, the
  dimensionless trajectories at lambda in {0.5, 2} match lambda = 1 to a median of 0.000 radii (max 0.05) over 40
  frames; without scaling the median deviation is 1.98 radii (max 8.4). The unscaled solver is kept as a second
  non-similar negative control (E2u).
- **C6 (a fixed-frame context breaks similarity of the *test distribution* in dissipative scenes).** A clip of K frames
  covers K / T* Froude units. If the scene's dimensionless state drifts with time (energy loss, settling), the
  dimensionless state at the context end then depends on T*, which is a dimensionless shift (Prop. 2(b)) that no
  equivariance can remove. Measured in the first E2 design (ball launched at frame 2, then dissipating): even the
  oracle-gauge pi-WM's error grew 1.41x at F+ and 1.26x at L+ (excess over the information floor 2.2x and 2.3x), and
  augmentation looked as good as the gauge; in the stationary design below the same model's ratios are 1.00 and 0.99. E2
  therefore starts the ball at rest and launches it a fixed Froude time (U[2.8, 3.0]) before the context end, with
  K = 16 frames so that the launch is inside the context at every gated condition. E1 is close to stationary (elastic
  walls, e = 0.8, impulses) and keeps the fixed-frame context.

---

## 2. What is new and what is classical (novelty check)

Checked against the 108 rows of `LITREVIEW.md` and a targeted search (2026-12-16) for equivariant world models,
Buckingham-pi learning, scale/time-equivariant networks and physics-informed video models.

| Ingredient | Status | Closest prior (and the delta) |
|---|---|---|
| Froude/Buckingham similarity of gravity-driven rigid scenes | classical | Dimensional analysis. Nothing to claim. |
| A function is units-equivariant iff it is a function of dimensionless groups; learn in pi-space and scale back | classical | Villar, Yao, Hogg et al., "Dimensionless machine learning: imposing exact units equivariance", JMLR 24 (2023), arXiv 2204.00887 (verify); Bakarji et al. [106]; Lee et al. [107] (test-time pi projection, PDE surrogates). These assume the inputs come *with units*. Delta: in video the units (px/m, s/frame) are unknown and are estimated from the clip itself (gravity is the ruler for time). |
| Space-time scale equivariance for learned dynamics | classical | Wang, Walters, Yu, "Incorporating symmetry into deep dynamics models", ICLR 2021, arXiv 2002.03061 (verify): scale-equivariant convs for Navier-Stokes/heat fields on grids with known units, no actions, no gauge estimation. Approximately equivariant follow-up arXiv 2201.11969 (verify). |
| Gravity as a metric ruler from video | classical | Bieler et al. [71], Dabral et al. [72]; 2512.02016 [32] (timing ratio removes scale and frame rate for one law). Delta: here the ruler fixes the *time* gauge of a world model, per clip, and is used for prediction, not for measurement only. |
| Continuous-time video models handling arbitrary frame rates | classical | Vid-ODE, Park et al., AAAI 2021, arXiv 2010.08188 (verify): needs timestamps (known frame interval). Delta: pi-WM needs no timestamps; its dimensionless step is read from gravity. |
| Scale-equivariant CNNs | classical | Sosnovik, Szmaja, Smeulders, ICLR 2020, arXiv 1910.11093; Worrall and Welling 2019 (both verify). Equivariant to spatial scaling only; spatial scaling alone is the *wrong* group for physical size (accelerations do not scale with length under Froude scaling; Section 4). |
| Equivariant / symmetric world models | classical (different group) | Certified World Models [85] (state symmetries), SymRegFlow [108] (camera SE(3)), Park et al., "Learning symmetric embeddings for equivariant world models", ICML 2022, arXiv 2204.11371 (verify), Gonzalez Laiz and Schneider [84] (latent equivariance as faithfulness). None uses the similarity group of the *family* of physical systems acting on pixels, time base and actions. |
| pi-normalised control across body sizes | recent, different task | Kin-pi, arXiv 2612.18220 (verify; found by search, Dec 2026): mass-length-gravity normalisation of humanoid policies, state level, known units. Must be monitored and cited. |
| Scale-cancelling measurements of video world models | recent, evaluation only | "World Models' Last Exam in Physics", arXiv 2610.08791 (verify); [32], [33]. Ratios of measured quantities, no symmetry test of the model's own predictions. |
| **The collapse of zoom, frame rate and physical size into a two-parameter group acting through (r_px, T*) for uncalibrated pixel world models (C1, Prop. 1)** | new as a statement for world models (elementary) | |
| **pi-WM: an action-conditioned world model whose state, actions and integration step live in a gauge estimated from the clip (free-flight curvature and object size), with gravity fixed to -1 and a continuous dimensionless time base** | new combination; modest algorithmic novelty | |
| **SOD for black-box action-conditioned models, the cam/sim split (C2) and the sandwich certificate (Prop. 3)** | new metric; the inequality is elementary | |
| **The delta tau^2 law linking an (implicit) time-gauge error to rollout error, and the implied-gauge diagnostic** | new observation (elementary) | |
| Froude-consistent simulator scaling as a data protocol and the two non-similar controls | new protocol, classical physics | |

The paper says plainly that the method is a principled normalisation; the contribution is the symmetry analysis for
pixel world models, the clip-estimated gauge, the metric with its certificate, and the controlled evidence of where
equivariance helps (finer time bases, physical size for calibrated models) and where it does not (dimensionless
shifts, non-similar physics).

---

## 3. The algorithm

### 3.1 Observation model

A clip C = (I_0..I_{K-1}) with K = 12 frames (E2: 16) and actions u_0..u_{K+N-2}, where u_k is a velocity impulse applied to the
object right after frame k, given in px/frame (an impulse is the only action type that is similarity-consistent without
extra pi-groups; forces would need a mass scale). The model predicts the future N = ceil(tau_H T*) frames; in the kill
test it predicts the object's image track, in the full study also the frames.

**Perception (kill test; identical for all methods).** Intensity-weighted centroid of the object channel (pixels with
value > 0.1 after uint8 quantisation) and radius sqrt(sum I / pi); scene geometry (walls, floor) from the scene channel
as pixel extents. In E2 (MuJoCo, RGB) the object weight is clip((R - max(G, B) - 0.15) / 0.5, 0, 1). No learned
perception (lesson L2).

### 3.2 Gauge estimation from the clip (classical, exactly equivariant)

1. Vertical second differences of the track with known impulses removed:
   d_k = y_{k+1} - 2 y_k + y_{k-1} - u^y_k (image y down, k = 1..K-2); horizontal d^x_k likewise.
2. Free-flight inliers: the densest cluster {k : |d_k - d_j| <= tol, |d^x_k| <= tol} over candidates j with
   d_j > tol0, tol = tol0 + 0.1 |median d|, tol0 = 0.1 px. Contacts produce isolated or one-sided outliers; resting or
   rolling (d = 0) is excluded. At least 3 inliers are required.
3. Refinement: runs of consecutive inlier centres give frame segments; g_px is the common-curvature least-squares fit
   y = a_s + b_s t + (g_px / 2) t^2 over the impulse-corrected segments (separate offset and slope per segment).
4. r_px = median tracked radius over the context. T* = sqrt(r_px / g_px).
5. **Abstention.** If fewer than 3 inliers: retry with 2; if that fails the gauge is flagged (gauge_ok = 0) and T* falls
   back to the training-median T* (2.5 frames). Flagged contexts stay in every evaluation (no selective reporting); the
   flag rate is reported per condition. A clip with no free flight does not identify T* (Prop. 1(iii)); the fallback
   makes this visible as error, not hides it.

Steps 1-4 commute exactly with zoom (all quantities scale by a) and stride (g_px x b^2), up to pixel noise; this is what
makes pi-WM equivariant by construction. **Full-study variant (pixel models):** a learned gauge head (small CNN on the
context frames -> log r_px, log g_px) trained with (i) regression to the classical estimate on gauge_ok clips and (ii) a
self-consistency loss || head(T_{a,b} C) - head(C) - (log a, log a b^2) ||^2 over random camera transforms; it must pass
the gate median |T*_head / T* - 1| <= 2% before any pixel model uses it.

### 3.3 pi-space state

Positions P_k = ((x_k - x_left) / r_px, (y_floor - y_k) / r_px) (y up), scene geometry in radii (box W, Hb; ramp
endpoints in E2), h_f = 1 / T*, impulses u'_k = (u^x_k, -u^y_k) T* / r_px. Initial state at the last context frame:
p = P_{K-1}, v = (P_{K-1} - P_{K-2}) / h_f - (0, h_f / 2) (exact for free flight under unit gravity; impulses that act
after frame K-2 are already inside the difference).

### 3.4 Dynamics in pi-space

For each future frame: v <- v + u'_k; then n = ceil(h_f / h0) substeps of size h = h_f / n. For h_f >= h0
(T* <= 10 frames) h lies in (h0/2, h0] whatever the camera; for slower time bases h = h_f < h0 (a stated limit: T* > 20
frames gives h < h0/2, outside the training range of h). Training covers h in [0.077, 0.100]; the kill-test grid
(T* in [1, 6.25]) needs h in [0.078, 0.100]. Each substep:

    x  = [p/10, v/3, W/10, Hb/10, rho, 10 h, dist(p)]          (dist = signed distances of the ball surface to the 4 walls,
                                                                  rho = object radius in the gauge = 1 for pi-WM)
    v <- v + h (0, -1) + f_theta(x)                             (gravity is exactly -1 in pi-units; f learns contacts)
    p <- p + h v

f_theta: MLP 12 -> 128 -> 128 -> 2, SiLU, last layer initialised to zero. The decoder maps back to pixels:
x = x_left + r_px p_x, y = y_floor - r_px p_y. Because h stays in a fixed interval for every camera and every physical
size, the network's input distribution in pi-space is the same for all similar scenes (Prop. 2).

**Hidden dimensionless parameters (full study).** Restitution e, friction mu and mass ratios are pi-groups; a GRU
context encoder over the pi-space context (positions, h-normalised first and second differences) produces a code
appended to x. **Extra pi-group (full study, drag extension):** for a scene with one known extra dimensional constant
(linear drag c, in 1/s, with known frame interval), Pi_c = c dt T* is computed per clip and appended to x.

### 3.5 Training

Loss: mean squared pi-space position error over the predicted frames (equivalently, px error / r_px), masked to valid
frames. Windows: K context frames followed by min(H_cur, available) frames from a random start; curriculum H_cur = 6
frames (first 25% of steps), 12 frames (next 25%), then all available frames. Adam, lr in {1e-3, 3e-4} (tuning grid,
selected on the in-distribution validation loss only), cosine decay, batch 64, 6000 steps, gradient clipping at 1.0,
hidden 128 (fixed). Every learned method uses the same windows, curriculum, steps, batch and grid.

### 3.6 Test-time use

Track, estimate the gauge, map to pi-space, roll out, map back. No calibration, no timestamps, no retraining. Cost per
context: one gauge fit (< 1 ms) and N x n substep MLP calls.

### 3.7 Similarity-orbit defect (SOD)

For a model M (any action-conditioned predictor, black box allowed) and a context C with actions, a transform T acts on
the clip and its actions: zoom Z_a (image coordinates about the image centre x a, impulses x a), stride S_b (keep every
b-th frame, impulses x b, impulses only on frames divisible by b), and the Froude transform Fr_lambda = Z_lambda o
S_{1/sqrt(lambda)} (lambda = 1/4: zoom 1/4 and stride 2). Let T^{-1} map predictions back (divide image coordinates by
a about the centre; strided future frame j matches original future frame b j).

    SOD_T(M; C) = RMS_j || T^{-1}[ M(T C) ]_j  -  M(C)_{b j} ||  /  r_px(C),   j = 1..ceil(tau_H T*(C) / b)

in radii of the untransformed clip. SOD_T(M) is its mean over contexts. **SOD_cam:** calibration metadata given to the
model (if any) are transformed with the clip (s -> a s, f -> f / b). **SOD_sim:** metadata are kept; the transformed
clip is then read as a different physical scene filmed by the same camera, which is a valid clip only under similarity.
For uncalibrated models the two coincide (C2). Transforms in the kill test: Z_{1/2}, Z_2, S_2, Fr_{1/4} (all exact on
tracks; on pixels Z_{1/2} and S_2 are exact up to area resampling, Z_2 needs upsampling and is reported separately).
**Implied gauge (diagnostic).** On contexts whose predicted future starts in free flight, fit the gauge of the model's
own first predicted frames with Section 3.2; the relative implied-gauge error delta_M = T*_M / T* - 1 predicts its
extrapolation error through Prop. 2(c).

### 3.8 Pseudocode

    def pi_wm_predict(frames, actions_px):
        tracks, radii, geometry = track(frames)                       # 3.1, classical
        r, g, ok = estimate_gauge(tracks[:K], actions_px[:K], radii)  # 3.2
        T = sqrt(r / g) if ok else T_train_median
        P, geo, hf, u = to_pi(tracks, geometry, actions_px, r, T)     # 3.3
        p, v = P[K-1], (P[K-1] - P[K-2]) / hf - (0, hf / 2)
        out = []
        for k in range(N):
            v += u[K-1+k]; n = ceil(hf / 0.1); h = hf / n
            for _ in range(n):
                v += h * (0, -1) + f_theta(features(p, v, geo, h)); p += h * v
            out.append(from_pi(p, geometry, r))                       # px
        return out

    def sod(M, C, T):                                                 # 3.7
        return rms(T.inverse(M(T(C))) - M(C)[T.matched_frames]) / radius(C)

---

## 4. Theory

Standing assumptions. **S1** (scene class): rigid bodies in a static environment, Newtonian mechanics, uniform gravity g;
every other constitutive parameter is dimensionless (restitution, Coulomb friction, inertia ratios, mass ratios,
shape ratios). **S2** (camera): orthographic projection with scale s px/m onto a plane parallel to the motion, frame
interval dt; a perspective camera is covered only to first order in (depth range / distance), which is checked in E2.
**S3** (actions): velocity impulses at frame boundaries. **S4** (observation): the predictor sees pixels and actions
in px/frame only, unless it is said to receive (s, dt) ("calibrated").

Status labels: **[classical]**, **[classical, new use]**, **[new, elementary]**, **[remark]**.

### Proposition 1 (similarity reduction for pixel world models) [classical core; (ii)-(iii) new, elementary]

(i) Under S1-S3, the clip and the impulse sequence produced by scene S filmed at (s, dt) equal those of the
Froude-scaled scene S_lambda (lengths x lambda, initial velocities x sqrt(lambda), impulses x sqrt(lambda)) filmed at
(s / lambda, dt sqrt(lambda)). The clip depends on (s, dt, lambda) only through the two numbers r_px = s r and
T* = sqrt(r / g) / dt (equivalently g_px = s g dt^2), and the dimensionless trajectory P(tau) = x(tau T*)/r_px is the same
for all of them.

(ii) Let G = R_+^2 act on clips by zoom and time-base change (a, b): r_px -> a r_px, T* -> T* / b. The family of clips
of S1-scenes is G-invariant, and for every S1-scene the correct future commutes with G. A predictor M is G-equivariant
if and only if M = D_gauge o F o Phi_gauge, where Phi_gauge maps a clip to pi-units with a gauge (r_px, T*) that
transforms as (a r_px, T*/b), F acts on pi-units only, and D_gauge maps back (this is the units-equivariance
characterisation of Villar et al. 2023 for the two units length and time, applied with the units *estimated from the
clip*). Any equivariant gauge estimator gives the same class; Section 3.2's estimator is one.

(iii) *Identifiability.* From an S1 clip alone, lambda is not identifiable (by (i)); T* is identifiable iff the clip
contains three consecutive frames of free flight of some object (or another motion whose dimensionless acceleration is
known, e.g. a pendulum of visible length). If the scene has one further dimensional constant (linear drag c in 1/s,
a contact stiffness, a texture of fixed size in px), G-invariance of the *family* holds only if that constant is
transformed as well; with c fixed, S_lambda is not similar to S, and lambda becomes identifiable through the extra
pi-group Pi_c = c sqrt(r / g).

*Proof sketch.* (i) Substitute x = lambda x', t = sqrt(lambda) t' into the equations of motion and contact laws of S1:
gravity is invariant, all other laws are dimensionless; projection divides lengths by s and sampling divides time by dt.
(ii) "If": composition of equivariant maps. "Only if": F := Phi o M o Phi^{-1} restricted to the gauge-fixed slice
(r_px = 1, T* = 1) is well defined because G acts freely and transitively on the gauge values, which is the standard
section argument. (iii) Free flight gives y_{k+1} - 2 y_k + y_{k-1} = g_px; without free flight and without a known
dimensionless acceleration, every T* is consistent with the clip (rescale time along the orbit). The drag statement is
(i) with an extra constant. ∎

*Status.* (i) is Froude/Buckingham similarity [classical]; (ii) is Villar et al.'s characterisation [classical, new use:
units unknown, estimated from pixels]; (iii) is elementary dimensional analysis stated for clips [new, elementary]. The
consequence C1 (zoom, frame rate and size are two shifts for uncalibrated models) is the point vision readers need.

**Remark 1 (spatial scale equivariance is the wrong group).** A model equivariant to spatial scaling alone
(x -> a x with time fixed) maps a free fall with acceleration g_px to one with a g_px: correct for a camera zoom, wrong
for a physical size change (Froude: g_px fixed for fixed camera, time stretched by sqrt(lambda)). Scale-equivariant CNNs
therefore handle Z but not L or F; this is tested (B6, full study).

### Proposition 2 (what the pi-gauge guarantees, and what it does not) [new, elementary]

Let Q be the training law of the dimensionless scene and initial state (box in radii, P_0, V_0, impulses in pi-units),
and let F be the learned pi-space rollout with RMS horizon error e_F(z) on z ~ Q. Consider a test condition c with
gauge (r_c, T*_c) and dimensionless law Q_c, and let pi-WM use estimated gauges with relative errors
delta_r = r_hat/r - 1 and delta_T = T_hat/T* - 1.

(a) *Exact transfer.* If Q_c = Q, delta_r = delta_T = 0, the substep h stays in the training interval, and tracking
noise in radii has the same law, then the error of pi-WM at c in radii has the same law as in training, for every
(r_c, T*_c): no dependence on the size of the zoom, frame-rate or (in an S1 world) physical-size shift.

(b) *No guarantee for dimensionless shifts.* If Q_c != Q (a different box shape in radii, different dimensionless speeds,
different restitution) the guarantee is the ordinary one of the learned F on Q_c; similarity gives nothing. Likewise
under non-similar physics (Prop. 1(iii)) a lambda-shift is a shift of Pi_c, i.e. a dimensionless shift.

(c) *Gauge-error law.* In free flight, a time-gauge error delta_T changes the predicted dimensionless position at time
tau by +delta_T (tau^2 + tau h_f) + O(delta_T^2 tau^2) (y up: the model believes less time has passed), i.e. by about
delta_T tau^2 radii; the RMS over a horizon
[0, tau_H] is tau_H^2 delta_T / sqrt(5) (= 28.6 delta_T at tau_H = 8). A length-gauge error delta_r adds about
delta_r |P| (positions are read in units of r_hat). The same law applies to the *implicit* gauge of any uncalibrated
model, which must infer T* from the clip; this is the mechanism behind the baselines' extrapolation errors and the
basis of the implied-gauge diagnostic. (Measured in the E1 box with the true simulator: median error 0.048, 0.061,
0.095, 0.174 radii at delta_T = 0, 0.5, 1, 2%; bounces make the in-box sensitivity about 0.3x the free-flight law.)

*Proof of (c).* With h_hat = h / (1 + delta_T) and D = P_0 - P_{-1} = V_0 h + h^2/2 read exactly from the track, the
initial-state formula of 3.3 gives V_hat_0 h_hat = D - h_hat^2/2, so P_hat(k) = P_0 + k D - (k + k^2) h_hat^2 / 2 against
P(k) = P_0 + k D - (k + k^2) h^2 / 2; hence P_hat(k) - P(k) = (k + k^2)(h^2 - h_hat^2)/2 = delta_T (k h)^2 + delta_T k h^2
+ O(delta_T^2) in the vertical coordinate
(the horizontal coordinate is unaffected in free flight: the velocity read in px/frame is exact and the time per frame
cancels). RMS over tau uniform on [0, tau_H]: sqrt(mean tau^4) = tau_H^2 / sqrt(5). ∎

*Status.* (a) is the transfer property of an invariant parameterisation [classical mechanism, new statement for
clip-estimated gauges]; (b) and (c) are elementary; (c) is the quantitative reason GAPS' 20% gauge tolerance was wrong
(C3).

### Proposition 3 (SOD sandwich) [new use, elementary]

Let T be a camera transform (zoom a about the image centre and/or stride b) and assume the true future map Y commutes
with it, Y(T C) = T Y(C) (always true for camera transforms, Prop. 1, for every physics; true for SOD_sim only under
S1). Measure errors in radii of the respective clip and match frames as in 3.7. Then for every context C:

    | e(T C) - e(C) |  <=  SOD_T(M; C)  <=  e(T C) + e(C),

where e(C) is the RMS error of M over the matched frames. Hence e(T C) <= e(C) + SOD_T(M; C): an upper bound on the
error at an unseen camera/time base from the error at the training camera and a label-free quantity, and
SOD_T >= |extrapolation gap|.

*Proof.* T^{-1} is an isometry from radii of T C to radii of C on matched frames; apply the triangle inequality to
T^{-1} M(T C) - Y(C) and M(C) - Y(C), then take RMS (Minkowski). ∎

*Status.* Elementary; new as a label-free certificate for world models. **What it cannot do:** SOD = 0 does not imply
a correct model (pi-WM with poor dynamics has SOD near 0); SOD bounds the *extrapolation gap*, not the error. The kill
test therefore checks the sandwich mechanically (zero violations, as an implementation control) and tests empirically
whether SOD *ranks* models by their error at the transformed conditions (P5).

### Summary of status

| Result | Status |
|---|---|
| Prop. 1 (i) | classical (Froude/Buckingham) |
| Prop. 1 (ii) | classical characterisation (Villar et al. 2023), new use with clip-estimated units |
| Prop. 1 (iii), Remark 1 | new, elementary |
| Prop. 2 (a) | classical mechanism, new statement; (b), (c) new, elementary |
| Prop. 3 | elementary; new use as a certificate |
| Whether pi-WM beats augmentation, conditioning and calibration where it matters | empirical (P2, P3) |
| Whether SOD ranks models | empirical (P5) |

---

## 5. Baselines and references

### 5.1 Methods (kill test unless marked full study)

All learned track-level methods except P1/P2 share the substep network, windows, curriculum, steps, batch, hidden size
and tuning grid of 3.4-3.5; they differ only in the units in which the network sees the clip and in extra inputs. This
is lesson L4: the comparison isolates *what the gauge does*, not architecture.

| Id | Method | Units seen by the network | Extra inputs | Calibrated? | Purpose |
|---|---|---|---|---|---|
| B0 | Ballistic extrapolation in the estimated gauge | pi | - | no | scene is not solved by extrapolating the context (Step 0) |
| R-sim | True simulator from the tracked context with the true gauge | pi | true geometry, e | oracle | information floor; defines X_c |
| O | pi-WM with the oracle gauge (true r_px, T*) | pi | - | oracle | positive control; upper bound for pi-WM |
| A0 | No gauge ("raw") | px / (3.7 px), frames / 2.5 | GRU context code (32) | no | plain model in fixed pixel/frame units; learned gravity |
| A0-aug | A0 + augmentation | as A0 | as A0 | no | zoom a ~ logU[0.5, 2] about the image centre, stride b in {1, 2} (p = 0.5), applied to the tracks (exact) |
| A0-aug+ | A0-aug + temporal upsampling | as A0 | as A0 | no | additionally cubic-spline upsampling x{1.5, 2} (p = 0.25 each; inexact at contacts): the strongest attempt to reach finer time bases by augmentation |
| A1 | Length gauge only | px / r_hat, frames / 2.5 | GRU code | no | ablation: is the time gauge needed? |
| A2 | Gauge as an input | as A0-aug | (log r_hat, log T*_hat) + GRU code | no | same measurement, used as conditioning instead of normalisation; with A0-aug augmentation (gauge inputs transformed consistently) |
| B3 | Known calibration as an input | as A0-aug | (log s, log f) + GRU code | yes | "condition on known scale/fps", with augmentation |
| B4 | Metric units (known calibration) | m / r_0, s / sqrt(r_0/g) | - | yes | camera-equivariant by construction; gravity hard-coded; tests similarity along lambda (C1) |
| P1 | Pixel-space autoregressive GRU + MLP | px, frames (fixed standardisation) | GRU code | no | generic plain model |
| P2 | P1 + A0-aug augmentation | as P1 | as P1 | no | generic augmented model |
| P2x4 | P2 with 4x the training episodes | as P1 | as P1 | no | "plain model with more data" |
| B6 | Scale-equivariant CNN predictor (SESN-style) on frames (full study) | px | - | no | spatial scale equivariance only (Remark 1) |
| B7 | Continuous-time pixel model with known timestamps (Vid-ODE-style; full study) | px, seconds | dt | time only | frame rate handled by timestamps, not by gravity |
| B8 | Pixel conv predictor with/without the pi-gauge (full study) | px vs pi-resampled frames | - | no | the gauge for a frame-level model |

### 5.2 Equalisation and declared asymmetries

- Same training episodes, steps, batch, windows, curriculum, tuning grid (lr in {1e-3, 3e-4}; selection on the
  in-distribution validation loss only), hidden 128, two seeds. P2x4 is the only method with more data.
- pi-WM, O and B4 have gravity hard-coded (it is -1 in their units); A0/A1/A2/B3/P1/P2 must learn it from the context
  in their units. This is the method's point, not a handicap of the baselines, but it also gives pi-WM an
  in-distribution advantage (Section 10: X_ID 0.32 vs 0.73 for A0-aug). The criteria therefore compare *excess-error
  ratios across conditions* (P1, K2) as well as absolute excess errors (P2-P4), and B4 (same hard-coded gravity, same
  network, only fixed units) is the in-distribution parity reference (P4).
- Augmentation is applied to the tracks, where zoom and integer stride are exact. Upsampling is inexact at contacts
  (declared). The augmentation range is fixed in advance and is wider than the training range; it covers Z- and Z+ of
  E1 exactly, covers F- by stride, and cannot reach F+ and L+ except through A0-aug+.
- Calibrated methods (B3, B4) receive (s, f) for every clip, transformed consistently under augmentation.

---

## 6. Environments

### 6.1 E1: ball in a box (kill-test scene; numpy; `bench_g2/box2d.py`)

Physics in pi-units: ball radius 1, gravity (0, -1), closed box of width W and height Hb ~ U[8, 11] radii (walls are the
image-visible box), restitution e = 0.8 on all walls, frictionless walls, semi-implicit Euler with dimensionless step
0.002 and reflection. Initial centre uniform in [1.5, W-1.5] x [2.5, Hb-1.5], speed U[0.5, 2.5], direction uniform.
Three impulses of magnitude U[0.5, 2] and uniform direction, on even frames only (so that stride 2 is exact): one in the
context (frames 2-8), two in the future. Context K = 12 frames; horizon tau_H = 8 Froude units (N = ceil(8 T*) frames).
Rendering: 128 x 128 canvas, ball channel = anti-aliased disk (4x4 supersampling) + N(0, 0.02) noise, uint8; wall
channel = box outline. The box is centred in the image.

**Physical/camera parameters.** r_m = 0.05 lambda m, s px/m, f frames/s, g = 9.81. Mid camera: s0 = 74 px/m,
f0 = 35 fps, giving r_px = 3.7, T* = 2.5 frames, g_px = 0.59 px/frame^2. Training law: lambda, s/s0, f/f0 independent,
log-uniform on [0.8, 1.25] (r_px in [2.4, 5.8], T* in [1.8, 3.5]).

**Test conditions** (single-factor shifts by 2.5x outside the mid camera, i.e. 2x beyond the training box edge):

| Condition | lambda | s / s0 | f / f0 | r_px | T* (frames) | g_px | reachable by A0-aug? |
|---|---|---|---|---|---|---|---|
| ID | 1 | 1 | 1 | 3.70 | 2.50 | 0.593 | in range |
| Z- (zoom out) | 1 | 0.4 | 1 | 1.48 | 2.50 | 0.237 | yes (zoom augmentation covers r_px 1.2-11.6, exact) |
| Z+ (zoom in) | 1 | 2.5 | 1 | 9.25 | 2.50 | 1.482 | yes (same, exact on tracks) |
| F- (lower fps) | 1 | 1 | 0.4 | 3.70 | 1.00 | 3.704 | yes (stride 2 covers T* 0.9-1.75) |
| F+ (higher fps) | 1 | 1 | 2.5 | 3.70 | 6.25 | 0.095 | no (only A0-aug+, inexact) |
| L- (smaller scene) | 0.4 | 1 | 1 | 1.48 | 1.58 | 0.593 | yes (zoom + stride) |
| L+ (larger scene) | 2.5 | 1 | 1 | 9.25 | 3.95 | 0.593 | no (needs a finer time base) |

The scene avoids lesson L1: the context never contains the future impulses, the horizon contains several contacts,
and a ballistic fit of the context (B0) is 15-21 radii off (Section 10).

### 6.2 E1d: ball in a box with linear drag (non-similar negative control)

E1 plus a linear drag dv/dt = -c v with c = 2.1 1/s fixed in physical units, i.e. Pi_c = c sqrt(r_m / g) = 0.15 at
lambda = 1 (training range 0.134-0.168), 0.095 at L-, 0.237 at L+. Camera shifts Z, F remain exact symmetries of the
clip family (C2); physical-size shifts L are not similar. Prediction (pre-registered): pi-WM keeps its parity on Z and
F but degrades on L like the other methods; SOD_sim of the true simulator under Fr_{1/4} is about 0.70 radii (zero in
E1).

### 6.3 E2: MuJoCo planar ball, arena and ramp, rendered (`bench_g2/mj_scene.py`, `mj_data.py` mode `stat`)

MuJoCo 3.11, EGL. Ball (sphere of radius r, density 1000) with slide joints x and z and **no rotational joint** (it
slides with Coulomb friction; with a hinge the spin is a hidden state that the centroid track does not show, which
raised every model's in-distribution error to 1.2 radii in the benchmark), in an arena of W x Hb ~ U[8, 11]^2 radii
with walls and ceiling, and a fixed ramp (length 5 radii, 25 degrees, against the right wall). Contact: friction 0.5,
solref = (0.01 sqrt(lambda) s, damping ratio 0.15), solimp = (0.9, 0.95, 0.001 lambda m, 0.5, 2); timestep
0.002 sqrt(lambda) s, rounded down to an integer divisor of the frame interval. These three scalings make the simulator
Froude-consistent (C5; measured median deviation 0.000 radii, max 0.05, over 40 frames between lambda = 0.5, 1, 2).
**Stability limit (measured):** damping ratios <= 0.10 make the soft contacts explode at this time constant (30/30
episodes at 0.05 and 0.08, 29/30 at 0.10, 0/30 at 0.12 and 0.15); 0.15 is used.

**Episode (stationary in Froude time, C6):** the ball starts at rest on the floor at x ~ U[1.5, 5] radii and is launched
by an impulse of magnitude U[1.5, 3] pi-units, direction U[30, 150] degrees, at the even frame closest to
tau_l ~ U[2.8, 3.0] Froude units before the context end; context K = 16 frames; two future impulses as in E1.
Camera: orthographic side view, 96 x 96 RGB, mid r_px = 3.5, T* = 2.5 frames; flat-coloured red ball, grey floor, green
walls, blue ramp. Tracker as 3.1. Shifts by 2x (the arena must stay inside 96 px at Z+): ID, Z- (r_px 1.75),
Z+ (7.0), F- (T* 1.25), F+ (5.0), L- (1.75, 1.77), L+ (7.0, 3.54).

**Perception limits measured in the benchmark (decided now):** at r_px = 1.75 the colour tracker's error is 0.08 px and
the gauge error is 5-10% median; at F- (T* = 1.25) the launch is only 3-4 frames before the context end in the
stationary design, too few for the gauge (available on 48% of contexts). E2's Z-, L- and F- therefore fail the Step-0 perception gate as designed and
are reported only; E1 carries those directions. E2's gated conditions are ID, Z+, F+, L+ (gauge available on 84-97%
of contexts, median gauge error 0.2-1.7%; measured on projected tracks with the tracker noise measured on renders).

### 6.4 E2u: E2 with an unscaled solver (second non-similar control)

Same as E2 but timestep, solref time constant and solimp width are *not* scaled with lambda: soft-contact dynamics have
a fixed time and length scale, so L shifts are not similar (measured: median 1.98 radii deviation of the trajectory
over 40 frames from identical initial conditions). Its effect on the *prediction error* of the models is small (Section
10.4), so E2u is reported, not used as a control.

### 6.5 Full-study scenes (pre-registered now; scope fixed)

- **E3 (MuJoCo, pixel level, hidden pi-groups):** two balls and the ramp, restitution e ~ U[0.5, 0.9] and friction
  mu ~ U[0.2, 0.8] hidden per episode (dimensionless, so similarity holds), 96 px RGB frames; pixel-level models (B6,
  B7, B8, pi-WM with the learned gauge head and a frame decoder) and SOD on pixel models (Z_{1/2} and S_2 by area
  resampling and striding).
- **E4 (perspective):** E2 with a perspective camera (fovy 45 degrees, depth range / distance in {0.05, 0.2}) to
  measure the orthographic assumption S2.
- **E5 (black-box SOD on a public video model, if feasible on CPU):** SOD_cam under S_2 and Z_{1/2} and the implied
  gauge for an open image-to-video model on rendered E2 contexts (action-free variant). Feasibility gate: <= 20 core-hours
  for 200 contexts; otherwise dropped and said so.

---

## 7. Metrics (frozen)

1. **Error.** For each test context: RMS over the N future frames of the centroid error in *true* radii of that
   condition. E_c(M) = median over contexts (primary); mean and 90th percentile reported. **Excess** X_c(M) =
   E_c(M) - E_c(R-sim). **Extrapolation ratio** rho_c(M) = X_c(M) / X_ID(M).
2. **Gauge.** gauge_ok rate; median and 90th percentile of |T*_hat / T* - 1| and |r_hat / r_px - 1| per condition.
3. **SOD.** SOD_T(M) (3.7) for T in {Z_{1/2}, Z_2, S_2, Fr_{1/4}}, cam and sim variants (sim only for calibrated
   models); the label-based error at the transformed condition e(TC) and at the matched frames e(C); the sandwich
   violation rate (must be 0). **Zoo:** every trained model of the kill test at checkpoints {1500, 3000, 6000} steps
   (12 E1 methods x 3 checkpoints x 2 seeds = 72 models; at least 12 required). **Rank metric:** Spearman over the zoo between
   mean SOD_cam (over the four transforms) and mean e(TC).
4. **Implied gauge** (diagnostic, Section 3.7): median |delta_M| per model and condition; Spearman with X_c(M).
5. **Uncertainty.** Paired bootstrap over test contexts (1000 resamples, the same contexts for all methods) for every
   ratio used in a criterion; criteria use point estimates and report the 90% bootstrap interval. Seeds: 2 in the kill
   test (criteria must hold for each pi-WM seed against seed-averaged baselines), 3 in the full study.

---

## 8. Kill test (pre-specified; about 18 process-hours, about 4.5 h wall on 4 cores)

Scenes E1 (all criteria), E1d (NC2), E2 (P6), E2u (reported). Track-level models only. Splits per scene, with data seeds
different from every benchmark seed: D_tr 4000 episodes of the training law (E2: 3000), each simulated for twice the
needed length (stride augmentation and random windows); D_val 500 (training law; model selection only); D_te 500 per
test condition; D_sod 500 long ID episodes (2.5x length) for SOD. Two training seeds (0, 1) for every learned method.
Tuning grid lr in {1e-3, 3e-4}, selected per method and seed on the D_val loss; hidden 128, 6000 steps, batch 64.
Checkpoints at 1500, 3000 and 6000 steps of the selected runs form the SOD zoo. "Both seeds" means the condition holds
for each pi-WM seed separately; baselines are seed-averaged (mean of the two per-seed point estimates). All quantities
are the point estimates of Section 7; 90% paired bootstrap intervals are reported next to each.

### 8.1 Step 0: gates (not kills; a failure is presumed to be a bug, fixed, and the step rerun)

| Gate | Requirement | Benchmark value (Section 10) |
|---|---|---|
| G1 scene difficulty (E1) | E_ID(B0) >= 5 radii | 15.5 |
| G2 information floor (E1) | E_c(R-sim) <= 0.30 radii for every c | max 0.238 (Z-) |
| G3 perception (E1) | every c: gauge_ok >= 0.80, median abs(T*_hat/T* - 1) <= 0.02, median abs(r_hat/r_px - 1) <= 0.02 | min ok 0.837 (F-); max median dT 0.95% (Z-); dr <= 0.95% |
| G3' perception (E2) | same rule on ID, Z+, F+, L+ (Z-, L-, F- reported only, 6.3) | ok 0.84-0.97, median dT 0.2-1.7% on these |
| G4 similarity of the simulator | E2: median dimensionless deviation lambda in {0.5, 2} vs 1 <= 0.05 radii; E2u: >= 0.5 radii | 0.000 / 1.98 |
| G5 SOD truth | SOD_sim of the exact simulator under Fr_{1/4}: <= 0.01 radii on E1, >= 0.3 on E1d | 0.000 / 0.704 |

No knobs: the E2 damping ratio cannot be lowered (stability limit, 6.3); the launch timing and K = 16 are part of the
scene definition.

### 8.2 Step 1: controls (through the same evaluation script)

- **PC (oracle gauge O):** satisfies P1 (8.4) on E1.
- **NC1 (gauge removed):** the trained pi-WM evaluated with the fixed mid-camera gauge (r = 3.7 px, T* = 2.5 frames) for
  every clip must *violate* P1's bound at >= 4 of the 6 shifted conditions. (Shows that the gauge, not the network,
  carries the extrapolation.)
- **NC2 (non-similar physics, E1d):** equivariance must not rescue a non-similar shift: X_c(pi-WM) >= 0.7 X_c(A0-aug)
  for both c in {L-, L+} on E1d (benchmark: 0.78 and 1.05; on E1 the same ratios are 0.27 and 0.36).
- **NC3 (non-similar solver, E2u): reported only.** The benchmark shows that the unscaled solver changes predictions
  too little to be a usable control at kill-test resolution (pi-WM at L+: 0.557 radii on E2u against 0.524 on E2;
  L+/ID ratio 1.12 against 1.02). It is kept as a reported diagnostic; it cannot change the outcome.
- **SC (sandwich):** zero violations of Prop. 3 over all models, transforms and contexts (tolerance 1e-3 radii).

PC, NC1 and SC misbehaving means a pipeline bug: fix and rerun Step 1; no kill. **NC2 misbehaving is not a bug:** it means the advantage measured in Step 3 cannot be attributed to similarity, and the outcome is downgraded as in
8.5 (attribution sentences removed).

### 8.3 Step 2: model gate

E_ID(pi-WM) <= 0.6 radii and X_ID(pi-WM) <= 1.25 X_ID(B4) on E1 (B4 is the same network with fixed metric units;
benchmark ratio 1.06). If not: inconclusive, not a kill; one allowed fix (steps x 2), then rerun Step 2.

### 8.4 Step 3: criteria (E1 unless stated; pi-WM with the estimated gauge; both seeds)

Sets: U (uncalibrated baselines) = {A0, A0-aug, A0-aug+, A1, A2, P1, P2, P2x4}; Cal = {B3, B4}.

- **P1 (equivariance by construction):** X_c(pi-WM) <= 1.3 X_ID(pi-WM) + 0.05 for all six shifted conditions.
  (Benchmark: largest ratio 1.19, at F-.)
- **P2 (gap where augmentation cannot reach):** for c in {F+, L+}: X_c(pi-WM) <= 0.7 min_{B in U} X_c(B).
  (Benchmark: 0.25 at F+ against P1, 0.48 at L+ against A2.)
- **P3 (physical size against calibrated models):** for c in {L-, L+}: X_c(pi-WM) <= 0.7 min_{B in Cal} X_c(B).
  (Benchmark: 0.34 at L- against B3, 0.52 at L+ against B4.)
- **P4 (no loss elsewhere):** (a) for c in {Z-, Z+, F-, L-}: X_c(pi-WM) <= 1.1 min_{B in U} X_c(B); (b) for every c:
  X_c(pi-WM) <= 1.3 X_c(O) + 0.05 (the price of estimating the gauge). (Benchmark: (a) worst 0.72 at Z+ against A2; (b) worst
  Z-: 0.299 against a bound of 0.349.)
- **P5 (SOD ranks models):** over the zoo (>= 12 models, both seeds pooled), Spearman(mean SOD_cam, mean e(TC)) >= 0.6.
  (Benchmark: 0.77 over 18 models; with the extrapolation gap 0.92; zero sandwich violations.)
- **P6 (replication on a rendered 3-D simulator, E2; on E, not X):** the E2 information floor is high (0.22-0.33 radii,
  soft-contact sensitivity) and varies with the time base, so excess ratios are unstable there. On the gated conditions
  (ID, Z+, F+, L+): E_c(pi-WM) <= 1.15 E_ID(pi-WM) + 0.05, and E_F+(pi-WM) <= 0.9 E_F+(A0-aug) and
  E_L+(pi-WM) <= 0.9 E_L+(B4). (Benchmark: worst ratio 1.05 at Z+; 0.79 and 0.81.)

Kill conditions (mechanical):
- **K1 (no gap anywhere):** some B in U has X_c(B) <= 1.2 X_c(pi-WM) at both F+ and L+, **and** some B in Cal has
  X_c(B) <= 1.2 X_c(pi-WM) at both L- and L+. Meaning: augmentation, conditioning and calibration already do what the
  gauge does; the method claim dies (the metric claim is decided by K3).
- **K2 (no equivariance; gates and controls passed):** X_c(pi-WM) > 2 X_ID(pi-WM) + 0.1 at any gated E1 condition, for
  either seed.
- **K3 (no metric):** Spearman in P5 < 0.4, or any sandwich violation that survives a bug hunt.
- **Inconclusive band:** no K fires and some of P1-P6 fail. One iteration with only: steps x 2, n_te x 2 on fresh data
  seeds; same rules; if PASS still fails, the failing criteria are treated as failed in 8.5.

### 8.5 Step 4: outcome table (decided now)

| Outcome | Condition | Claim and action |
|---|---|---|
| **O-full** | P1-P6 pass, NC2 behaves | "A world model in a gauge read from gravity and object size extrapolates by construction across zoom, frame rate and physical size, where augmentation, gauge conditioning and calibration do not; SOD ranks world models without labels and certifies their extrapolation gap." Proceed to Section 9 unchanged. |
| **O-R1** | P1, P3, P4, P5 pass; P2 fails (some uncalibrated method reaches finer time bases) | "The pi-gauge matches the best augmentation/conditioning without choosing a range; it is the only calibration-free method that extrapolates in physical size; SOD." Proceed; F2 reporting-only. |
| **O-R2** | P1, P2, P4, P5 pass; P3 fails (calibration handles size) | "Calibration-free extrapolation across camera and time base; physical size needs no claim." Proceed; F3 dropped. |
| **O-metric** | K1 fires, P5 passes | Paper becomes the symmetry analysis (C1-C6, Props. 1-3), SOD with its certificate and the implied-gauge diagnostic; pi-WM is the reference model with SOD near 0. Proceed with Section 9 restricted to F5-F7 (and V1 if feasible). |
| **O-attrib** | any of the above, but NC2 misbehaves | The same claims without attributing them to similarity; the drag/solver results reported as unexplained. |
| **O-2D** | E1 criteria pass, P6 fails | Claims restricted to the 2-D scene until E3; if E3 (F8) also fails, the paper does not claim rendered 3-D scenes. |
| (P5 fails, P1-P4 pass) | | Method paper; SOD reported as a diagnostic without the ranking claim. |
| **O-kill** | K2 fires, or K1 and K3 both fire | Kill G2. |

### 8.6 Records

`results/g2_kill/kill_test.csv`: one row per (scene, method, lr, seed, checkpoint, condition) with n, median/mean/p90
error, X, rho, gauge statistics; `kill_sod.csv`: one row per (model, transform, cam/sim) with SOD, e(TC), e(C), sandwich
violations; `kill_controls.csv`: gates and controls. Steps 0-2 are committed before Step 3 is evaluated; the outcome row
afterwards.

---

## 9. Full study: pre-specified criteria and claims

### 9.1 Setup

Scenes E1, E1d, E2, E2u (kill-test definitions) on a 5 x 5 grid of conditions in (log r_px, log T*) spanning
x[0.4, 2.5] of the mid camera (E2: x[0.5, 2]), plus the lambda diagonal; E3 (pixel level, hidden pi-groups), E4
(perspective), E5 (black-box SOD, if feasible). Three seeds; D_tr 8000, D_te 500 per condition. Gates and controls as
8.1-8.2 per scene. A criterion holds in a scene if it holds on the pooled seeds and in >= 2 of 3 seeds.

### 9.2 Criteria

Primary:
- **F1 (equivariance):** P1's bound on every gated grid condition, in E1, E2 and E3.
- **F2 (finer time bases):** P2's rule at every grid condition with T* above the augmentation-reachable range, in E1, E2,
  E3, against U plus B6, B7 (B7 is calibrated in time and goes to F3's set).
- **F3 (physical size):** P3's rule on the lambda diagonal against B3, B4, B7.
- **F4 (pixel level):** in E3, pi-WM with the learned gauge head and frame decoder satisfies F1 with E measured on the
  decoded frames' tracked centroids, and its gauge head passes the 2% gate.
- **F5 (SOD ranking):** Spearman >= 0.6 over a zoo of >= 30 models in E1, E2 and E3 (pixel models included in E3).
- **F6 (SOD certificate):** e(TC) <= e(C) + SOD_T(C) holds on every context (theorem; implementation check) and the
  bound is tight: median (e(C) + SOD - e(TC)) / e(TC) <= 1 on the zoo.
- **F7 (implied gauge):** Spearman between |delta_M| (implied gauge error) and X_c(M) >= 0.6 over models and conditions.

Secondary (one sentence each):
- **F8 (hidden pi-groups, E3):** with e and mu hidden, F1 still holds (the context encoder in pi-space works across
  scales).
- **F9 (drag extension):** on E1d with Pi_c as an input, pi-WM recovers F1 along lambda (the extra-pi-group extension).
- **F10 (perspective, E4):** F1 degrades by at most 20% at depth ratio 0.05; reported at 0.2.
- **V1 (SOD of a public video model, E5, if feasible):** SOD and implied gauge reported; compared with the sub-Earth
  gravity finding of [32].

### 9.3 What we claim, by outcome

- F1-F7 hold: the O-full claim of 8.5, extended to pixel-level models (F4) and to a rendered 3-D simulator.
- F2 fails: as O-R1. F3 fails: as O-R2. F4 fails: the claim is track-level only, and the pixel-level negative result is
  reported. F5 or F6 fails: no metric claim (F6 failing on the inequality is a bug). F7 fails: the implied gauge is
  dropped.
- Secondary failures remove their sentence.

---

## 10. Benchmark, sanity separation and compute budget (measured)

All numbers from `research/bench_g2/` (scripts: `gauge_check.py`, `data_g2.py`, `ref_eval.py`, `run_sep.py`,
`sod_eval.py`, `mj_bench.py`, `mj_data.py`; outputs in `bench_g2/results/`), torch 2.15 CPU, MuJoCo 3.11 EGL, one torch
thread per process, 4 processes on 4 cores unless stated. One seed (0), 6000 steps, lr 1e-3, 300 test contexts per
condition. These are design measurements, not the kill test: they decide whether the kill test can separate the
hypotheses, and they set thresholds. **Caveat:** the E1 caches were built before the least-squares refinement of the
gauge estimator was added (3.2 step 3), so the E1 pi-WM numbers use the unrefined estimator (median gauge error 0.36%
at ID against 0.27% refined; 1.7% vs 0.95% at Z-).

### 10.1 Gauge estimator and tracker (E1, 400 contexts per condition, refined estimator)

| Condition | r_px | T* | tracker error (px) | gauge ok | median abs dT/T | p95 | median abs dr/r |
|---|---|---|---|---|---|---|---|
| ID | 3.70 | 2.50 | 0.015 | 1.000 | 0.27% | 0.8% | 0.46% |
| Z- | 1.48 | 2.50 | 0.030 | 1.000 | 0.95% | 5.5% | 0.72% |
| Z+ | 9.25 | 2.50 | 0.010 | 1.000 | 0.22% | 0.4% | 0.43% |
| F- | 3.70 | 1.00 | 0.016 | 0.848 | 0.23% | 0.5% | 0.47% |
| F+ | 3.70 | 6.25 | 0.015 | 1.000 | 0.37% | 1.3% | 0.47% |
| L- | 1.48 | 1.58 | 0.030 | 0.982 | 0.56% | 2.1% | 0.7% |
| L+ | 9.25 | 3.95 | 0.010 | 1.000 | 0.24% | 0.6% | 0.43% |

(Z+ and L+ rows: unrefined estimator; refinement only lowers the error.)

E2 (MuJoCo, 96 px, rendered, 40 contexts): tracker error 0.039 px at r_px = 3.5, 0.028 at 7.0, 0.081 at 1.75; median gauge
error 1.7% (ID, without launch impulse), 0.9-1.0% at r_px = 7, 11.5% at r_px = 1.75 (fails the gate, 6.3). With the
launch impulse (projected tracks with the measured noise, 300 contexts): 0.4% (ID), 0.2% (Z+, L+), 1.6% (F+), 0.4% (F-,
ok 74%), 5-8% (Z-, L-).

### 10.2 Sanity separation, E1 (median error in radii; X = E - E(R-sim))

| Method | ID | Z- | Z+ | F- | F+ | L- | L+ |
|---|---|---|---|---|---|---|---|
| R-sim (floor) | 0.048 | 0.238 | 0.014 | 0.025 | 0.109 | 0.155 | 0.021 |
| B0 ballistic | 15.5 | 15.0 | 15.2 | 18.8 | 20.8 | 19.0 | 19.6 |
| **pi-WM (estimated gauge)** | **0.369** | **0.537** | **0.392** | **0.408** | **0.468** | **0.416** | **0.370** |
| O (oracle gauge) | 0.334 | 0.468 | 0.374 | 0.374 | 0.398 | 0.362 | 0.367 |
| A0 (no gauge) | 0.765 | 1.639 | 1.472 | 2.061 | 1.711 | 1.283 | 1.193 |
| A0-aug | 0.781 | 1.153 | 0.865 | 0.823 | 1.857 | 1.109 | 0.984 |
| A1 (length gauge only) | 0.849 | 0.826 | 0.806 | 1.977 | 1.714 | 1.558 | 1.432 |
| A2 (gauge as input, aug) | 0.489 | 0.783 | 0.536 | 0.775 | 1.906 | 0.857 | 0.752 |
| B3 (calibration as input, aug) | 0.488 | 0.739 | 0.523 | 0.737 | 1.913 | 0.925 | 0.745 |
| B4 (metric units, calibrated) | 0.352 | 0.485 | 0.416 | 0.398 | 0.442 | 1.131 | 0.692 |
| P1 (pixel AR) | 0.849 | 1.490 | 0.946 | 2.092 | 1.567 | 1.646 | 1.172 |
| P2 (pixel AR, aug) | 0.983 | 1.322 | 0.859 | 1.120 | 1.772 | 1.291 | 1.119 |

A0-aug+ and P2x4 were not run in the benchmark (they are kill-test baselines). Reading (the sanity checks):
- **The shifts produce a measurable error for a naive model:** A0's excess grows from 0.72 (ID) to 1.40-2.04 radii
  (ratio 1.6-2.8); P1's from 0.80 to 0.92-2.07.
- **The oracle gauge removes it:** O's excess ratios X_c / X_ID are 0.81-1.16 over the six shifts; pi-WM with the
  estimated gauge 0.81-1.19 (largest at F-).
- **Augmentation reaches what striding and zooming can reach, but not finer time bases:** A0-aug's ratio is 1.1-1.6 on
  Z-, Z+, F-, L-, L+ but 2.4 at F+; A2, which gets the *same* gauge measurement as an input, has ratio 4.1 at F+.
- **Calibration handles the camera, not physical size:** B4 is at parity with pi-WM on Z and F and has excess 0.98 at
  L- and 0.67 at L+ (pi-WM 0.26 and 0.35).
- **The time gauge is necessary:** A1 (length only) is flat on Z and fails on F (1.98, 1.71).
- With these numbers, criteria P1-P5 would pass with margins: P1 worst 1.19 (bound 1.3 + 0.05/X_ID); P2 0.25 (F+) and
  0.48 (L+) against 0.7; P3 0.34 (L-) and 0.52 (L+) against 0.7; P4(a) worst 0.72 against 1.1, P4(b) worst 0.30 against
  0.35 (Z-); model gate X_ID ratio to B4 1.06 against 1.25. The tightest margins are P3 at L+ and P4(b) at Z-.

### 10.3 Negative controls and SOD (E1, E1d)

- **SOD of the exact simulator** under Fr_{1/4}: 0.000 radii in E1, 0.704 in E1d (G5).
- **E1d (drag), median E:** pi-WM 0.537 (ID), 0.731 (L-), 0.675 (L+); A0-aug 0.613, 0.890, 0.649; B4 0.540, 0.992, 0.752.
  NC2 ratios X(pi-WM)/X(A0-aug): 0.78 (L-) and 1.05 (L+) (E1: 0.27 and 0.36): the advantage disappears for the
  non-similar shift, as predicted. Also observed: on E1d pi-WM degrades on F- and F+ (excess ratio 1.5 and 1.8) because
  the gauge estimator assumes pure gravity (drag biases the free-flight curvature in a velocity-dependent way); this is
  reported, and is what the F9 extension (Pi_c as input) addresses.
- **SOD zoo (E1, 18 models: 10 methods at 6000 steps, 8 at 1500):** zero sandwich violations; Spearman(mean SOD_cam,
  mean error at the transformed conditions) = 0.77; Spearman with the extrapolation gap = 0.92. Mean SOD_cam at 6000
  steps: B4 0.15 (exactly camera-equivariant; SOD_sim under Fr 1.31 exposes its size failure), O 0.15, pi-WM 0.17,
  A2 0.47, B3 0.46, A0-aug 0.54, P2 0.55, A1 0.73, P1 1.07, A0 1.10. The residual 0.15 of the equivariant models is the
  perception floor of SOD (the strided context gives a different initial-velocity estimate); it is reported as the
  floor in the kill test.

### 10.4 E2 (MuJoCo) separation

Design history (all numbers median E in radii, seed 0, 300 contexts, 6000 steps):

1. *Ball with a hinge (spin), launch at frame 2:* every model at about 1.2 radii in distribution (pi-WM 1.22, A0-aug
   1.21, B4 1.23): spin is a hidden state not visible in the track; the scene could not separate anything. Changed to a
   ball without rotational joint.
2. *No spin, launch at frame 2, K = 12:* pi-WM 0.82, O 0.83, A0-aug 0.94, B4 0.85 in distribution, but even O grew
   to 1.16 at F+ (x1.41) and 1.04 at L+ (x1.26): the fixed-frame context made the dimensionless test distribution
   depend on T* (C6). Changed to the stationary launch with K = 16.
3. *Stationary design (frozen, 6.3):*

| Method | ID | Z- | Z+ | F- | F+ | L- | L+ |
|---|---|---|---|---|---|---|---|
| information floor (MuJoCo from the tracked context) | 0.330 | 0.366 | 0.305 | 0.499 | 0.221 | 0.423 | 0.229 |
| **pi-WM** | **0.513** | **0.489** | **0.538** | **0.719** | **0.489** | **0.566** | **0.524** |
| O (oracle gauge) | 0.508 | 0.511 | 0.549 | 0.549 | 0.507 | 0.540 | 0.504 |
| A0-aug | 0.536 | 0.621 | 0.595 | 0.604 | 0.621 | 0.613 | 0.617 |
| B4 (metric) | 0.502 | 0.506 | 0.538 | 0.534 | 0.519 | 0.670 | 0.645 |
| E2u: pi-WM | 0.498 | 0.499 | 0.555 | 0.717 | 0.499 | 0.568 | 0.557 |
| E2u: B4 | 0.503 | 0.506 | 0.526 | 0.538 | 0.523 | 0.659 | 0.722 |

Reading: on the gated conditions pi-WM is flat (ratios 0.95-1.05 to ID); A0-aug grows 16% at F+ and 15% at L+; B4 is
flat on the camera shifts and grows 29-34% on L+/L-. pi-WM's F- error (0.72) is the gauge failure on that ungated
condition (O: 0.55). The gaps are real but small in absolute terms (0.10-0.13 radii) because the MuJoCo floor is high;
P6 therefore uses ratios of E with a 0.9 threshold, and E2 is a replication scene, not the main evidence.

### 10.5 Timing

| Operation | Time |
|---|---|
| pi-WM / O training step (substep MLP, batch 64, curriculum average), 1 thread, 4 processes on 4 cores | 100-128 ms (E1 108, E1d 127, E2 118-124) |
| Same, 1 thread with 2 other processes | 132 ms |
| Same, **4 torch threads** | **585 ms (4.4x slower: never use intra-op threads for these models)** |
| A0 / A0-aug / A1 / A2 / B3 step (substep MLP + GRU) | 72-93 ms |
| B4 step | 88-108 ms |
| P1 / P2 step (pixel AR) | 21 ms |
| E1 render (local-window anti-aliased disk) + track | 0.05 ms/frame (336k frames in 17 s per process) |
| E1 gauge estimate | < 1 ms per context |
| MuJoCo E2 simulation without rendering | 5100 episodes in 17 s |
| MuJoCo E2 render (96 px RGB, EGL, 8x MSAA) + colour tracker | 2.5-3.2 ms/frame |
| SOD evaluation of one model (4 transforms, 300 contexts) | about 10-15 s |

**Contention factor.** For single-thread processes, 4 concurrent processes on 4 cores ran at the same speed per step
as 2-3 concurrent ones (factor about 1.0; the models are small and Python-bound). The budget nevertheless uses the
largest measured per-step time (0.13 s) and a further factor 1.3 for overheads and reruns.

### 10.6 Kill-test budget (process-hours; one torch thread per process, at most 4 processes)

| Item | Count | Process-hours |
|---|---|---|
| E1 trainings: 9 substep-network methods (pi-WM, O, A0, A0-aug, A0-aug+, A1, A2, B3, B4) x 2 seeds x 2 lr, 6000 steps at 0.13 s/step | 36 | 7.8 |
| E1 trainings: P1, P2, P2x4 x 2 seeds x 2 lr at 0.021 s/step | 12 | 0.4 |
| E1d: pi-WM, A0-aug, B4 x 2 seeds (lr from E1) | 6 | 1.3 |
| E2: pi-WM, O, A0-aug, A2, B4 x 2 seeds | 10 | 2.2 |
| E2u (reported): pi-WM, B4 x 2 seeds | 4 | 0.9 |
| Data: E2 and E2u rendering at 96 px (about 0.8M frames at 3 ms); E1/E1d rendering (0.05 ms/frame) | | 0.7 |
| Evaluation: conditions, SOD zoo (72 models x about 15 s), bootstrap | | 0.4 |
| **Subtotal** | | **13.7** |
| x 1.3 (contention margin, Python overheads, reruns of failed controls) | | **about 18** |

Wall time at 4 processes: about 4.5 h, plus about 1 day of implementation (most of it exists in `bench_g2/`). The tuning
grid (2 lr) is included (lesson L3); hidden size is fixed at 128 (hidden 256 cost 2-3x per step in G1).

### 10.7 Full-study budget (estimate; the pixel-level part is not yet benchmarked)

- Track-level scenes on the 5 x 5 grid, 3 seeds x 2 lr: about 160 trainings x 0.2 h = **32 process-hours**.
- E3 pixel-level predictors (B6, B7, B8, pi-WM with gauge head and decoder) at 64 px, 3 seeds, lr from the track level:
  estimated from G1's measured conv step (299 ms for 64 frames at 48 px, one thread) as about 1.1 s/step for 8 clips x
  16 frames at 64 px, 20k steps = 6 h per training, 12 trainings = **72 process-hours**; must be benchmarked before the
  full study is frozen (the gate for E3 is <= 100 process-hours).
- E4 perspective 10, E5 black-box SOD <= 20 (or dropped), ablations and implied-gauge analysis 15, rendering 3.
- **Total about 150-160 process-hours** (about 40 h wall at 4 processes; three weeks with buffer).

**Schedule.** Dec 17: review of this design, freeze (configs, evaluation script). Dec 18-19: implement the kill-test
harness from `bench_g2/` (A0-aug+, P2x4, bootstrap, records), run Steps 0-2. Dec 20: Steps 3-4, verdict committed.
Jan 2027: full study track-level and E3 benchmark; Feb-Mar: E3/E4/E5; Apr-May: writing; submission well before
31 Jul 2027.

---

## 11. Risks and referee attacks

1. **"This is normalisation / zoom and frame-rate augmentation."** Partly true and said (Section 2). The experiments
   isolate the difference: A2 receives exactly the same gauge measurement as an input and is trained with augmentation;
   in the benchmark it extrapolates to the finer time base F+ with ratio 4.1 (X 1.80 vs 0.44 in distribution) while
   pi-WM's ratio is 1.12. Augmentation by striding cannot create finer time bases (C4); A0-aug+ tests upsampling.
2. **"Calibrated metric models already do this."** For zoom and frame rate, yes (B4 is camera-equivariant by
   construction, SOD_cam = 0); the paper says so. Physical size is where they fail without similarity (benchmark:
   B4 X 0.98 at L- and 0.67 at L+ vs pi-WM 0.26 and 0.35), and pi-WM needs no calibration.
3. **"Toy, gravity-only scenes."** E2 (rendered MuJoCo with rolling, a ramp and soft contacts), E3 (pixel level,
   hidden pi-groups), E4 (perspective). The negative controls (drag, unscaled solver) state the boundary; Prop. 2(b)
   says what similarity cannot do. The extra-pi-group extension (F9) covers one known dimensional constant.
4. **"The gauge fails when there is no free flight."** Stated (Prop. 1(iii)); the gauge is flagged and the fallback
   error is counted in every result (no filtering). In E1 the flag rate is <= 16% (F-, fast time base, many contacts in
   12 frames); in E2 3-16% on the gated conditions and up to 52% on the ungated F-.
5. **"Perception is classical; this is not a vision paper."** The kill test isolates dynamics on purpose (lesson L2);
   the full study adds the learned gauge head and pixel-level predictors (F4) and SOD on pixel models (E3) and, if
   feasible, on a public video model (E5).
6. **"SOD = 0 for a wrong model."** Stated (Prop. 3); SOD certifies the extrapolation gap and ranks models (P5), it does
   not measure accuracy.
7. **Small-object limit.** At r_px < 2 the tracker and gauge degrade (E2 at 1.75 px: 6-8% median gauge error). Stated
   as a perceptual limit; E1 at 1.48 px passes the gate because of the clean renderer, which is also stated.
8. **Competing work.** Kin-pi (2612.18220) and scale-cancelling benchmarks (2610.08791) appeared in late 2026; both
   are state-level or evaluation-only, but they must be monitored before submission (July 2027), together with the
   fast-moving list in `LITREVIEW.md`.

---

## 12. Implementation specification (frozen constants; code in `bench_g2/` is the reference)

| Item | Value |
|---|---|
| Context / horizon | K = 12 frames (E1, E1d), 16 frames (E2, E2u); tau_H = 8 Froude units; N = ceil(8 T*) |
| E1 geometry | box W, Hb ~ U[8, 11] radii; e = 0.8; sim step 0.002 (pi-units); init centre U[1.5, W-1.5] x U[2.5, Hb-1.5]; speed U[0.5, 2.5] |
| Impulses | 3 per episode (1 in frames 2-8 of the context, 2 in the future), even frames only, magnitude U[0.5, 2] pi-units, uniform direction |
| Camera (E1) | 128 px canvas, s0 = 74 px/m, f0 = 35 fps, r_0 = 0.05 m; noise sd 0.02, uint8, 4x4 supersampling |
| Training law | lambda, s/s0, f/f0 independent log-uniform [0.8, 1.25] |
| Conditions | E1: x2.5 single-factor shifts (Section 6.1); E2: x2 shifts |
| Drag (E1d) | c = 2.1 1/s (Pi_c = 0.15 at lambda = 1) |
| E2 | MuJoCo 3.11, 96 px RGB, orthographic extent 96/3.5 radii at the mid zoom; damping ratio 0.15; no rotational joint; ball at rest on the floor, launch U[1.5, 3] at 30-150 degrees, tau_l ~ U[2.8, 3.0] Froude units before the context end; friction 0.5; solref time constant 0.01 sqrt(lambda) s; solimp width 0.001 lambda m; timestep <= 0.002 sqrt(lambda) s, an integer divisor of the frame interval |
| Tracker | threshold 0.1 (E1); colour weight clip((R - max(G,B) - 0.15)/0.5, 0, 1) (E2) |
| Gauge estimator | tol0 = 0.1 px, tol = tol0 + 0.1 abs(median d); >= 3 inliers (fallback 2, then T* = 2.5 frames); LS refinement on inlier runs |
| Substep | h0 = 0.1; n = ceil(h_f / h0) |
| Networks | substep MLP 12(+ctx +cond) -> 128 -> 128 -> 2, SiLU, zero-initialised last layer; context GRU 6 -> 32 (A0, A1, A2, B3); P1/P2: GRU 7 -> 64, MLP (11 + 64) -> 128 -> 128 -> 2 |
| Fixed units (A0) | 3.7 px, 2.5 frames; A1: r_hat px, 2.5 frames; B4: s r_0 px, f sqrt(r_0/g) frames |
| Training | Adam, lr in {1e-3, 3e-4}, cosine, batch 64, 6000 steps, clip 1.0; windows with curriculum 6 / 12 / all frames at 0 / 25 / 50% of the steps |
| Augmentation (A0-aug, A2, B3, P2) | zoom logU[0.5, 2] about the canvas centre, stride 2 with p = 0.5 (impulses x a b; gauge and calibration metadata transformed) ; A0-aug+: plus cubic-spline upsampling x1.5 or x2 with p = 0.25 each |
| Error | RMS over the horizon of the centroid error / true r_px; median over contexts (primary) |
| SOD | transforms Z_{1/2}, Z_2, S_2, Fr_{1/4}; matched frames j -> b j; mean over contexts of the per-context RMS / r_px |
| Threads | 1 torch thread per process, at most 4 processes |
