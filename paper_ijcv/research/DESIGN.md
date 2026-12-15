# Design: Identified-Set Rollouts (ISR) for action-conditioned pixel world models (v2)

Date: 2026-12-15 (v2, revision after `REVIEW_design.md`). Status: specification for implementation.

**Freeze scope.** The commit that adds this version freezes Sections 7 (metrics), 8 (kill test), 9 (full-experiment
criteria), 13 (implementation specification) and the scene geometries of Section 6, together with the config files
and the evaluation script that computes Sections 8 and 9 mechanically. Any later change to a threshold, split, prior,
geometry, score or metric must be a separate dated commit made before the run it affects, with its reason in
`research/DEVIATIONS.md`. Step-0 retuning of E2, E3 and E4 (Section 6) is allowed only through the knobs and gates
listed there, and is logged before any model for that scene is trained.

Builds on `GAPS.md` (gap G1) and `LITREVIEW.md` (bracketed numbers such as [21] are rows there). References marked
"(verify)" have not passed the verification protocol of `LITREVIEW.md` and must be checked before they are cited.
Benchmark and Monte-Carlo scripts referenced below are in `research/bench/`, with their outputs in
`bench/isr_timing_results.txt` and `bench/e1_geometry_results.txt`.

---

## Changelog v1 → v2 (each review item → change)

**Blocking items**

| Item | Change in v2 | Where |
|---|---|---|
| BL-1a (gap produced by the prior) | Calibration of ISR and of every calibrated baseline is done in two versions: on the training prior π ("-π") and support-flattened ("-U", uniform θ in simulation; label-free inverse-density weights as the deployable variant). Primary ISR = -U. K1/F2 now only test whether *π-calibrated* standard methods fail; whether *flattened* methods also fail is a separate, pre-decided comparison (BL-1 item 5). | §3.3, §5, §8, §9 |
| BL-1b (missing flattened baselines; event flag observable) | B4(b) is now Mondrian on the **pixel-observable** event flag (realisable, not an oracle). Every calibrated baseline exists as -π and -U. | §5 |
| BL-1c (B7 excluded) | B7 (weighted conformal with the true density ratio) is in the flattened comparison set. | §5, §8 |
| BL-1d (B6 strawman) | B6 = min/max range regression (levels 0.005/0.995) trained with support-flattened weights (label-free B6-U; oracle-weighted B6-O as upper bound), then Mondrian-conformalised. Prop. 1(c) text corrected: only a support-level target escapes, and B6 is compared empirically. | §4, §5 |
| BL-1e (asymmetries) | Compute equalised in trial-rollouts per step; residual asymmetries (B2 5×, readout supervision of B5/B6, privileged ID trials of ISR's calibration) declared in a table. B4(d) added (Mondrian on clusters of the baseline's own in-context descriptor). | §5.2 |
| BL-1 item 3 (unbeatable-by-width scalar) | Interval score IS_α (Winkler) reported for every method and used in the flattened comparison. | §7 |
| BL-1 item 5 (decide reduced claims now) | Outcome table O-full / O-R1 / O-R2 / O-kill-flat written into §8 and §9 with the exact claims. K4 is folded into it (reframe, not kill, unless ISR also loses structure). | §8.5, §9.3 |
| BL-2 (compute) | Benchmarked (`bench/isr_timing.py`). Pixel replay of |S|=1024 costs 10.2 s per context per core at 32 px (confirms the review); keypoint replay costs 33 ms. **Frozen scoring: keypoint-space replay score; pixel decoding only for the envelope at the readout frame.** Training is two-stage (keypoint autoencoder, then descriptor and dynamics in keypoint space), 28 ms per completeness step. Kill test ≈ 8 core-hours (≈ 3 h wall); full study ≈ 250 core-hours. | §3.1, §3.3, §10 |
| BL-3a (controls) | Positive control (sim-ISR through the same evaluation script) and two negative controls (shuffled anchor; argmin-only set). K2/K3 apply only if all controls behave as specified. | §8.2 |
| BL-3b (gate inconsistent) | Model gate at δ̄ ≤ 0.10 Y_scale. Efficiency defined against the sim-ISR width (ratio on non-identifying contexts, excess width on identifying contexts). Separation P3 defined as a recovered fraction of the sim-ISR width differential, so it does not depend on δ. | §7, §8 |
| BL-3c (R3 ill-posed) | R3 by continuation (fine line search along the null coordinates through the true θ, plus a fine grid) with an absolute floor of 0.05 px; step-0 gate in absolute terms (non-identifying R3 width ≥ 0.2 Y_scale, identifying ≤ 1 px). | §5.1, §8.1 |
| BL-3d (geometry fails) | E1 retuned by Monte-Carlo (`bench/e1_geometry_mc.py`, `e1_r2_check.py`): dt = 1/15 s, gap U[0.06, 0.40] m, kick U[0.5, 1.8] m/s, puck radius 0.10 m. Collision 50.0% / no contact 49.9% under π. Readout functional redefined and tested (bias −0.13 px, sd 0.05 px, unaffected by contact). Numbers in §6.1. | §6.1 |
| BL-3e (one seed, point estimates) | Two training seeds for ISR and every baseline in the kill test; Wilson 95% bounds; minimum stratum size 300 in the kill test, 150 in the full study. | §8, §9 |
| BL-3f (K4 vs F6) | Resolved by the outcome table: B6 matching ISR leads to reframing, not killing, unless ISR also fails the structure check. | §8.5 |
| BL-3g (best-of-three, one seed) | Comparisons use the best over the full -π set, each baseline averaged over 2 seeds, and the margin must hold for both ISR seeds. | §8.4 |
| BL-4a (calibration on π contradicts "only support matters") | Primary calibration is support-flattened. Calibration on π is ablation A7. | §3.3 |
| BL-4b (ω, ω̂) | sup-ω replaced by the TV × oscillation bound, labelled as the Mondrian specialisation of Barber et al. 2023 and Cauchois et al. (classical). ω̂ removed. Per-θ-bin coverage reported (and a secondary criterion F12). | §4, §7, §9 |
| BL-4c (certified strata) | The observable stratum includes a pixel-observable event flag (exact guarantee per flag). Coverage per simulator-certified stratum is labelled **empirical** (F1b). | §3.3, §9 |

**Should-fix and minor items**

| Item | Change |
|---|---|
| S-1 | Prop. 1(b) restated in marginal form for a positive-mass family, with pixel noise (posterior mixture over u); point version removed. |
| S-2 | Prop. 1 presented as a short motivating proposition; (a) stated as population limit plus a magnitude remark. |
| S-3 | Thm 1 text now states in one place: latent anchor, unobservable cell, usable marginal statement, relative to q, Bonferroni, says nothing about size. |
| S-4 | Thm 1(iii) relabelled "classical (TV-robust conformal), Mondrian specialisation". |
| S-5 | A7 justified by Thm 1(iii), not (i). |
| S-6 | Rothenberg regularity condition added; absolute-score remark (empty set w.p. ≈ α; much wider) added; with keypoint scoring n is small, so the A2 ablation is retained only as a demonstration. |
| S-7 | Lemma 3 corollary withdrawn; replaced by a remark that thresholds are calibrated to model misfit, not to noise, and that "Eff ≈ 1" is an empirical claim. |
| S-8 | Lemmas 3, 4 renamed Remarks; δ now calibrated per library cluster b (residual does not depend on the context); Lemma 4 mass condition per b. |
| S-9 | Probing: augmented-context strata re-fitted on D_des with the policy; indistinguishability uses calibrated per-cell probe thresholds, not median τ. |
| S-10 | Related-work positioning added: CHT, SPS, set-membership identification, LF2I/ACORE/Waldo, BayesSim, NPDR, scenario approach, robust conformal. |
| S-11 | "No parameter labels, but multi-trial episodes with an excitation-complete protocol". Ablation A9 (θ-labelled cells on the learned model, LF2I-style) added. |
| S-12 | "q never runs on the test context" presented as a trade-off (§3.0). |
| S-13 | Wilson lower bounds; one marginal-cell allowance; count of failing cells reported; shared test sets noted. |
| S-14 | Efficiency and interval score also under P1/P2 (F3). |
| S-15 | Relative score makes I(C) non-empty; fallback removed; out-of-support flag defined by min L. |
| S-16 | F10 now on W_ISR/W_simISR versus L. |
| S-17 | Coordinates for angles fixed; probing cap, EIG oracle and decision cost defined. |
| S-18 | IG uses a computable denominator. |
| S-19 | Freeze header fixed. |
| S-20 | The ID protocol contains the query design (two query-type trials); ISR and baselines train on identical trial types. |
| S-21 | Outlier trimming (10-NN distance) before farthest-point sampling. |
| S-22 | Simultaneity over queries is simulation-only for δ; real-data version uses one random action with a Bonferroni factor. |
| M-1 | Glossary (§0). |
| M-2 | Kill-test strata C1/C0 defined exactly; principal angle only on contexts with a 1-D Fisher null space (A moved ≥ 3 frames). |
| M-3 | Merge algorithm specified (§13.8). |
| M-4 | Decoder gets coordinate channels and, for E3, a segment channel between pivot and bob; L carried by keypoint geometry. |
| M-5 | Readout functionals defined and (E1) tested; ISR reads out from keypoints and δ absorbs the keypoint-to-functional bias, declared as an asymmetry. |
| M-6 | Thm 1(iv) with the rank term. |
| M-7 | ABC effective sample size reported; degeneracy on identifying contexts stated. |
| M-8 | P2 test set enlarged to 3000 episodes (no-contact ≈ 13% under P2). |
| M-9 | E4 pre-registered (not optional). |
| M-10 | Re-check of [21], [82], [100], [19], [68] against full texts listed as a pre-submission task; [100] already reports a non-identifiable direction. |
| Ambiguities 1–20 | Each answered in §13 (numbered to match the review). |
| IJCV fit | E4 (MuJoCo, rendered, perspective, RGB 64 px) pre-registered; pixel-envelope coverage/sharpness (V1) and IG-as-hallucination-detector AUROC (V2) are primary criteria; frozen DINOv2 ViT-S/14 feature variant (V3) in scope under a feasibility rule; CoPhy CollisionCF as a descriptive public-data test under a feasibility rule; real recordings and diffusion baselines out of scope (stated). §6.5, §9. |

---

## 0. Glossary

- **θ**: hidden physical parameters of an episode. **Θ**: their support (compact box). **π**: training prior.
- **Trial**: a reset plus an action sequence and the rendered frames. **Episode**: trials sharing one θ.
- **ID trials**: the 6 trials of the identification protocol. **Context**: the one trial seen at test time.
  **Query**: a new trial of the same episode whose readout is predicted.
- **φ\*_i**: the descriptor of episode i computed by q from its ID trials. **S**: the support library.
  **j\***: the anchor, the library member nearest φ\*_i.
- **b(j)**: library cluster of member j. **t(C)**: observable stratum of a context. **κ = (b, t)**: cell.
- **R1**: ABC grid posterior with the true simulator. **R2 = sim-ISR**: the ISR procedure with the true simulator on a
  θ-grid (positive control and efficiency reference). **R3**: exact noise-free identified set by continuation.
- **Y_scale**: 1st–99th percentile range of the query readout under the uniform prior P3 (E1, 32 px: 17.7 px).
- **C1 / C0**: certified identifying / non-identifying contexts (§7). **IS_α**: interval score.

---

## 1. Problem statement (in vision terms)

**Data.** An episode is a set of objects with fixed hidden physical parameters θ ∈ Θ ⊂ ℝ^p (mass ratio, Coulomb
friction, restitution, damping, gravity) that are not visible: objects are rendered identically whatever θ is. An
episode contains several trials. A trial w is a reset to an initial state, an action sequence and rendered frames
o^w_0..o^w_{T−1} ∈ [0,1]^{H×H} (H ∈ {32, 48}; E4 RGB 64) with additive pixel noise. θ is constant within an episode.

**Test-time task.** Given one context trial C of a new episode, and a query (the first two frames of a new trial of
the same episode and its actions), predict the query's future frames and a scalar physical readout y = g(o^q) computed
by a fixed pixel functional (E1: the x-position of puck B at query frame 8). The functional is applied to true
frames; no state or θ labels are used in training, calibration or prediction. Simulator labels are used only for
evaluation and for the simulation-only references R1–R3.

**Identifiability.** With h_C(θ) the noise-free context produced by the true simulator from the context's initial
state and actions, the noise-free identified set is Θ_I(C) = {θ ∈ Θ : h_C(θ) = h_C(θ_true)} and the identified
readout set is Y_I(C, q) = {y(θ, q) : θ ∈ Θ_I(C)}. If puck A stops before reaching puck B, Θ_I contains a whole segment
of mass ratios.

**Goal.** A set Ŷ(C, q) (and a pixel envelope) such that (1) y_true ∈ Ŷ with probability ≥ 1 − α, in a sense that
survives a change of the prior over θ that keeps its support (stated exactly in §4); (2) Ŷ is narrow when the clip
identifies what the query depends on, and wide only along the unidentified physics; (3) query-time decisions and probe
actions that are safe under every θ consistent with the clip.

**What is assumed of the data.** No parameter labels, but **multi-trial episodes with an excitation-complete
identification protocol** (S-11): training and calibration episodes contain trials that excite every parameter, and the
protocol is designed with knowledge of Θ (for example, a push that collides for every θ ∈ Θ).

---

## 2. Corrections to GAPS.md (unchanged from v1, refined)

1. "A context-only descriptor cannot represent the unidentified directions" is false as an information statement
   (Y_I(C, q) is a function of C). True statement (Prop. 1): a context-only predictor trained with a proper scoring rule
   under π represents the π-posterior predictive, and every fixed set that misses part of Y_I has low coverage under a
   same-support prior. A support-level target (min/max regression on flattened data, B6) escapes Prop. 1 in the
   population limit and is compared empirically.
2. "Completeness training is necessary" is not provable; Remark 4 says what anchor merging costs; ablation A1 decides.
3. "Coverage holds for every same-support test prior" is false in general; Thm 1(iii) gives the classical TV bound.

---

## 3. The algorithm: Identified-Set Rollouts (ISR)

### 3.0 Summary and the central trade-off

(a) A keypoint world model whose episode descriptor is trained from several trials of the same episode to explain every
trial, including ones it did not see (completeness). (b) A support library of episode descriptors. (c) Test-time
**inversion**: the library members under which the model replays the context within a threshold calibrated per cell,
with anchored conformal scores on support-flattened calibration data. (d) Set-valued rollouts, pixel envelopes, a
minimax-width probe and robust decisions.

The descriptor encoder q is never applied to the test context; E, f and D are, and the replay is the inference.
This is a **trade-off, not a free advantage** (S-12). Gains: the set is a likelihood-type, prior-free object, so
Prop. 1 does not apply, and there is no amortisation gap on the parameter side. Costs: O(|S|) rollouts per context
(33 ms at |S| = 1024 in keypoint space); the library grows like ε^{-p}, so p ≥ 4 is out of scope; training and
calibration need excitation-complete multi-trial episodes; the guarantee is relative to the anchor that q defines on
data never seen at test; and amortised range regression (B6) can in principle give a similar set in O(1). F6 tests
the last point.

### 3.1 Architecture and two-stage training (frozen; benchmarked)

K objects per scene (E1: 2; E2: 1; E3: 2, pivot and bob; E4: 2, box and striker).

- **Keypoint encoder E (single frame).** Conv(c→16, 3, s2), ReLU, Conv(16→32, 3, s2), ReLU, Conv(32→32, 3, s1),
  ReLU, Conv(32→K, 1); spatial softmax with a learned temperature (init 1); soft-argmax → K keypoints, converted to
  pixel units (Finn et al. 2016; Minderer et al. 2019, (verify)). Keypoint identity: §13.4.
- **Decoder D.** Inputs: K Gaussian heatmaps of learned width (init 1.5 px), two coordinate channels, a learned static
  background image, and in E3 one segment channel (distance-to-segment Gaussian between pivot and bob keypoints,
  M-4). Conv(·→32,3), ReLU, Conv(32→32,3), ReLU, Conv(32→c,3), sigmoid.
- **Descriptor encoder q (set of trials).** Per trial: the keypoint state sequence z_t = (k_t, k_t − k_{t−1}) and actions
  through two 1-D temporal convolutions (64 channels, kernel 3) and mean pooling → h_w ∈ ℝ^64; mean over trials;
  MLP(64→64→d_φ). d_φ = 4 for p = 2, 6 for p = 3.
- **Dynamics f.** Interaction network (Battaglia et al. 2016, (verify)): per-object MLP on (own state, a_t, φ) plus summed
  pairwise MLPs on (relative state, φ); 2 hidden layers of 128; outputs a velocity increment; positions integrate.
  Scene geometry such as the pendulum length L is carried by the keypoints (no explicit L input).
- **Stage A (shared by ISR and every learned baseline).** Train E and D as a keypoint autoencoder on frames of
  D_tr: loss ‖D(E(o)) − o‖² per pixel, batch 64 frames, Adam 1e-3, 6000 steps (kill test) / 10000 (full).
  Measured: 131 ms/step at 32 px, 299 ms/step at 48 px, one thread.
- **Stage B.** Freeze E; encode all trials once into keypoint trajectories (cached). Train q and f in keypoint space:
  ℓ(w; φ) = (1/(T−2)) Σ_{t=2}^{T−1} ‖k̂_t − k^obs_t‖² / H² (pixel-normalised), with k̂ the open-loop rollout from
  z_1 = (k^obs_1, k^obs_1 − k^obs_0). Measured: 28 ms per completeness step (16 episodes × 12 trial rollouts), one thread.

Stage B never decodes pixels; the pixel decoder is used for envelopes and figures. This is a keypoint world model with
a pixel encoder and decoder, the class of Minderer et al. (2019); we state it as such.

### 3.2 Completeness objective

Each training episode has M = 6 ID trials (protocol per scene in §13.1; it contains two trials of the query design).
Split into halves A and B, each with one trial of every excitation type. With φ_A = q(A), φ_B = q(B), φ_F = q(A ∪ B):

L_comp = Σ_{w∈B} ℓ(w; φ_A) + Σ_{w∈A} ℓ(w; φ_B) + Σ_{w∈A∪B} ℓ(w; φ_F)
       + λ_ag ‖φ_A − φ_B‖² / (tr Cov_batch(φ) + 1e-6) + λ_var Σ_d max(0, 1 − sd_batch(φ_d)).

Cross-half terms prevent memorising trial content; the full term makes the anchor explain every excitation type at
once; the last two terms (VICReg-style, Bardes et al. 2022, (verify)) prevent collapse. The loss is a neural-process-
style multi-window loss (Garnelo et al. 2018, (verify)) and is not claimed as new; what is specific is that the
descriptor is only computed from excitation-complete trial sets and serves as a support anchor for inversion. A1
tests whether the cross-half terms matter.

### 3.3 Library, frozen keypoint replay score, cells, calibration, sets

**Splits** (by episode). D_tr (Stages A, B and the library; prior π). D_des (design: σ_k², strata cut points, cell
merges, hyperparameter selection; prior = the calibration prior). D_cal (thresholds only). D_te^(P) per test prior.
Calibration and test episodes have their 6 ID trials (calibration: to define the anchor; test: for evaluation only),
one context trial from the context design, and one query trial from the query design.

**Calibration prior (primary): support-flattened.** D_cal and D_des are drawn from the uniform prior on Θ
(log-uniform for ratio parameters). This is a design choice of the calibration experiment (choose diverse objects),
which "only the support matters" requires (BL-4a). Ablations: A7 = calibration on π; A7′ (deployable, label-free) =
calibration on π with inverse-density weights w_i ∝ 1/p̂(φ\*_i) (20-NN density estimate fitted on D_tr descriptors,
weights clipped at 20× their median, weighted split-conformal quantile with the test weight set to the cell maximum,
which is conservative; Tibshirani et al. 2019, (verify)).

**Library.** φ\*_i = q(ID trials of i) for i ∈ D_tr, standardised by the D_tr mean and sd. Remove points whose distance to
their 10th nearest neighbour exceeds the 99th percentile (S-21). Farthest-point sampling (start: point nearest the
mean) to |S| = 1024 (p = 2) or 2048 (p = 3). Each member keeps its episode's true θ_j for evaluation only.

**Frozen score (keypoint space).** For a context C with observed keypoints k^obs_t = E(o^c_t), t = 0..T−1:
L(j; C) = Σ_{t=2}^{T−1} ‖k̂^{(j)}_t − k^obs_t‖² / σ_k², with k̂^{(j)} the rollout under φ_j from z_1, and σ_k² the mean over
D_des of the per-coordinate squared residual of anchor replays (a scalar, frozen after D_des).
Relative score: s(j; C) = L(j; C) − min_{j′∈S} L(j′; C). Ablation A2: absolute score L(j; C).
Because min_{j′} attains 0, I(C) below is never empty (S-15).

**Predicted readout.** ŷ(j; q): the readout read from keypoints of the query rollout under φ_j (E1: x-coordinate of the
right keypoint at query frame 8, in pixels). The true readout uses the pixel functional (§13.9). The keypoint-to-
functional bias enters the residual and therefore δ (declared asymmetry, M-5).

**Observable stratum t(C) = (flag(C), m(C)).** flag(C) ∈ {0, 1} is a pixel-observable event computed by a fixed
functional on the context frames (E1: B moved, i.e. max_t |x_B(o_t) − x_B(o_0)| ≥ 0.5 px with the E1 readout
functional; E2: a bounce, E3: torque applied and bob moved, E4: box moved; §13.7). m(C) ∈ {1, 2}: 2 if
log|{j : s(j; C) ≤ c_0}| exceeds its median over D_des contexts with the same flag, else 1; c_0 = median anchor score on
D_des.

**Cells.** b(j) ∈ {1..K_b}: k-means of the standardised library (K_b = 6 kill test, 8 full; §13.6). Cell κ = (b, t).
Cells with expected calibration count below n_min = 40 are merged by the algorithm in §13.8, which never merges across
flags. The residual threshold δ is indexed by b only (the residual does not depend on the context, S-8).

**Anchor.** j\*(i) = argmin_{j∈S} ‖φ\*_i − φ_j‖ (standardised), φ\*_i from episode i's own ID trials.

**Calibration.** For each calibration episode i: s_i = s(j\*(i); C_i), κ_i = (b(j\*(i)), t(C_i));
e_i = |y_i − ŷ(j\*(i); q_i)|. With α = 0.1, α_1 = α_2 = 0.05 and the order-statistic quantile
Q_α(x_1..x_n) = x_(⌈(n+1)(1−α)⌉) (+∞ if the index exceeds n):
τ_κ = Q_{α_1}({s_i : κ_i = κ}), δ_b = Q_{α_2}({e_i : b(j\*(i)) = b}),
and the pixel radius δ^px_b = Q_{α_2}({95th percentile over pixels of |o^q_{i,8} − D(k̂^{(j\*(i))}_8)|}).

**Identified set.** I(C) = {j ∈ S : s(j; C) ≤ τ_{(b(j), t(C))}}.

**Prediction set.** Ŷ(C, q) = ∪_{j∈I(C)} [ŷ(j; q) − δ_{b(j)}, ŷ(j; q) + δ_{b(j)}]; the reported interval is its convex
hull (width W). **Pixel envelope** at the readout frame: per pixel [min_{j∈I(C)} D(k̂^{(j)}_8) − δ^px, max_{j∈I(C)} D(k̂^{(j)}_8) + δ^px]
with δ^px the maximum δ^px_b over clusters present in I(C). Computed over all of I(C) at the readout frame only
(≤ 1024 decodes ≈ 0.9 s/core at 32 px); envelopes at all frames for figures use I(C) thinned to 64 members.

**Identification gap (computable, S-18).** IG(C, q) = W / (2 · median_{j∈I(C)} δ_{b(j)}).

**Out-of-support flag.** min_j L(j; C) > τ_supp, with τ_supp the 0.99 quantile of min_j L on D_cal.

### 3.4 Probe selection (minimax remaining width)

Candidate probes 𝓑 (§13.14). For b ∈ 𝓑 and j ∈ I(C) (thinned to ≤ 256 by farthest-point sampling in φ), imagine the
probe trial's keypoint rollout k̂^b(j). Member j′ is *not excluded by b if the truth were j* when
s_b(j′ | j) ≤ τ^pr_{b(j′)}, where s_b(j′ | j) is the relative replay score of j′ on the imagined trial of j (with
min over I(C)) and τ^pr is a per-cluster threshold calibrated on D_cal probe trials (random probe, anchored score, α_1).
N_b(j) = {j′ : s_b(j′ | j) ≤ τ^pr_{b(j′)}}. W(b) = max_j [max_{j′∈N_b(j)} ŷ(j′; q) − min_{j′∈N_b(j)} ŷ(j′; q)]. Choose
b\* = argmin W(b) (ties: lowest action cost). Classical relatives: query-by-committee (Seung et al. 1992), model
discrimination (Box and Hill 1967), both (verify).

After executing b\*, the context is C ⊕ (b\*, frames), its score sums the two trials, flag = OR of the trials' flags,
and m-cut points for augmented contexts are re-fitted on D_des with the same policy. Thresholds τ^aug are calibrated on
D_cal episodes that ran the same policy (the policy uses the trained model; the simulator renders the probe trial).
Validity after probing is claimed only for this policy-matched calibration.

### 3.5 Robust decisions

For A_q (§13.15) and target zone 𝒢, declare a^q safe if Ŷ(C, a^q) ⊆ 𝒢; choose the safe action of least cost; else
probe (if allowed) or abstain. The parameter part (j\* ∈ I) holds simultaneously over A_q. In simulation δ_b is
calibrated on max_{a∈A_q} residuals (branching the query from the same initial state); on real data this is not
possible, and δ is calibrated on one random action with level α_2/|A_q| (Bonferroni) (S-22).

### 3.6 Pseudocode

```
STAGE_A(D_tr):  train E, D on frames, loss ||D(E(o)) - o||^2
CACHE:          k_obs = E(o) for every frame of every split; z_1 = (k_1, k_1 - k_0)
STAGE_B(D_tr):  for step: episodes -> halves A, B; phi_A, phi_B, phi_F = q(A), q(B), q(A∪B)
                loss = sum_B ell(.;phi_A) + sum_A ell(.;phi_B) + sum_all ell(.;phi_F) + ag + varfloor
LIBRARY:        Phi = standardise([q(ID_i) for i in D_tr]); trim 10-NN outliers; S = FPS(Phi, |S|); b = kmeans(S)
DESIGN(D_des):  sigma_k^2; c_0; m cut points per flag; expected cell counts -> merges (never across flags)
CALIBRATE(D_cal):
  for i: j* = argmin_j ||phi*_i - phi_j||;  s_i = L(j*;C_i) - min_j L(j;C_i);  kappa_i = (b(j*), t(C_i))
         e_i = |y_i - yhat(j*; q_i)|;  r_i = pct95_pixels |o^q_i,8 - D(khat^(j*)_8)|
  tau[kappa] = Q_{a1}(s in kappa);  delta[b] = Q_{a2}(e in b);  delta_px[b] = Q_{a2}(r in b)
PREDICT(C, q):
  L = [L(j;C) for j in S]          # one batched keypoint rollout, 33 ms at |S|=1024
  s = L - min(L);  t = t(C);  I = {j : s[j] <= tau[(b(j), t)]}
  Y = hull(∪_j [yhat(j;q) ± delta[b(j)]]);  envelope at readout frame over I;  IG;  OOS flag
PROBE(C, q, B):  as in §3.4
```

---

## 4. Theory

Standing assumptions: **A1** (θ constant per episode; supp π′ ⊆ Θ = supp of the calibration prior). **A2** (pure prior
shift: given θ, everything else — initial states, designs, actions, noise, ID protocol — has the same law in training,
calibration and test). **A3** (deterministic rigid-body dynamics; i.i.d. Gaussian pixel noise). **A4** (appearance
independent of θ; fixed camera; known frame rate; known object count). **A5** (calibration episodes i.i.d. from the
calibration prior π_c; test episode independent; library, model, cells, strata fixed before calibration).

Status labels: **[classical]**, **[classical, new use]**, **[remark]** (short observation, no claim of depth).

### Proposition 1 (prior dependence of amortised in-context uncertainty) [classical core; WM statement is a remark]

*Setting.* θ = (u, v). Let 𝓔 be a set of contexts on which the likelihood of C depends on θ only through u, and
P(𝓔 | θ) depends only on u (E1: "A does not reach B"; u = μ, v = r). Pixel noise is allowed: u need not be a function
of C. The query readout is y = G(u, v, q), continuous in v. Let U(C, q) be any fixed set-valued predictor.

(a) *Ensembles in the population limit.* If each member minimises squared loss over a class containing
E_π[y | C, q], all members equal it and the member spread on 𝓔 is zero, while Y_I has positive width whenever G
depends on v. A heteroscedastic head trained by Gaussian NLL converges to Var_π(y | C, q), a functional of π(v | u).
Finite ensembles disagree through initialisation; the empirical statement is about magnitude, not zero.

(b) *Marginal failure under a same-support prior.* Suppose there is a measurable family of relatively open, nonempty
sets V_0(u) ⊆ supp π(· | u) such that, under π and given C ∈ 𝓔, with probability at least 1 − γ (over (u, C)) the set
U(C, q) contains no readout G(u, v, q) with v ∈ V_0(u). Let π′(du, dv) = π_u(du)[(1 − ε) ν_u(dv) + ε π(dv | u)] with ν_u
uniform on V_0(u). Then supp π′ = supp π and P_{π′}(y ∈ U(C, q) | C ∈ 𝓔) ≤ ε + γ.

(c) *Which procedures satisfy (b).* Equal-tailed credible intervals, ensemble ranges, heteroscedastic intervals,
MC-dropout quantiles, split/Mondrian conformal [ŷ_π ± δ] with 2δ below the width of Y_I, and CQR at fixed interior
levels: each leaves posterior mass in the tails of v, hence misses a relatively open v-set. This holds whether the
calibration is on π or flattened, as long as the fixed set misses part of Y_I; flattening changes *which* part is
missed (the extremes, under uniform calibration). A min/max (support-level) regressor contains Y_I in the population
limit and does not satisfy (b); B6 is therefore compared empirically, not by this proposition.

*Proof of (b).* On 𝓔 the joint law of (u, C) is the same under π and π′ (same u-marginal; likelihood and P(𝓔 | ·) free of
v), and given (u, C) the variable v has law π′(· | u) under π′, independent of C. On the event where U misses V_0(u),
coverage requires v ∉ V_0(u), which has π′-probability ≤ ε. Add γ for the complement. ∎

*Status.* Classical in econometrics: prior dependence and under-coverage of credible sets in non-identified models
(Poirier 1998; Gustafson 2015; Moon and Schorfheide 2012), and the requirement that robust sets contain the identified
set (Imbens and Manski 2004), all (verify). The world-model statement is a remark; it motivates the baselines.

### Theorem 1 (coverage of anchored Mondrian identified sets) [classical, new use]

Let κ_0 = (b(j\*_0), t(C_0)) be the test cell, s_0 = s(j\*_0; C_0), e_0 = |y_0 − ŷ(j\*_0; q_0)|.

(i) *Calibration prior.* If the test prior equals π_c: P(j\*_0 ∈ I(C_0) | κ_0 = κ) ≥ 1 − α_1 for every cell κ, and
P(y_0 ∈ Ŷ(C_0, q_0) | b(j\*_0) = b) ≥ 1 − α_1 − α_2 for every cluster b. Also P(pixel-envelope event) ≥ 1 − α_1 − α_2,
where the event is "at least 95% of the pixels of the true readout frame lie in the envelope".

(ii) *Simultaneity.* j\*_0 ∈ I(C_0) does not involve the query; with δ calibrated on max over A_q, the readout coverage
is simultaneous over A_q.

(iii) *Same-support prior shift (TV bound).* For a test prior π′ with supp π′ ⊆ Θ, write π_{c,κ} and π′_κ for the laws of
θ given κ_0 = κ under π_c and π′ (well defined by A2), and g_κ(θ) = E_cal[P(s_0 ≤ τ_κ | θ, κ_0 = κ)], the θ-conditional
anchor coverage in cell κ. Then
P_{π′}(j\*_0 ∈ I(C_0) | κ_0 = κ) ≥ 1 − α_1 − TV(π′_κ, π_{c,κ}) · osc_κ, with osc_κ = sup_θ g_κ(θ) − inf_θ g_κ(θ) over
θ ∈ supp π_{c,κ}, and marginally P_{π′}(j\*_0 ∈ I(C_0)) ≥ 1 − α_1 − Σ_κ P_{π′}(κ_0 = κ) TV(π′_κ, π_{c,κ}) osc_κ.
The same holds for the residual with b in place of κ. Exact (no loss) when π′_κ = π_{c,κ} or when the score is pivotal
within the cell (g_κ constant). In simulation g_κ is measured directly by coverage per true-θ bin (F12).

(iv) *Training-conditional.* With probability ≥ 1 − β over the calibration set,
P(j\*_0 ∈ I(C_0) | cal, κ_0 = κ) ≥ 1 − α_1 − 1/(n_κ + 1) − √(log(1/β)/(2n_κ)) (DKW–Massart; Vovk 2012).

*What the theorem is about (S-3).* The guarantee concerns a latent target (the anchor defined by q applied to the test
episode's unobserved ID trials) and is conditional on an unobservable cell (b depends on those trials). The statement a
user can rely on is the marginal one, Σ_κ P(κ_0 = κ) × cell coverage; under shift both the cell weights and the
within-cell laws change, which (iii) accounts for. If q merges directions that matter, validity survives through δ
(Remark 4) but tightness does not. Readout coverage uses a Bonferroni split; any superset (I = S) is also valid, so
**Theorem 1 says nothing about set size. Tightness is an empirical claim** outside the exact affine model of Thm 2.

*Proof.* (i) A5 makes (s_i, e_i, κ_i) i.i.d. under π_c, i = 0..n. Conditional on the cell labels and κ_0 = κ, the scores in
κ and s_0 are exchangeable; the split-conformal rank argument gives P(s_0 ≤ τ_κ | κ_0 = κ, n_κ) ≥ 1 − α_1. The event
s_0 ≤ τ_κ equals j\*_0 ∈ I(C_0) because j\*_0 is tested against its own cell's threshold (the device of class-conditional
conformal classification). Residuals are exchangeable within b; union bound. The pixel statement is identical with
δ^px. (ii) Same with the max residual. (iii) By A2, P_{π′}(s_0 ≤ τ_κ | κ_0 = κ) = ∫ g_κ dπ′_κ, and ∫ g_κ dπ_{c,κ} ≥ 1 − α_1 by
(i). For probability measures μ, ν and a bounded g, |∫ g d(μ − ν)| ≤ TV(μ, ν)(sup g − inf g). (iv) One-sided DKW–Massart
for the empirical score distribution in κ, plus the rank term. ∎

*Status.* Mondrian and class-conditional conformal prediction (Vovk, Gammerman and Shafer 2005; Vovk 2012; Lei, Robins
and Wasserman 2013); label-shift robustness of class-conditional conformal (Podkopaev and Ramdas 2021); TV- and
f-divergence-robust conformal prediction (Barber, Candès, Ramdas and Tibshirani 2023, Ann. Stat.; Cauchois, Gupta, Ali
and Duchi, JASA 2024), of which (iii) is the Mondrian specialisation; criterion-function sets (Chernozhukov, Hong and
Tamer 2007); all (verify). **New in this instantiation**: the anchored score that replaces θ labels by a learned
multi-trial descriptor and gives exact finite-library coverage without a covering argument; cells in a learned
descriptor space; no simulator at any stage of ISR.

*Not given.* Coverage conditional on θ or on C (impossible distribution-free in general: Lei and Wasserman 2014;
Foygel Barber et al. 2021, (verify)); coverage per simulator-certified context type (F1b is empirical); coverage
outside the support; coverage under a shift of the context design (covariate shift with a known design ratio, to which
weighted conformal applies; stated, not tested); coverage after probing without policy-matched calibration.

*A7 (calibration on π) is justified by (iii), not by (i)* (S-5): it is exact only where π_κ = π_{c,κ}.

### Theorem 2 (set geometry and the Fisher information of the context) [classical]

*Setting.* h : Θ → ℝ^n the noise-free context observation map (here: object keypoint positions over the context frames,
n = 2K(T−2)), o = h(θ_0) + ε, ε ~ N(0, σ² I), h affine near θ_0 with Jacobian J of rank r, 𝓘 = JᵀJ/σ², relative score
s(θ) = (‖o − h(θ)‖² − min_{θ′∈ℝ^p}‖o − h(θ′)‖²)/σ², A_c = {θ ∈ Θ : s(θ) ≤ c}, readout y = gᵀθ.

1. s(θ) = (θ − θ̂)ᵀ𝓘(θ − θ̂) with θ̂ = θ_0 + J⁺ε, and s(θ_0) = ‖P_J ε‖²/σ² ~ χ²_r for every θ_0 (pivotal);
   c = χ²_r(1 − α) gives exact coverage for every θ_0; truncation by Θ only enlarges A_c (s_Θ ≤ s_{ℝ^p}).
2. The recession directions of A_c are null(𝓘) = null(J); on {θ_0 ∈ A_c}, A_c ⊇ Θ ∩ (θ_0 + null J).
3. If g ∈ range(𝓘) and Θ does not truncate, the readout width is 2√(c gᵀ𝓘⁺g) = O(σ); if g has a component in
   null(𝓘), the width is at least that of Y_I, which does not shrink with σ.
4. If h is C¹ with constant rank r in a neighbourhood of θ_0 (θ_0 a regular point), the noise-free identified set is
   locally a C¹ manifold of dimension p − r tangent to null J(θ_0); at a regular point, local identification holds iff
   𝓘(θ_0) is nonsingular (Rothenberg 1971, (verify)).

*Remark (absolute score).* The absolute score at the truth is χ²_n; its set is empty with probability about α and has
half-widths of order σ(2n)^{1/4}/√λ instead of σ√c/√λ. With keypoint scoring n = 40 in the E1 kill test, so the
difference is smaller than with pixels; A2 is kept as a demonstration of the classical fact, not as an informative test.

*Proof.* As in v1: o − h(θ) = ε + J(θ_0 − θ); subtract the unconstrained minimum; support function of the ellipsoidal
cylinder; constant-rank theorem. ∎ This is the reference geometry for the structure metrics (§7).

### Remark 3 (sandwich)

If max_{j∈S}|L(j; C) − L\*(j; C)| ≤ η, where L\* is the replay loss with the true simulator at θ_j, then
|s − s\*| ≤ 2η and {j : s\* ≤ τ − 2η} ⊆ I(C) ⊆ {j : s\* ≤ τ + 2η}. This does **not** imply that ISR inherits the R2 set or
that Eff ≈ 1 (S-7): R2 has its own anchors and thresholds, and η is not small. Thresholds are calibrated to the
model's own misfit, not to noise; efficiency relative to R2 is measured, not derived.

### Remark 4 (anchor merging forces width)

If two parameter values with readout difference Δ share their anchor cluster's predictions (same library member with
probability one), and the calibration law of cluster b gives each a neighbourhood of mass > α_2 on which y varies by
< ε, then δ_b ≥ Δ/2 − ε, so every set using that member has width ≥ Δ − 2ε, including on identifying contexts.

### Summary of status

| Result | Status |
|---|---|
| Prop. 1 | classical core (Poirier; Gustafson; Moon–Schorfheide; Imbens–Manski); world-model statement is a remark |
| Thm 1 (i), (ii), (iv) | classical mechanism (Mondrian / class-conditional conformal); new instantiation (anchored score, learned cells, label-free, simulator-free) |
| Thm 1 (iii) | classical (TV-robust conformal, Barber et al. 2023; Cauchois et al. 2024), Mondrian specialisation |
| Thm 2 | classical (Wald/LR geometry, constant-rank theorem, Rothenberg) |
| Remarks 3, 4 | short observations |
| B6 versus ISR, tightness, structure | empirical (criteria F3, F4, F6) |

**Positioning (S-10).** The relative score is a criterion-function confidence set (Chernozhukov–Hong–Tamer 2007);
finite-sample exact parameter sets in system identification exist as Sign-Perturbed Sums (Campi and Weyer 2005;
Csáji, Campi and Weyer 2015) and set-membership identification (Milanese and Vicino 1991); calibrated critical-value
functions over θ are LF2I/ACORE/Waldo (Dalmasso, Izbicki and Lee 2020; Dalmasso et al. 2024 (arXiv 2107.03920);
Masserano et al. 2023), which give θ-conditional coverage but need θ and a simulator; learned likelihood surrogates and
amortised posteriors for simulators are BayesSim (Ramos, Possas and Fox 2019) and neural posterior domain randomisation
(Muratore et al. 2021); the scenario approach gives sample-based robust decisions (Calafiore and Campi 2006; Campi and
Garatti 2008); all (verify). ISR is a **new combination in a new domain with modest algorithmic novelty**: the anchored
label-free calibration, completeness training for a support anchor, and the identifiability-stratified evaluation of
pixel world models. The paper says so.

---

## 5. Baselines and references

### 5.1 Methods

All learned methods share Stage A (the same E and D), the Stage-B optimiser and step count, D_tr, the calibration split
and α = 0.1; each gets 4 tuning configurations selected on D_des by its own training loss (§13.11). Every calibrated
method exists in two versions: **-π** (calibrated on a split drawn from π, same size as D_cal) and **-U** (calibrated on
D_cal, uniform prior), so that ISR-U is compared with flattened baselines and ISR-π (A7) with π-calibrated ones.

| id | Method | Notes |
|---|---|---|
| B1 | In-context point descriptor (PhysiCalWorld-style [21]): d = q_ctx(one trial), f predicts another trial of the same episode under d; readout from keypoints | trained on (any trial, any other trial) pairs from the 6 ID trials; point output |
| B2 | Deep ensemble, 5 × B1 with heteroscedastic readout heads; 5%/95% quantiles of the Gaussian mixture | -π / -U conformalised versions too |
| B3 | MC dropout (p = 0.1, 30 samples) and a heteroscedastic Gaussian head on (d, z^q_1) | -π / -U conformalised |
| B4(a) | Split conformal on B1's readout residual, marginal | -π / -U |
| B4(b) | Mondrian conformal on B1's residual by the **pixel-observable event flag** (same functional as ISR) | -π / -U; realisable |
| B4(d) | Mondrian conformal on B1's residual by k-means (K = 6) clusters of B1's own in-context descriptor d | -π / -U; realisable |
| B5 | CQR (5%/95% quantile heads on (d, z^q_1)) with Mondrian by flag (B5b) or by d-clusters (B5d) | -π / -U |
| B6 | Range regression: quantile heads at 0.005/0.995, trained with support-flattened importance weights, then Mondrian-by-flag CQR conformalisation; B6-U uses label-free weights 1/p̂(q_ctx averaged over the episode's ID trials); B6-O uses oracle weights π_U(θ)/π(θ) | B6-O is an upper bound, not deployable |
| B7 | Weighted conformal (Tibshirani et al. 2019) on B5b with the true density ratio π′/π evaluated at calibration θ | shift oracle |
| B9 | Stochastic in-context model (conditional VAE: q_ctx outputs a Gaussian, KL to N(0, I), β = 1), 50 sampled rollouts → 5%/95% quantiles | -π / -U conformalised; the "VAE" comparison |
| A9 | ISR's learned model with **θ-labelled** cells (k-means in standardised θ instead of φ, θ from the simulator), LF2I-style | measures the cost of label-freeness (S-11) |
| R1 | ABC grid posterior with the true simulator and keypoint-level likelihood, prior π and uniform; 90% equal-tailed credible interval | effective sample size reported; degenerate (one grid point) on most identifying contexts (M-7) |
| R2 = sim-ISR | §3.3 with the true simulator: observed keypoints = E1 readout-functional positions of both pucks, "library" = θ-grid (kill: 96 × 96 in standardised (log r, μ); 3-parameter scenes 40³), anchor = nearest grid point to θ_true, cells = k-means of the grid (same K_b) × same strata rule, residual e = |y − y_sim(anchor)|, same splits and α | positive control and efficiency reference |
| R3 | Noise-free identified set by continuation: {θ : max_{t,k}|x_k(t; θ) − x_k(t; θ_true)| ≤ 0.05 px} evaluated on a 512 × 512 grid (3-parameter: 128³) **plus** a 2000-point line search along each null coordinate through θ_true (identified coordinates fixed at truth); R3 width = range of the noise-free readout over that set | ground truth of identifiability |

Ablations of ISR: A1 no completeness (descriptor trained as B1; anchors = mean of q_ctx over ID trials; identical
inversion); A2 absolute score; A3 one global threshold; A4 no observable strata; A5 |S| ∈ {256, 1024, 4096}; A6
d_φ ∈ {2, 4, 8}; A7 calibration on π; A7′ label-free inverse-density-weighted calibration on π; A8 the ISR-rob variant is
removed (it depended on ω̂); A9 θ-labelled cells. Negative controls NC1, NC2 (§8.2).

Out of scope on CPU (stated in the paper): a diffusion video world model baseline in the style of DIAMOND [4]; B9 is
the stochastic generative stand-in.

### 5.2 Equalisation and declared asymmetries (BL-1e)

| Aspect | Rule |
|---|---|
| Encoder/decoder | identical Stage A for all methods (same weights per seed) |
| Stage-B compute | 192 trial-rollouts per step for every method (ISR: 16 episodes × 12; B1/B9: 192 pairs; heads: 192 samples), 20k steps (kill: 8k); wall-clock and step counts reported |
| B2 | 5 × B1 compute (declared) |
| Readout supervision | B2/B3/B5/B6/B9 heads regress the pixel-functional readout of training query-type trials directly; ISR never sees y in training and pays the keypoint-to-functional bias through δ (declared) |
| Calibration data | ISR's calibration uses the 6 ID trials of each calibration episode (privileged; declared as a data requirement). Baselines use context + query only |
| Tuning | 4 configurations each, chosen by own loss on D_des (never by coverage) |

---

## 6. Environments

All 2-D scenes are simulated in numpy (semi-implicit Euler, 20 substeps per frame), rendered as anti-aliased discs
(4× supersampling, `bench/e1_render.py`), Gaussian pixel noise σ = 0.02, uint8. Training prior: 0.9 π_mode + 0.1 uniform
(log-uniform for ratios), so supp π = Θ. Calibration and design prior: uniform. Test priors: P0 = π, P1, P2 (shifted,
same support), P3 = uniform, P_out (outside the support; limitation only).

### 6.1 E1: two pucks on a track (kill-test scene; frozen geometry from the Monte-Carlo)

- **Physics.** Collinear. A (mass 1) kicked with velocity v at t = 0; B (mass r) at rest; Coulomb deceleration μg;
  instantaneous collision with restitution e; walls at 0 and 2.0 m with restitution 0.5. Puck radius 0.10 m.
- **Parameters.** Kill test θ = (r, μ), r ∈ [0.25, 4], μ ∈ [0.05, 0.8], e = 0.9 known. E1-full θ = (r, μ, e),
  e ∈ [0.5, 0.95].
- **Frames.** dt = 1/15 s, T = 12 frames per trial; track 2.0 m → 32 px (kill) / 48 px (full).
- **Priors.** π_mode: log r ~ N(0, 0.1²), μ ~ N(0.3, 0.03²), (full: e ~ N(0.8, 0.03²)). P1: log r uniform on
  [log 0.25, log 0.35] ∪ [log 2.5, log 4], μ uniform. P2: μ ~ U[0.05, 0.15], r log-uniform. P_out: r ∈ [4.5, 6].
- **Context design.** A at x = 0.15 m, gap (surface to surface) ~ U[0.06, 0.40] m, kick v ~ U[0.5, 1.8] m/s.
- **Query design.** Gap 0.05 m, kick v_q ~ U[1.2, 2.0] m/s; collides for every θ ∈ Θ (checked on 50k draws).
  Readout: x-position of B at query frame 8 (0.53 s).

**Monte-Carlo results (frozen geometry "G4"; `bench/e1_geometry_results.txt`; 100k contexts per prior).**

| prior | collision with ≥ 3 post-collision frames (C1) | stop before B | still moving, no contact | late collision (excluded) | no-contact contexts where A moves < 3 frames |
|---|---|---|---|---|---|
| π (P0) | 50.0% | 49.9% | 0.1% | 0.0% | 2.5% |
| P1 | 41.3% | 57.9% | 0.7% | 0.2% | 21.7% |
| P2 | 85.3% | 8.9% | 4.5% | 1.3% | 0.0% |
| P3 | 41.3% | 58.0% | 0.6% | 0.2% | 21.3% |

The v1 geometry gave 3.8% collisions under π (review: 5.3%); it is replaced.

Readout and resolution (32 px; v_q = 1.6 m/s; B's x in px at query frame 8):

| μ \ r | 0.25 | 0.35 | 0.5 | 1 | 2 | 2.5 | 3 | 4 |
|---|---|---|---|---|---|---|---|---|
| 0.1 | 22.2 | 20.8 | 19.0 | 15.1 | 11.1 | 10.0 | 9.1 | 7.9 |
| 0.3 | 17.5 | 16.1 | 14.4 | 10.6 | 7.6 | 6.9 | 6.5 | 6.0 |
| 0.6 | 11.1 | 10.2 | 9.3 | 7.4 | 6.1 | 5.9 | 5.7 | 5.5 |

- Y_scale (P3, v_q random): 17.7 px at 32 px, 26.6 px at 48 px.
- R3 width on no-contact contexts over a μ grid: median 8.8 px (0.50 Y_scale), min 3.8, max 14.4.
- State-level sim-ISR (`e1_r2_check.py`, centroid noise measured from renders: sd 0.032 px at 32 px, 0.021 px at 48 px):
  median readout width 0.15 px on C1 (90th percentile 3.7 px) and 7.1 px on no-contact contexts (0.40 Y_scale).
- The heavy end is compressed by physics (y ∝ 1/(1 + r) through v_B′): between r = 2.5 and 4 the readout changes by
  0.9 px at μ = 0.3 (1.4 px at 48 px). This limits identification *within* the heavy range, not the gap between the
  heavy range and the training mode (≈ 4 px), which is what P1 probes. Stated as a property of the scene.
- Readout functional (frozen, §13.9) tested on 3000 renders: bias −0.13 px, sd 0.05 px, unchanged when the pucks touch.
- Because 21.7% of no-contact contexts under P1 have A moving < 3 frames, μ is only bounded there (partial 2-D null);
  structure metrics use only contexts with a 1-D Fisher null space (M-2).
- **ID protocol (§13.1)** contains two query-design trials (S-20).
- **Probes.** 8 kick speeds × 2 gaps (0.05 m, 0.40 m).
- **Decision.** A_q = 8 kick speeds {1.2, …, 2.0}; zone = interval of width 0.15 Y_scale centred on the P3 median of y.

### 6.2 E2: bouncing ball (two-dimensional null space, graded identifiability)

θ = (g ∈ [4, 16] m/s², e ∈ [0.3, 0.95]); side view 2 m × 2 m, radius 0.06 m, 48 px, dt = 1/30 s, T = 16. π_mode:
g ~ N(9.8, 0.3²), e ~ N(0.7, 0.03²). P1: g ∈ [4, 6], e ∈ [0.85, 0.95]; P2: g ∈ [14, 16], e ∈ [0.3, 0.45]; P_out:
g ∈ [18, 22]. Contexts (design-controlled mixture 30/40/10/20%): (i) flight without bounce (g identified), (ii) bounce
(both), (iii) at rest, no action (2-D null space), (iv) low drop h_0 < 0.1 m (e weakly identified). Query: throw from
h_0 = 1 m, (v_x, v_y) ~ U([0.3, 0.8] × [0, 1]); readout: ball centroid height at frame 20 (functional §13.9).
Probes: 8 throws. Decision: v_x from 8 values so that the second contact lands in a 6 px bin.

### 6.3 E3: torque pendulum (visible length, hidden mass and damping)

φ̈ = −(g/L) sin φ − bφ̇ + u/(mL²), g known. θ = (m ∈ [0.5, 2] kg, b ∈ [0.02, 0.5] s⁻¹); visible nuisance
L ∈ [0.4, 0.8] m per episode. 48 px, dt = 1/30 s, T = 16. π_mode: log m ~ N(0, 0.1²), b ~ N(0.1, 0.01²).
P1: m ∈ [1.6, 2], b ∈ [0.35, 0.5]; P2: m ∈ [0.5, 0.6], b ∈ [0.02, 0.05]; P_out: m ∈ [2.5, 3]. Contexts (40/40/20%):
free swing (b identified), torque pulse from rest (both), at rest without torque (neither). Query: pulse
u ~ U[0.5, 3] N·m for 0.2 s; readout: bob angle at frame 15. Probes: 8 pulses. Decision: u from 8 values reaching a
target angle band without exceeding a limit.

### 6.4 E4 (pre-registered): MuJoCo block push, rendered (EGL, 64 px RGB, perspective)

Textured box (0.1 m cube, checker texture) on a textured plane; camera at 45° elevation, perspective; a free striker
sphere (radius 0.03 m, 0.2 kg, red) or a kinematic pusher. θ = (m_box ∈ [0.2, 2] kg log-uniform, μ ∈ [0.1, 1.0]).
π_mode: log m ~ N(0, 0.1²), μ ~ N(0.4, 0.04²); P1: m ∈ [1.5, 2], μ ∈ [0.1, 0.2]; P2: m ∈ [0.2, 0.3], μ ∈ [0.8, 1.0].
Contexts (design 35/30/35%): (i) slow kinematic push 0.1 m/s for 0.5 s then stop (neither identified), (ii) fast push
1 m/s then stop (μ from the slide), (iii) striker impact at 1–2 m/s (m and μ). Query: striker at v_q ~ U[1, 2] m/s;
readout: x-centroid of the box mask (colour threshold, §13.9) in the image at frame 15 (dt = 1/15 s, T = 16).
Oracles at **state level** (box pose trajectory projected through the camera matrix, keypoint noise from measured
centroid noise): R2 on a 48 × 48 grid of MuJoCo rollouts per context, R3 by continuation; labelled "approximate" in
the paper. Flag: box moved ≥ 0.5 px. Rendering cost 37 ms/frame (measured by the PI).

### 6.5 Vision-backbone and public-data extensions (scope decided now)

- **V3 frozen features (in scope, feasibility rule).** Replace E by frozen DINOv2 ViT-S/14 features
  (`facebookresearch/dinov2`, 112 × 112 input upsampled from the frames, 8 × 8 patch grid) with a trainable 1 × 1 conv
  to K heatmaps and soft-argmax; everything else unchanged. Run on E1-full and E4. Rule: benchmark in step 0 of the
  full study; run if the weights download and throughput is ≥ 15 frames/s on 4 threads (E1-full needs ≈ 1.2M frames;
  with a subset of 4000 training episodes); otherwise report as future work. Criteria: F1 and V2 only (secondary).
- **CoPhy CollisionCF [92] (descriptive, feasibility rule).** Each example has an observed sequence and a counterfactual
  sequence sharing mass and friction confounders: an episode with M = 2 trials, so completeness training is weak and ISR
  is run with M = 2. In scope only if the subset downloads within 20 GB and its licence allows research use; frames
  down-sampled to 64 px; state labels give the event flag (collision in the observed sequence). Reported descriptively
  (coverage and width by collision flag, ISR vs B4b/B5b); no pass/fail.
- **Out of scope (stated as limitations):** real recordings of pucks (no hardware), ComPhy [70] (QA format, charge),
  V-JEPA 2 / LeWM features (GPU needed; Colab optional, not pre-registered).

---

## 7. Metrics (frozen)

**Strata.** Certified (simulator): C1 = identifying, C0 = non-identifying. In E1 kill test: C1 = collision with ≥ 3
post-collision frames, C0 = no contact (stop or still moving); late collisions excluded from criteria and reported.
In the full study: by R2 width, identifying if W_R2 ≤ 0.1 Y_scale, non-identifying if ≥ 0.5 Y_scale, weak otherwise.
Observable strata: the flag (and m) of §3.3.

1. **Coverage.** Fraction with y ∈ hull(Ŷ), Wilson 95% interval. Anchor coverage; pixel-envelope event rate.
2. **Width.** W (px). **Efficiency against sim-ISR:** Eff(C) = W_ISR / W_R2 on contexts with W_R2 ≥ 0.2 Y_scale;
   excess X(C) = (W_ISR − W_R2)/Y_scale on identifying contexts. Separation Δ_M = median W_M(C0) − median W_M(C1).
3. **Interval score** IS_α = W + (2/α)·dist(y, hull), α = 0.1 (Winkler; Gneiting and Raftery 2007, (verify)).
4. **Structure.** Coordinates: each parameter mapped linearly to [0, 1] over Θ (log scale for r and m). On contexts
   whose Fisher information (state-level keypoint map, central differences with step 1e-3 in these coordinates,
   noise σ_c = measured centroid sd) has λ_min/λ_max < 10⁻³: principal angle between the top principal axis of
   {θ_j : j ∈ I(C)} (requires |I(C)| ≥ 5) and the null eigenvector. Null-segment recovery: fraction of the R3 set's
   extent along the null direction, in bins of 0.05, that contains at least one θ_j, j ∈ I(C). 2-D null spaces: fraction
   of the R3 area (bins 0.05 × 0.05) covered by the convex hull of {θ_j}.
5. **Graded identifiability.** Spearman(W_ISR, W_R2).
6. **Prior shift.** Coverage over P0–P3; **per-θ-bin coverage** (4 × 4 bins in the unit coordinates; 4 × 4 × 3 for
   3-parameter scenes) under P3, worst bin reported (measures g_κ of Thm 1(iii)).
7. **Vision metrics (primary).** V1: pixel-envelope event rate (≥ 95% of true pixels in the envelope) and sharpness
   (number of "unidentified pixels", envelope width > 0.5, at the readout frame). V2: IG as a hallucination detector:
   AUROC of IG for H(C) = {|ŷ_B1 − y| > 0.15 Y_scale} (the standard in-context world model is wrong), under P1;
   compared with B2 member spread and B3 predicted standard deviation as detector scores.
8. **Decisions.** False-confidence rate FCR = P(declared safe and y ∉ zone); success; abstention; regret vs the
   θ-informed oracle. Cost of an action = its kick speed (E1), throw speed (E2), torque (E3), striker speed (E4).
9. **Probing.** Target width w\* = 2δ̄ + median W_R2(C1); number of probes to reach W ≤ w\*, capped at 4 (not reached
   counts 5); random probes (uniform without replacement); EIG oracle: θ-grid posterior under the true simulator and
   uniform prior, greedy choice of the probe with the largest expected reduction of the readout's posterior variance
   (outcomes integrated over the grid predictive, keypoint noise σ_c). Coverage after probing (policy-matched).
10. **Support.** Out-of-support flag detection rate on P_out, separately for C1 and C0 (predicted near zero on C0).
11. **Model gate quantity.** δ̄ = median over clusters b of δ_b.

---

## 8. Kill test (pre-specified; ≈ 8 core-hours, ≈ 3 h wall on 4 cores)

Scene E1, 32 px, θ = (r, μ). Splits: D_tr 6000 (π), D_des 500 (uniform), D_cal 3000 (uniform), D_cal-π 3000 (π, for the
-π variants), D_te 1500 each for P0, P1, P3. |S| = 1024, K_b = 6. Two training seeds (0, 1) for ISR and every learned
baseline (B2: one ensemble per seed). α = 0.1. Strata C1, C0 as in §7. A cell (method × prior × stratum) enters a
criterion only if n ≥ 300; otherwise the criterion is evaluated on the pooled P0 ∪ P3 set for that stratum and this is
logged. "Both seeds" means the condition holds for each ISR seed separately.

### 8.1 Step 0: scene gate (not a kill)

Data, R3, R2. Gate: C1 and C0 each 35–65% of contexts under π; median R3 width on C0 ≥ 0.2 Y_scale and on C1 ≤ 1 px;
median R2 width on C0 ≥ 0.2 Y_scale. Expected from the Monte-Carlo: 50/50, 0.50 Y_scale, 0 px, 0.40 Y_scale. If the gate
fails, a code bug is presumed (the geometry is frozen); fix and rerun.

### 8.2 Step 1: controls (through the same evaluation script)

- **PC (positive control, sim-ISR R2-U):** Wilson LB ≥ 0.85 in the four cells {C1, C0} × {P0, P1}; Δ_R2 ≥ 0.2 Y_scale.
- **NC1 (shuffled anchor):** ISR-U with each calibration episode's anchor replaced by the anchor of a random other
  calibration episode (same permutation for score and residual). Must fail the separation: Δ_NC1 < 0.5 Δ_R2.
- **NC2 (argmin only):** ISR-U with I(C) = {argmin_j L(j; C)} and the real δ. Must fail coverage on C0: Wilson UB < 0.85
  under P0.

If any control misbehaves: "pipeline bug", no kill; fix and rerun the controls. K2 and K3 apply only after all three
controls behave as specified.

### 8.3 Step 2: model gate

δ̄ ≤ 0.10 Y_scale (≈ 1.8 px). If not: inconclusive (not a kill). One allowed fix: 48 px or Stage-B steps × 2; rerun Step 2.

### 8.4 Step 3: criteria (ISR-U, both seeds)

- **P1 (validity):** Wilson LB ≥ 0.85 in the four cells {C1, C0} × {P0, P1}.
- **P2 (efficiency):** median X on C1 under P0 ≤ 0.30, and median Eff on C0 under P0 ≤ 1.5.
- **P3 (separation):** Δ_ISR ≥ 0.5 Δ_R2 under P0.
- **P4 (gap to π-calibrated methods):** ISR coverage on C0 under P1 ≥ max over the -π set
  {B2, B3-MCD, B3-het, B4a, B4b, B4d, B5b, B5d, B9, each -π, seed-averaged} + 0.10.
- **S (structure):** on C0 contexts with a 1-D Fisher null space, median principal angle ≤ 20° and median null-segment
  recovery ≥ 0.7, under P0.

Kill conditions (all evaluated mechanically by the script):
- **K1 (no gap):** some -π baseline (seed-averaged) has Wilson LB ≥ 0.80 on C0 × P1 and on C1 × P1 **and** median width
  ratio W(C1)/W(C0) ≤ 0.5 under P0. Meaning: training-prior calibration already works; stop G1.
- **K2 (no separation; controls passed):** Δ_ISR < 0.25 Δ_R2 for either seed.
- **K3 (no validity; controls and gate passed):** any of the four P1 cells has Wilson UB < 0.80 for either seed.
- **Inconclusive band:** no K fires, PASS (P1–P4) fails. One iteration with only: |S| = 2048, d_φ ∈ {2, 6}, Stage-B steps × 2,
  n_min = 60; rerun on fresh D_cal and D_te (new data seeds); same rules; if PASS still fails, kill.

### 8.5 Step 4: the flattened comparison and the claim (decided now; BL-1 item 5)

Flattened set 𝓤 = {B2-U, B3-U, B4a-U, B4b-U, B4d-U, B5b-U, B5d-U, B6-U, B6-O, B7, B9-U}. A method M ∈ 𝓤
*coverage-matches* if its seed-averaged Wilson LB ≥ 0.85 in all four P1 cells. ISR *wins efficiency* against M if, with
ρ = mean IS_ISR / mean IS_M on (C0, P0), (C0, P1) and (C1, P0), max ρ ≤ 1.05 and min ρ ≤ 0.85, for both ISR seeds.

| Outcome | Condition | Claim and action |
|---|---|---|
| **O-full** | PASS, no M ∈ 𝓤 coverage-matches | Full claim: validity under same-support shift that π-calibrated and flattened amortised methods lack, plus tightness and structure. Proceed to §9 unchanged. |
| **O-R1** | PASS, some M coverage-matches, ISR wins efficiency against every coverage-matching M, S passes | Reduced claim R1: "Support-flattened calibration restores validity for any predictor (we show and credit this); ISR adds identifiability-adaptive tightness, the identified set of physical parameters, probing, decisions and pixel envelopes." Proceed; F2U becomes reporting-only; F3/F4/V1/V2 headline. |
| **O-R2** | PASS, some M coverage-matches and ISR does not win efficiency against it, S passes | Reduced claim R2: "Coverage and width are matched by a flattened amortised method; ISR is the method that outputs which physical parameters the clip leaves undetermined, enabling model-based probing, pixel envelopes and IG hallucination detection." Proceed; F2/F2U/F3 reporting-only; F4, F8, V1, V2 primary; title without "valid"/"tight". |
| **O-kill-flat** | PASS, some M coverage-matches, ISR does not win efficiency, S fails | Kill ISR: nothing remains that a simpler method lacks. |
| (PASS, S fails, no coverage match) | — | Proceed with the full claim minus structure (F4 reporting-only). |

B6 coverage-matching is handled by this table (K4 of v1 removed).

### 8.6 Records

`results/kill_test.csv`: one row per (method, variant, seed, prior, stratum) with n, coverage, Wilson LB/UB, median width,
mean IS, Eff, X; controls and gate values in `results/kill_controls.csv`. The table of Steps 0–2 is committed before Step 3
is evaluated; the verdict (outcome row) is committed afterwards.

---

## 9. Full experiments: pre-specified criteria and claims

### 9.1 Setup

Environments E1-full (48 px, p = 3), E2, E3, E4 (all pre-registered). Per environment: D_tr 10000 (π), D_des 1000 and
D_cal 5000 (uniform), D_cal-π 5000, D_te 1500 for P0, P1, P3, **3000 for P2** (M-8), 500 for P_out; three training seeds
(data seeds fixed; test sets are shared across seeds, so seeds are not independent evidence). A criterion holds in an
environment if it holds on the pooled seeds and in ≥ 2 of 3 seeds. Cells with n < 150 are reported, not used. Wilson
95% bounds throughout. Step-0 gates (as §8.1, with the scene's strata) and controls PC/NC1/NC2 (as §8.2) precede each
environment; the model gate (§8.3) applies per environment.

### 9.2 Criteria

Primary:
- **F1 (validity, observable strata; guaranteed by Thm 1 under π_c).** For every prior P0–P3 and every observable flag
  value: Wilson LB ≥ 0.85. Allowance: per environment at most one cell with LB in [0.82, 0.85) if its point estimate is
  ≥ 0.87. The number of failing cells is reported.
- **F1b (certified strata; empirical, no theorem).** Same rule per certified stratum (identifying, weak,
  non-identifying).
- **F2 (gap to π-calibrated methods).** On non-identifying contexts under P1 or P2, the best -π baseline has coverage
  ≤ 0.80 in ≥ 3 of 4 environments, and ISR exceeds it by ≥ 0.10 there.
- **F2U (flattened comparison).** The §8.5 outcome table applied per environment, with "S" replaced by F4; the paper's
  claim level is the weakest outcome reached in ≥ 2 environments.
- **F3 (efficiency).** Median Eff on non-identifying contexts ≤ 1.5 and median X on identifying contexts ≤ 0.30, under P0
  **and** under P1 and P2 (S-14), in ≥ 3 of 4 environments (E4 against the approximate state-level R2).
- **F4 (structure).** Median principal angle ≤ 20° on 1-D null contexts (E2 type i, E3 type i, E4 type ii; E1-full has
  none), median 2-D null-area coverage ≥ 0.7 (E1-full no-contact, E2 type iii, E4 type i),
  Spearman(W_ISR, W_R2) ≥ 0.7; in ≥ 3 of 4 environments.
- **F5 (prior robustness).** Max − min ISR point coverage across P0–P3 ≤ 0.06 in every environment.
- **V1 (pixel envelope).** Envelope event rate Wilson LB ≥ 0.85 under every prior; median unidentified-pixel count on
  identifying contexts ≤ 0.5 × that on non-identifying contexts (P0); in ≥ 3 of 4 environments.
- **V2 (hallucination detector).** AUROC(IG) ≥ 0.80 for H(C) under P1, and ≥ AUROC of B2 spread + 0.05 and of B3 standard
  deviation + 0.05, in ≥ 3 of 4 environments.

Secondary (each supports one sentence):
- **F6 (B6).** ISR beats B6-U on non-identifying contexts under P1 by ≥ 0.05 coverage, or by ≥ 15% lower mean IS at
  equal or higher coverage, in ≥ 2 environments. (If B6-U coverage-matches, §8.5 governs the claim.)
- **F7 (completeness, A1).** A1 has mean IS ≥ 1.2 × ISR's on non-identifying contexts, or coverage ≥ 0.05 lower, in ≥ 2
  environments.
- **F8 (probing).** Mean probes ISR ≤ 0.75 × random and ≤ EIG oracle + 1; coverage after probing Wilson LB ≥ 0.85; in ≥ 2
  environments (300 test contexts per environment; policy-matched calibration on 1000 episodes).
- **F9 (decisions).** ISR FCR ≤ 0.13 under every prior; B2-π and B5b-π FCR > 0.20 under P1 in ≥ 2 environments.
- **F10 (visible parameter, E3).** Within certified strata, Spearman |ρ| ≤ 0.2 between L and W_ISR/W_R2 (S-16).
- **F11 (out of support).** Reported; pre-stated prediction: coverage fails on non-identifying contexts and the flag
  detects < 20% there, ≥ 80% on identifying contexts.
- **F12 (θ-conditional).** Under P3, worst per-θ-bin point coverage ≥ 0.80.
- **F13 (label-freeness, A9).** Reported: mean IS of ISR / A9.
- **V3, CoPhy.** As §6.5.

### 9.3 What we claim, by outcome

- F1, F2, F3, F4, F5, V1, V2 hold and F2U gives O-full: "ISR gives prediction sets and pixel envelopes whose coverage
  holds across same-support shifts of the physical prior, whose width tracks what the clip identifies along the Fisher
  null space, and whose identification gap detects where standard pixel world models hallucinate; π-calibrated and
  flattened amortised uncertainty methods do not do all of this."
- F2U gives O-R1 or O-R2: the claims of §8.5 for that outcome; title and abstract follow.
- F1 fails: report; if per-θ-bin coverage (F12) shows the failure concentrated in bins with large TV between test and
  calibration within cells, present Thm 1(iii) as the explanation; the paper is not submitted with a validity claim.
- F2 fails: the motivation "π-calibrated methods are confidently wrong" is dropped; the paper proceeds only under O-R1/R2
  logic if F3/F4/V1/V2 hold.
- F3 fails: no "tight" claim; efficiency is the main limitation.
- F4 fails: no structure claim.
- V1 or V2 fails: the corresponding vision claim is dropped and reported as negative.
- Secondary failures remove their sentence.

---

## 10. Compute budget (measured where stated) and schedule

**Measured (`bench/isr_timing.py`, `bench/isr_timing_results.txt`; torch 2.15 CPU, one thread unless stated).**

| Operation | 1 thread | 4 threads |
|---|---|---|
| Stage-A step, batch 64 frames, 32 px | 131 ms | 43 ms |
| Stage-A step, 48 px | 299 ms | 89 ms |
| Stage-B completeness step (16 episodes × 12 rollouts × 11 steps) | 28 ms | 20 ms |
| Keypoint replay of one context, |S| = 512 / 1024 / 2048 | 17 / 33 / 68 ms | 8 / 16 / 25 ms |
| Pixel replay of one context, |S| = 1024, 11 frames, 32 px (rejected design) | 10.2 s | 3.3 s |
| Same at 48 px (rejected) | 25.2 s | 8.1 s |
| Envelope decode, 64 members × 9 frames, 32 px | 0.53 s | 0.19 s |
| Rendering (numpy, 4× supersampling) | 0.49 ms/frame (32 px), 1.0 ms/frame (48 px) | — |
| State-level sim-ISR on a 96 × 96 grid, one context | ≈ 0.08 s | — |

**Kill test (one thread per process, ≤ 4 processes).**

| Item | Core-hours |
|---|---|
| Rendering ≈ 1.4M frames (incl. D_cal-π) | 0.2 |
| Stage A × 2 seeds (6000 steps) | 0.45 |
| Encoding all frames | 0.1 |
| Stage B: ISR × 2 (8k steps) | 0.15 |
| Baselines × 2 seeds (B1, B2 (5), B3, B5b/d heads, B6-U, B6-O, B9) ≈ 12 model-trainings per seed at ≈ 5 min | 2.0 |
| ISR inference: ≈ 10k contexts × 2 seeds × 33 ms, plus envelopes on 4500 contexts | 1.4 |
| R2 (two calibrations + tests, ≈ 13k contexts × 0.08 s), R3, R1, Fisher | 0.6 |
| Baseline calibration/inference, controls, evaluation | 0.5 |
| **Total** | **≈ 5.5 measured-basis; budget 8 with Python/data overheads** |

Wall time ≈ 2–3 h on 4 cores; the 8-hour target holds with a 3× margin.

**Full study (per environment, 3 seeds).** Rendering ≈ 3M frames (1 core-h; E4: ≈ 1.2M frames × 37 ms = 12 core-h);
Stage A 3 × 10k steps (2.5 core-h; E4 64 px RGB ≈ 5); Stage B ISR 3 × 20k (1); baselines 3 × 12 trainings (12); inference
ISR + envelopes (8); R1/R2/R3 (3; E4 at state level with MuJoCo rollouts ≈ 6); ablations A1–A9 on one seed (8); probing
and decisions (3). ≈ 40 core-h for E1-full, E2, E3 each, ≈ 60 for E4; V3 frozen features ≈ 20 (if feasible); CoPhy ≈ 10.
**Total ≈ 210–250 core-hours** (≈ 3–4 days at full load; three weeks with buffer).

**Schedule.** Dec 16: commit v2 with configs and the evaluation script (freeze); implement simulator, renderer, R2/R3,
Stage A/B. Dec 17: kill test (Steps 0–4); Dec 18: verdict committed. Dec 19 – Jan 3: E1-full and E3. Jan 4 – Jan 12: E2,
ablations, probing, decisions. Jan 13 – Jan 24: E4, V3 feasibility and run, CoPhy feasibility. Jan 25 – Feb 28: write-up,
proofs, reference verification, re-check of [21], [82], [100], [19], [68] against full texts (M-10). Draft by April 2027.

---

## 11. Risks and referee attacks

1. **"LF2I / criterion-function sets with a learned simulator plus Mondrian conformal."** Correct as a description; we
   say so (§4 positioning). R2 is that procedure with the true simulator, A9 is it with θ labels on our model, and the
   paper measures how close label-free ISR gets.
2. **"Just calibrate on flattened data / use range regression."** Both are baselines (𝓤) and the claim level is decided
   by §8.5 before any run.
3. **"Coverage only within latent cells."** Stated in Thm 1; marginal statement given; per-θ-bin coverage reported.
4. **"Multi-trial excitation-complete episodes are unrealistic."** Stated as the data assumption; CoPhy with M = 2 shows
   the degraded case; A1 and M ∈ {2, 4, 6} ablation on E1-full.
5. **"Toy scenes."** E4 rendered MuJoCo with texture and perspective is pre-registered; V1/V2 are pixel-level results;
   V3 tests a frozen foundation backbone if feasible.
6. **"Keypoint world model, not a pixel model."** It has a pixel encoder and decoder; the score is in keypoint space for
   compute reasons (measured 300×). Stated.
7. **Model misfit sets thresholds** (Remark 3): sets reflect model consistency, not only noise; efficiency vs R2 is
   measured.
8. **Support mismatch, p ≥ 4, appearance correlated with θ, identical-object identity in 2-D**: limitations with the
   experiments of v1 (P_out; A5; the appearance-correlation run on E1; collinear sorting).
9. **Scoop** (PhysiCalWorld, IMPLY): draft by April 2027.
10. **Probing validity** requires policy-matched calibration (stated).

---

## 12. Separation from the Machine Learning manuscript (`paper_ml/main.tex`)

| | ML manuscript | This paper |
|---|---|---|
| Identified object | symmetric part of a cross-action covariance kernel of a shared disturbance | per-episode physical parameters seen through pixels, and the readouts they imply |
| Data | one factual action per episode; second moments | multi-trial episodes of rendered frames; one context clip at test time |
| Model | linear random-coefficient model | nonlinear learned keypoint world model with contact |
| Output | minimax/regret linear predictors, risk intervals, SDP certificates | conformal identified sets, set-valued rollouts, pixel envelopes, probes, robust decisions |
| Results | kernel split, identified spectrahedron, minimax structure, plug-in guarantees | Prop. 1, Thm 1 (anchored Mondrian coverage; classical mechanism), Thm 2 (classical geometry), Remarks |

The ML manuscript is cited once, for the partial-identification viewpoint; nothing is reused.

---

## 13. Implementation specification (answers to the review's ambiguities 1–20, frozen)

1. **ID protocols (contain the query design, S-20).** E1: two slide trials (gap 1.0 m, v ~ U[0.5, 0.9]: no contact for
   every θ since v²/(2μ_min g) ≤ 0.83 m), two query-design trials (gap 0.05 m, v ~ U[1.2, 2.0]), two context-design
   trials. Halves A/B each get one of each. E2: two flights ending before the bounce, two bounce throws (query design), two
   context-design. E3: two free swings, two torque pulses (query design), two context-design. E4: two fast push-and-stop,
   two striker impacts (query design), two context-design. ISR and all baselines train on these same trials.
2. **Actions.** E1/E2: the kick/throw is applied at t = 0 and is visible in (o_0, o_1); the rollout starts at z_1, so f
   receives a_t = 0 for t ≥ 1; the per-trial action (velocity / 2 m/s) is an input to q and q_ctx. E3: torque u_t / 3 N·m at
   every step. E4: kinematic pusher velocity (m/s) per step, 0 for striker trials after launch; striker launch speed / 2 as
   a trial input to q.
3. **Time indices.** Frames o_0..o_{T−1}; z_1 from (o_0, o_1); predictions for t = 2..T−1; E1 readout at query frame 8
   (7 rollout steps); E2 frame 20; E3 and E4 frame 15.
4. **Keypoints.** Temperature learned (init 1); heatmap width exp(learned), init 1.5 px; background learned, init 0.
   Identity: E1 sorted by x; E2 single; E3 pivot = keypoint nearer the fixed pivot pixel; E4 fixed channels (striker red,
   box textured; channel identity learned). Keypoints in pixel units.
5. **Standardisation of φ.** Per coordinate, mean and sd of φ\* over D_tr (before trimming); used for trimming, FPS,
   k-means and anchors.
6. **FPS / k-means.** FPS starts at the point nearest the mean, Euclidean in standardised φ; trimming: drop points whose
   10th-NN distance exceeds the 99th percentile; k-means++ initialisation, 10 restarts, seed 0, best inertia.
7. **Flags and t(C).** E1 flag: B moved ≥ 0.5 px (E1 readout functional at each frame vs frame 0). E2: the vertical
   centroid (row) reaches a local maximum followed by ≥ 2 frames of decrease of ≥ 0.5 px/frame. E3: torque ≠ 0 in the trial
   and bob centroid moved ≥ 0.5 px. E4: box-mask centroid moved ≥ 0.5 px. m(C) = 2 iff log|{j : s ≤ c_0}| is strictly
   greater than the D_des median for the same flag (the count includes the argmin, so ≥ 1).
8. **Cell merging.** Expected count of a cell = its D_des count × |D_cal|/|D_des| (same prior). Loop: while some cell
   has expected count < n_min, take the smallest (ties: lowest (b, flag, m) index); if its m-sibling with the same
   (b, flag) exists, merge the two m-levels; otherwise merge its cluster b with the nearest remaining cluster centroid
   (Euclidean, standardised φ) for that flag only. Never merge across flags. δ_b clusters follow cluster merges made for
   flag 0 and flag 1 jointly (a cluster merge for δ happens if made for either flag).
9. **Readout functionals.** E1 (`bench/e1_render.py::readout_B`, tested): profile p = mean of the two rows straddling
   the track centre, values ≤ 0.15 set to 0; c_hi = right-most column with p > 0.5; k = c_hi − ⌈R_px⌉ + 1;
   x_B = k + Σ_{x≥k} p(x) − R_px + 0.13 (bias correction measured at 32 px; 0.10 at 48 px). E2: intensity-weighted
   centroid row of pixels > 0.15 in the largest connected component (> 0.5). E3: bob angle = atan2 of the bob centroid
   (component farther from the pivot pixel) relative to the pivot pixel. E4: x-centroid of pixels within a fixed RGB
   distance of the box texture colours, largest component. Only scalar readouts enter criteria.
10. **σ_k².** One scalar from D_des (anchor replays), frozen; not a per-pixel map.
11. **Baseline heads.** Inputs (d, z^q_1/H); MLP 2 × 128 (or 256); pinball loss for quantiles; heteroscedastic head:
   Gaussian NLL with log-variance output; dropout after every hidden layer of q_ctx head and f (B3); tuning grid:
   learning rate {1e-3, 3e-4} × hidden {128, 256}; selection by own loss on D_des.
12. **R2 and R3.** As §5.1. R2's prediction set includes its own δ_b (grid discretisation and functional bias). R3 tolerance
   0.05 px, grids and line search as §5.1.
13. **Y_scale.** 1st–99th percentile of y under P3 with the query design, computed on D_des-sized fresh draws in step 0
   (E1 32 px: 17.7 px; 48 px: 26.6 px from the Monte-Carlo).
14. **Probe policy for calibration.** The trained ISR model (same seed) chooses b\* for each calibration episode's context;
   the simulator renders the probe trial; augmented flag = OR; m cut points re-fitted on D_des augmented contexts; τ^aug per
   cell; probe-trial thresholds τ^pr calibrated on D_cal with one uniformly random probe per episode. Probe candidates:
   E1, 16 = kicks {0.6, 0.9, 1.2, 1.5, 1.8, 2.0, 2.2, 2.4} m/s × gaps {0.05, 0.40} m, all scored; E2–E4, 8 actions on a
   uniform grid of the query design range.
15. **EIG and decisions.** §7.8–7.9. |A_q| = 8. Abstention counts as not successful and not false-confident.
16. **Fisher.** §7.4: state-level keypoint map, central differences, step 1e-3 in unit coordinates, σ_c measured; no
   quantisation.
17. **Teacher forcing.** For every Stage-B method: during the first 20% of steps, each rollout step uses the observed
   state with probability decaying linearly from 1 to 0; open loop afterwards.
18. **Kill-test strata.** C1 = collision with ≥ 3 post-collision frames; C0 = no contact (stop or still moving); late
   collisions excluded from criteria.
19. **Context trials.** Each calibration and test episode has exactly one context trial from the context design (never an
   ID trial) and one query trial; the J_c = 4 design of v1 is removed with ω̂.
20. **Parallelism.** At most 4 single-threaded processes at once, as a job queue; Stage-A runs may use 4 threads when
   nothing else runs.

Other frozen values: Adam 1e-3 with cosine decay, gradient clip 1.0, λ_ag = 0.1, λ_var = 0.1; Stage A 6000/10000 steps;
Stage B 8000 (kill) / 20000 (full) steps; seeds 0, 1 (kill), 0, 1, 2 (full); data seeds per split in the config. Results
as CSV with config hash in `paper_ijcv/results/`; figures only from those files; pass/fail is the output of the frozen
evaluation script.
