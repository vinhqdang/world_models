# Research gaps and candidate contributions (IJCV special issue "Physics-Inspired Visual AI")

Date: 2026-12-15. Builds on `LITREVIEW.md` (numbers in brackets, e.g. [21], refer to its rows).

## Constraints used for ranking

- Compute: 4 CPU cores, 15 GB RAM, no local GPU; Colab GPU possible but not guaranteed. Kill tests must run on CPU
  in a day with 32x32 to 64x64 frames, procedurally rendered in numpy from a 2D simulator, or from MuJoCo state.
  MuJoCo offscreen rendering is not needed for any gap below.
- No substantial overlap with the Machine Learning manuscript (`paper_ml/main.tex`, `internal/THEORY_v2.md`).
  That paper is about which part of the cross-action covariance of a shared hidden disturbance the factual
  second moments identify (linear loading, state level, one action per episode), and about minimax rules for
  transport. A vision paper may share the word "identification" but not its object, estimator or theorems.
- The call asks for (i) explicit physical assumptions, (ii) a measure of physical validity, (iii) limitations,
  (iv) a substantive CV advance. Pure benchmarks are crowded (seven in 2026 alone, see the synthesis in
  `LITREVIEW.md`) and assemblies are desk-rejected, so each gap must carry one new algorithmic idea that the
  experiments then test.

## Ranking (summary)

| rank | gap | novelty | call fit | CPU feasibility | overlap risk | scoop risk |
|---|---|---|---|---|---|---|
| 1 | G1 Identified-set world models: physics the clip cannot reveal | high | uncertainty, hallucination, world models, controllable physics | high | low-moderate (must be argued) | moderate (PhysiCalWorld, IMPLY are one step away) |
| 2 | G2 Similarity-equivariant world models (Froude / Buckingham pi gauge) | high | physics-grounded models, metrics | high | none | low-moderate |
| 3 | G3 Physically irreducible spread: calibrating generative world models to chaos | moderate | uncertainty, metrics | high | none | moderate |
| 4 | G4 Exposure-integrated world models: motion blur as a dynamical measurement | moderate | sensors, generation | high (synthetic); real test needs GPU | none | moderate |
| 5 | G5 What a factual clip identifies about counterfactual clips | moderate | counterfactual evaluation | high | **high** | high |

Recommendation: **G1**, with G2 kept as a fallback (it has no overlap and very low cost), and G3's oracle reused as
the aleatoric reference inside G1's evaluation.

---

## G1 (rank 1, recommended). Identified-set world models: representing the physics that the context clip cannot reveal

### Precise gap
Action-conditioned world models now infer hidden physical parameters in context. PhysiCalWorld [21] encodes an
interaction clip into a point "physics descriptor"; IMPLY [82] scores rollout sets by the mass and friction they
imply; Physion++ [67] and PokeWorld [69] test whether latents carry mass, friction or drag. All treat inference as
point estimation. Whether a parameter can be inferred at all depends on the clip. The mass ratio is unidentified
until two objects collide. Friction is unidentified until something slides. Restitution is unidentified at a frame
rate below the contact time. Velocity is unidentified from one blurred frame unless the exposure model is known.
When the clip does not identify a parameter, a point descriptor trained by prediction loss returns the conditional
training mean (PhysiCalWorld's abstract notes the regression toward an empirical prior). Calibrated uncertainty
methods (C3 [80], ensembles [74-76], Jazbec et al. [79]) then report low uncertainty, because every model
component falls back on the same prior. The result is a **confident hallucination under a shift of the parameter
distribution** (heavier objects, a slipperier floor), exactly for queries that depend on the unidentified direction.

**Nobody produces world-model predictions whose spread equals what the observed pixels leave undetermined about
the physics, with coverage that survives a change of the physical-parameter prior.** Identifiability theory for
pixels exists only for linear second-order ODEs without actions or contact [68]; Hansen et al. [81] locate
hallucination in low state-action coverage, which is a different cause (their remedy, more data, does not help
when the context itself is uninformative).

### Why it matters for the call
It is a hallucination diagnostic with a physical cause ("this prediction depends on a friction coefficient the
clip never excited"). It makes physical assumptions explicit, because the admissible parameter ranges and the
excitation events are stated. It is evaluated under controllable physical conditions with known ground truth. It
also gives embodied agents a reason to act: probe actions that resolve the unidentified directions.

### New algorithm: Identified-Set Rollouts (ISR)
Four parts. The novelty is in (a) and (c), which do not exist in any form for pixel world models. (b) and (d) are
adaptations that (a) and (c) make possible.

**(a) Excitation-complete descriptor space (training).** A world model with encoder `E`, descriptor encoder `q`,
latent dynamics `f(s, a, phi)` and decoder `D`. Each training episode consists of several windows with different
excitations (free slide, collision, bounce). The descriptor is computed from the *full* episode, `phi* = q(all
windows)`. The model is trained so that `phi*` reproduces *every* window (completeness), and so that the descriptor
of any subset of windows predicts the windows it excites. Without labels, this makes the descriptor space span every
parameter that *some* clip can reveal. **Proposition to prove (simple but central):** a descriptor trained only from
the context window (the PhysiCalWorld recipe) is a function of the context and has, at best, the conditional mean
in the unidentified directions. Its range then has no coordinates along those directions, so no post-hoc
uncertainty method can recover the set from it. Completeness training is necessary, not a convenience.

**(b) Support library.** The full-episode descriptors of the training set, `S = {phi*_i}`, with local
interpolation, approximate the *support* of the parameter distribution, not its density. Only the support enters
the method below. This is what makes it robust to a change of prior.

**(c) Identified set and parameter-conditional calibration (test time).** Given a test context `C` (frames plus
actions), the identified set is `I(C) = {phi in S : L_ctx(phi; C) <= tau(phi)}`. Here `L_ctx` is the world model's
own replay loss of the context from its first frame under `phi`. The threshold `tau(phi)` is calibrated on held-out
episodes, separately in bins of descriptor space (Mondrian conformal on `phi*` clusters). The score is the replay
loss of an episode's own `phi*` on a random sub-window. **Theorem to prove:** if the world model is correct at
`phi*` and the scores are exchangeable within each bin, then `P(phi*_true in I(C) | bin) >= 1 - alpha` for every
bin. Coverage of the prediction set therefore holds for *every* test prior supported on the training support
(prior-robust coverage). The misspecification of `f, D` enters as an additive conformal residual on rollouts. The
prediction set for a query action sequence `a'` is `P(C, a') = {rollout(s0, a', phi) : phi in I(C)}`. It is
reported as intervals of physical readouts (object positions, contact times) and as a pixel envelope.

**(d) Query-directed probing.** Among candidate probe actions `b`, take the pair `(phi_1, phi_2)` in `I(C)` whose
query outcomes differ most, imagine the probe under both, and choose the `b` whose imagined observations differ
most (a discriminating experiment in the model's own pixel space). No posterior is needed. The set shrinks along
exactly the directions that matter for the query.

Diagnostic output: the per-query "identification gap" (width of `P(C, a')` divided by its width when `phi*_true`
is known), decomposed by physical readout. This is the hallucination-risk score.

### Physical assumptions (to state in the paper)
1. Per-episode constant physical parameters `theta` (mass ratios, Coulomb friction, restitution; later damping) in
   stated admissible ranges, and the training support covers the test support. Only the *weights* of the prior may
   shift. A test outside the support is reported as a limitation, with an experiment showing the failure.
2. Dynamics deterministic given state, `theta` and actions, up to small process noise (rigid bodies, planar
   motion, gravity or a table plane, impulsive contact).
3. Appearance independent of `theta` (visually identical objects, as in PokeWorld [69]). A second test makes
   appearance correlate with `theta` in training only, to show what breaks.
4. Fixed camera, known frame rate, no motion blur in the base experiments. Blur and low frame rate appear as
   additional sources of non-identification in an ablation, which links to G4.

### How physical validity is measured
- **Coverage** of the true future physical readouts (from the simulator) and of pixel futures, at nominal level
  `1 - alpha`. It is reported under the training prior and under two shifted priors, and is stratified by
  *analytic identifiability* of the context. For each context we compute from the simulator whether it contains a
  collision, a slide or a bounce, together with the finite-difference Fisher information of the rendered context
  with respect to `theta`.
- **Efficiency**: set width against the oracle identified set, obtained by rejection sampling with the true
  simulator and renderer over the admissible range.
- **Structure**: principal angles between the directions spanned by `I(C)` and the null space of the true Fisher
  information. Descriptors are mapped to `theta` by a linear probe that is fitted for evaluation only.
- **Probing**: number of probes needed to reach a target width, against random probes and against posterior
  information-gain probes.
- Baselines: PhysiCalWorld-style point descriptor; 5-member ensemble; conditional generative model (sample
  quantiles); C3-style proper-scoring calibrated head; IMPLY used as a set score where applicable.

### Closest prior work and the delta
- PhysiCalWorld [21]: in-context point descriptor, trained the same way. Delta: completeness training, set-valued
  descriptor, prior-robust coverage, probing.
- IMPLY [82]: anchored consistency score that needs simulator inversion and is used for evaluation and selection.
  Delta: the world model represents the unidentified directions itself, with no simulator at test time.
- C3 [80] and ensembles [74-76]: uncertainty calibrated to the training prior. Delta: coverage conditional on the
  physics, so it holds for any reweighting of the prior; the uncertainty names the physical cause.
- Physics from Video [68]: identifiability conditions for linear ODEs. Delta: a learned, nonlinear,
  contact-rich, action-conditioned case, where identifiability is handled as a set at test time.
- Galileo [59], Kandukuri et al. IJCV [64], gradSim [47], PAC-NeRF [46]: point identification through
  differentiable or MCMC physics. Delta: sets, prior robustness, and no hand-built simulator at test time.
- Our ML manuscript: there the identified object is a cross-action covariance of a shared disturbance; the data are
  one factual action per episode; the model is linear-Gaussian; and the output is a minimax transport rule. Here the
  identified object is a per-episode physical parameter seen through pixels; the data are context clips with
  observed probes; the model is a nonlinear learned world model; and the output is a prediction set plus a probe.
  The ML paper is cited once, as the source of the partial-identification viewpoint. None of its theorems is
  reused.

### Feasibility on our compute
High. A numpy 2D simulator of two to three pucks on a table (impulse actions, Coulomb friction, restitution, mass
ratio) is rendered as 48x48 or 64x64 grayscale discs (visually identical) at about 1 ms per frame. About 10k
episodes of 3 windows x 12 frames hold about 1.4 GB as uint8 at 64x64, or are rendered on the fly. The world model
uses keypoint or slot state from a small CNN, with MLP dynamics and a spatial-transformer decoder, roughly 1M
parameters, so CPU training takes 1-3 h. A MuJoCo variant (state from MuJoCo, image rendered in numpy) adds 3D
contact for the second experiment. Colab is only needed for an optional transfer experiment: frozen V-JEPA 2 or
LeWM features [15, 16] with the ISR head on Physion++ [67], whose inference period is identifying or not.

### Risks
1. Reviewers may read it as "ABC with a learned simulator plus Mondrian conformal". Mitigation: lead with the
   completeness proposition (an in-context descriptor *cannot* represent the set) and the prior-robust coverage
   theorem, and show that both baselines built from those known parts fail without completeness training.
2. The support library may need interpolation in high-dimensional `phi`. Keep 2-4 physical parameters, and
   report scaling with the descriptor dimension as a limitation.
3. Sets may be wide when the world model is weak. Report width relative to the oracle, not only coverage.
4. Scoop risk: PhysiCalWorld or IMPLY authors could add sets. Write the first version early (target: draft by
   April 2027).
5. Transfer to real video is limited at our compute. The paper should claim controllable-physics results plus a
   frozen-feature transfer, not real-world scale.

### Kill test (one day, CPU)
Two pucks, puck A pushed toward B. `theta = (m_B/m_A, mu)`. Training prior: 90% of episodes near `(1, 0.3)`, 10%
spread over the support `[0.25, 4] x [0.05, 0.8]`. Contexts are of two types: (i) A slides and hits B, so both
parameters are identified; (ii) A slides and stops before B, so `mu` is identified and the mass ratio is not. The
query is a stronger push that produces a collision, and the readout is B's displacement.
1. *Morning (gap check, about 3 h):* train a point-descriptor model and a 5-ensemble on 32x32 frames. Under a
   test prior concentrated at `m_B/m_A in {0.25, 4}`, measure the 90% interval coverage of B's displacement on
   type (ii) contexts. **If baseline coverage on (ii) is already >= 0.8, the gap is not real at this scale:
   kill.**
2. *Afternoon (method check, about 4 h):* add completeness training and the support library with calibrated
   thresholds (ISR-lite, without probing). **Pass if** ISR coverage is >= 0.85 on both context types under both
   priors, and if the set width on type (i) contexts is <= 1.5x the oracle width (otherwise the sets carry no
   information). **Kill if** the learned sets do not separate the two context types: the median width ratio
   (ii)/(i) should exceed 2.
3. Log everything in a pre-registered table before running step 2.

---

## G2 (rank 2). Similarity-equivariant world models: Froude / Buckingham-pi gauge for pixels, time base and actions

### Precise gap
Monocular video confounds metric scale, frame rate and gravity. 2512.02016 [32] shows sub-Earth effective gravity
in generators and removes the confound with a two-object timing ratio. 2610.05135 [33] shows that apparent gravity
depends on clip length. Bieler et al. [71] and GraviCap [72] use gravity as a ruler. Buckingham-pi learning exists
for tabular data and PDE surrogates [106, 107]. Certified World Models [85] and SymRegFlow [108] use
state-level or camera symmetries. **No world model is built to be equivariant to the physical similarity group,**
under which a gravity-driven rigid scene scaled by `lambda` in length and `sqrt(lambda)` in time, with actions
rescaled as velocity changes by `sqrt(lambda)`, is again a valid scene. **No physics metric uses that orbit to
test a world model without a simulator or metric calibration.**

### Why it matters for the call
It is a physics-grounded inductive bias with an explicit physical assumption (no other dimensional scale). It
yields a label-free physics-consistency metric, and it extrapolates by construction to unseen scales and frame
rates, which is the "controllable physical conditions" axis of the call.

### New algorithm: pi-gauge world model (pi-WM) and similarity-orbit defect (SOD)
1. **Gauge estimation inside the model.** From the context frames, a gauge head estimates the pixel length unit
   `L*` and sets `T* = sqrt(L*/g)` with the known frame interval. Gravity acts as the ruler, so `g` in pixels per
   frame squared is estimated jointly. States, velocities and actions are normalised to dimensionless pi-variables.
   The dynamics are learned in pi-space, and the decoder maps back. The gauge is trained self-consistently: the
   pi-dynamics must be identical across clips that differ only by a similarity transformation. Training pairs are
   produced by rendering the same scene at several `(lambda, fps)`; at test time no pairs are needed.
2. **Similarity-orbit defect (SOD) for any world model**, including black boxes. Transform the context by
   `T_lambda` (spatial zoom by `lambda`, temporal resampling by `sqrt(lambda)`, with `lambda in {1/4, 4}` for
   integer strides, and actions times `sqrt(lambda)`). Roll the model out, map the prediction back, and compare
   with the untransformed rollout. A zero defect is necessary for physical correctness under the assumptions. The
   `lambda` that minimises the defect against a reference defines the model's implied gravity, as a check on
   2512.02016's numbers.
3. **Falsification built in.** Scenes with viscous drag or a fixed-size texture break similarity. pi-WM must then
   *raise* the defect, and that test shows whether the metric is too permissive.

### Physical assumptions
Newtonian rigid bodies under uniform gravity. Coulomb friction and restitution are dimensionless. No viscous drag,
surface tension or other dimensional constant, unless it enters as a known extra pi-group. Pinhole camera with
negligible perspective change over the motion (an orthographic approximation, checked). Known frame interval.

### Measuring physical validity
SOD correlated with the true trajectory error across many models (Spearman). Extrapolation error at unseen
`(lambda, fps)`. Recovered `g` and scale against the truth. The falsification scenes.

### Closest prior and delta
[32] is a unit-free test for one law with fixed objects; the delta is a general group, a model architecture and a
metric for action-conditioned models. [106, 107] are pi for PDE/tabular data; the delta is pixels, a time base and
actions, with the gauge inferred from video. [85] covers state symmetries of one system; the delta is a symmetry
of the *family of physical systems*.

### Feasibility
Very high (projectiles, bouncing balls and inclined planes rendered at 64x64, small conv predictor, CPU).

### Risks
Reviewers may say it is "zoom and frame-rate augmentation". The answer is that augmentation cannot extrapolate
beyond rendered scales, whereas the gauge can. That has to be shown. The idea is narrow, since it covers only
gravity-dominated scenes; the falsification and the extra-pi-group extension mitigate this. Pixel discretisation
limits `lambda` to about [1/4, 4] at 64 px.

### Kill test (one day)
Train a conv predictor at `lambda = 1`, 30 fps. Render tests at `lambda in {1/4, 4}`. (a) **Kill** if the baseline
error does not grow by at least 2x at `lambda != 1`, because then there is no gap. (b) **Kill** if the gauge
estimate from 8 context frames has more than 20% scale error at 64 px. (c) **Kill** the metric claim if, over 10
models of varying quality, SOD has Spearman below 0.6 against the true error.

---

## G3 (rank 3). Physically irreducible spread: calibrating generative world models to chaos

### Precise gap
Generative world models are scored against one ground-truth future (Physics-IQ [28], PhysQ2QBench [34]) or for
plausibility. For contact-rich or chaotic events (multi-collision, Galton board, tumbling), the correct
prediction *given finite-resolution pixels* is a distribution. Its spread is fixed by physics: the posterior over
states consistent with the context pixels, pushed through the dynamics, which grows with the finite-time Lyapunov
exponent. **No metric or method targets this irreducible spread.** C3 [80] calibrates to data. Certified World
Models [85] give Lyapunov horizons for state-level equivariant models, with no pixel-level dispersion target.

### New algorithm
Pixel-posterior propagation (P3): an exact oracle in procedural scenes (ABC/MCMC over states consistent with the
rendered context, then simulate), together with a simulator-free estimator for deployed models. The estimator
propagates the pixel-quantisation state covariance through the world model's own Jacobian, using tangent-space
products, and uses that to set a *horizon-dependent sampling temperature*, so the sample spread tracks the
physical spread. Metric: dispersion calibration (CRPS and energy-score decomposition into bias and spread error)
against P3.

### Assumptions
Deterministic physics, so all spread comes from the initial state, with known rendering and pixel quantisation.

### Validity
Spread ratio against the oracle over the horizon; detection of "hallucinated certainty" (under-dispersion) and
"hallucinated chaos" (over-dispersion).

### Closest / delta
[80, 85, 79]. The delta is a physically defined dispersion target and a Jacobian-based temperature schedule.

### Feasibility
High on CPU.

### Risks
The novelty may be seen as evaluation plus a heuristic schedule. A large Jacobian for big generators needs a GPU.

### Kill test
On a 3-ball billiard at 48 px, compare the spread of a small stochastic predictor with P3 over 30 steps. **Kill**
if the predictor's spread already matches within 20% at all horizons, or if the Jacobian estimate is off from P3 by
more than 2x.

---

## G4 (rank 4). Exposure-integrated world models: motion blur as a dynamical measurement

### Precise gap
Frames are exposure integrals of the trajectory. Motion-from-Blur [101], blur2vid [102], PickMoment [103] and
Blur2seq [104] use the integral for restoration or motion estimation. GVP-WM [105] treats blur as corruption.
**No world model renders frames as exposure integrals of its own dynamics, and no metric tests whether generated
blur agrees with the generated inter-frame motion.**

### New algorithm
A continuous-time latent dynamics model whose decoder integrates sharp renderings over `[t, t + tau_exp]` by
quadrature. Velocity, and from the blur asymmetry acceleration, become identifiable from one or two frames.
Blur-kinematics consistency (BKC): the ratio of blur extent to inter-frame displacement must equal the duty cycle
`tau_exp / dt` and stay constant across the clip. This check needs no ground truth.

### Assumptions
Linear sensor before tone mapping, global shutter (rolling-shutter extension), known or constant duty cycle,
brightness constancy, rigid motion within the exposure.

### Validity
BKC on real and generated video; velocity and `g` identification from k frames.

### Closest / delta
[101-105]. The delta is actions and dynamics plus a generator metric.

### Feasibility
Synthetic experiments run on CPU. Measuring BKC on real generators needs GPU sampling or released generated sets.

### Risks
"Blur integral" is classical in graphics, so the novelty may look thin. Tone-mapped generator outputs break
linearity. Generators may simply produce little blur, which would leave the metric uninformative.

### Kill test
Measure BKC on 50 clips from one open generator (Colab) or from released Physics-IQ outputs, if available. **Kill**
if BKC does not separate real from generated clips (AUROC < 0.7), or if blur is undetectable in more than half of
the clips.

---

## G5 (rank 5, not recommended). What a factual clip identifies about counterfactual clips under shared hidden physics

### Gap
Pixel counterfactual methods (CoPhy [92], Filtered-CoPhy [93], VideoPhysEdit [96], Fork-JEPA [18],
Balestriero et al. [17]) output point counterfactuals. Which part of the joint law of factual and counterfactual
videos is identified, when unobserved per-episode physics (friction texture, initial spin, wind) acts under both
actions, is open at the pixel level.

### Algorithm sketch
Transport of identified sets from G1 across actions, together with a pixel-space version of the symmetric/skew
decomposition.

### Why ranked last
The identification argument is the content of our Machine Learning manuscript (cross-kernel, symmetric part
identified). A pixel version would overlap substantially, and the vision contribution would reduce to an encoder in
front of the same theory. The area is also crowded (CRONOS [36], MultiEcho [37], PhyCoVE [97]). Use it at most as
a short extension section of G1 ("transport of the identified set to an untried action"), which cites the ML paper
and reuses none of its results.

---

## Recommendation

Pursue **G1, Identified-Set Rollouts**. It is the only candidate that (i) carries a mechanism that the 2026
literature visibly lacks, since PhysiCalWorld, IMPLY, C3 and Hansen et al. each stop one step short; (ii) answers
all three demands of the call directly: the assumptions are the admissible ranges and the excitation events,
physical validity is coverage stratified by analytic identifiability plus subspace alignment, and the limitation is
support mismatch; (iii) can be tested end to end on CPU with procedurally rendered scenes and exact ground truth;
and (iv) draws on the team's partial-identification expertise without reusing the ML manuscript's object or
theorems.

Run the kill test of G1 first (one day). If step 1 kills it, meaning the baselines are already calibrated on
non-identifying contexts under prior shift, switch to G2, whose kill test also takes one day. G3's oracle (P3)
should be built anyway, because it gives G1 its aleatoric reference.

Algorithm design for G1, the completeness proposition and the coverage theorem should be done with the planning
model before implementation, per the project's model-use rule.
