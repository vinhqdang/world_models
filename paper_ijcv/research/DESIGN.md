# Design: Identified-Set Rollouts (ISR) for action-conditioned pixel world models

Date: 2026-12-15. Status: specification for implementation. Sections 7 (kill test) and 8 (full-experiment criteria)
are frozen by the commit that adds this file; any later change to a threshold, split, prior or metric must be a
separate, dated commit made before the run it affects, with the reason recorded in `research/DEVIATIONS.md`.

Builds on `GAPS.md` (gap G1) and `LITREVIEW.md` (bracketed numbers such as [21] are rows there). Classical
references marked "(verify)" have not yet passed the verification protocol of `LITREVIEW.md` and must be checked
before they are cited.

Contents
1. Problem statement
2. What changed relative to GAPS.md (corrections)
3. The algorithm (architecture, completeness training, anchored identified set, prediction sets, probing, pseudocode)
4. Theory (statements, proofs or sketches, status: classical vs new)
5. Baselines and references
6. Environments
7. Metrics of physical validity
8. Kill test (pre-specified)
9. Full-experiment criteria (pre-specified) and what we claim for each outcome
10. Compute budget and schedule
11. Risks and referee attacks
12. Separation from the Machine Learning manuscript
13. Frozen hyperparameters and implementation notes

---

## 1. Problem statement (in vision terms)

**Data.** An *episode* is a set of objects with fixed hidden physical parameters $\theta\in\Theta\subset\mathbb R^p$
(mass ratio, Coulomb friction, restitution, damping, gravity) that are not visible in the image: all objects are
rendered identically whatever $\theta$ is. An episode contains several *trials*. A trial $w$ is a reset of the
scene to an initial state $x^w_0$ followed by an action sequence $a^w_{0:T-1}$ and the rendered grayscale frames
$o^w_{0:T}\in[0,1]^{H\times H}$, $H\in\{32,48,64\}$, with additive pixel noise. Within an episode $\theta$ is
constant; the initial states and actions change from trial to trial.

**Test-time task.** We are shown one *context* trial $C=(o^c_{0:T},a^c_{0:T-1})$ of a new episode, and a *query*:
the first frames $o^q_{0:1}$ of a new trial of the same episode and an action sequence $a^q$. We must predict the
query's future frames and a set of scalar *physical readouts* $y=g(o^q_{0:T_q})$ computed from frames by a fixed
pixel functional (for example the horizontal centroid of the right-most blob at frame 15). The readout functional is
applied identically to true and predicted frames, so no state or parameter labels are used anywhere in training,
calibration or prediction. Simulator labels ($\theta$, states, event flags) are used only for evaluation.

**Identifiability.** Write $h_C(\theta)$ for the noise-free rendered context produced by the true simulator from the
context's initial state and actions. The *noise-free identified set* is
$\Theta_I(C)=\{\theta\in\operatorname{supp}\pi:\ h_C(\theta)=h_C(\theta_{\rm true})\}$, and the *identified readout
set* is $Y_I(C,a^q)=\{y(\theta,a^q):\theta\in\Theta_I(C)\}$. Whether $\Theta_I(C)$ is a point depends on the clip:
if puck A stops before reaching puck B, the context is the same for every mass ratio, so $\Theta_I$ contains a whole
segment of mass ratios, and a query whose outcome depends on a collision has a wide $Y_I$.

**Goal.** Output a set $\widehat Y(C,a^q)$ (and a pixel envelope) such that
1. *validity*: $y_{\rm true}\in\widehat Y$ with probability at least $1-\alpha$, and this survives a change of the
   prior over $\theta$ that keeps its support (heavier objects, a more slippery floor);
2. *tightness*: $\widehat Y$ is close to $Y_I$ widened only by the model's own error, so it is narrow when the clip
   identifies the physics the query depends on and wide only along what the clip does not reveal;
3. *decisions*: query-time decisions (which push to make; whether to act or to probe first) that are safe under
   every $\theta$ consistent with the clip, and probe actions that shrink the set along the directions the query
   needs.

---

## 2. Corrections to GAPS.md (read first)

Three claims in `GAPS.md` G1 are false or too strong as written. The design below uses the corrected versions.

1. *"A descriptor computed from the context clip alone cannot represent the unidentified directions, so no post-hoc
   uncertainty method can recover the set from it."* False as an information statement: $Y_I(C,a^q)$ is itself a
   function of $C$ (for fixed simulator and support), so a context-only map *could* output it. What is true
   (Proposition 1 below): a context-only predictor trained with any proper scoring rule under the training prior
   $\pi$ represents the $\pi$-posterior predictive, and every set built from it (ensembles, heteroscedastic heads,
   MC dropout, conformal or CQR calibrated under $\pi$) misses part of $Y_I$ and therefore has arbitrarily low
   coverage under some prior with the same support. The obstruction is the *training target*, not the information
   in the clip. A context-only head with a support-level target (extreme-quantile "range" regression) escapes
   Proposition 1 in the population limit and is included as a strong baseline (B6).
2. *"Completeness training is necessary."* Not provable in general. What is provable (Lemma 4): if the anchor
   descriptor merges two parameter values that some query separates, every calibrated set is wide on *all* contexts
   in that region, including identifying ones. Completeness training is the means to avoid merging; whether a
   simpler multi-trial descriptor already avoids it is an ablation with a pre-specified outcome (A1, Section 9).
3. *"If the world model is correct at $\phi^*$ and scores are exchangeable within each bin then
   $P(\phi^*\in I(C)\mid\text{bin})\ge1-\alpha$, so coverage holds for every test prior on the training support."*
   The first half is classical Mondrian conformal; the second half is false in general, because a prior shift also
   reweights $\theta$ *inside* a bin. The correct statement (Theorem 1(iii)) loses an explicit term $\omega_k$, the
   within-cell variation of the score distribution across $\theta$, which is zero when the score is pivotal and which
   we estimate. Also, the true descriptor of a test episode is not in a finite library; we fix this with *anchored*
   scores (Section 3.3), which make finite-library coverage exact without any Lipschitz argument.

---

## 3. The algorithm: Identified-Set Rollouts (ISR)

ISR has four parts. (a) A pixel world model whose physics descriptor is trained from *several trials of the same
episode* to explain every trial, including trials it did not see (completeness). (b) A support library of
episode descriptors, thinned to cover the support rather than the density. (c) At test time, *inversion*: the set
of library descriptors under which the world model replays the context within a threshold calibrated per region of
descriptor space and per observable identifiability stratum, with anchored conformal scores. (d) Set-valued
rollouts and a minimax-width probe.

The encoder of the descriptor is **never applied to the test context**. The context enters only through the replay
test. This is the structural difference from in-context descriptor models (PhysiCalWorld [21]), VAEs and neural
processes, which amortise a posterior.

### 3.1 Architecture (about 0.15 to 0.25 M parameters; CPU)

Notation: $K$ objects (known per scene: E1 $K=2$, E2 $K=1$, E3 $K=2$ including the visible pivot).

- **Keypoint encoder $E$.** Conv(1→16, 3, stride 2), ReLU, Conv(16→32, 3, s2), ReLU, Conv(32→32, 3, s1), ReLU,
  Conv(32→K, 1), spatial soft-argmax (Finn et al. 2016, (verify)) → $K$ keypoints in $[-1,1]^2$. In E1 the two
  keypoints are sorted by $x$ (motion is collinear, so order is preserved). State
  $z_t=(k_t,\,k_t-k_{t-1})\in\mathbb R^{4K}$ from two consecutive frames.
- **Descriptor encoder $q$ (episode level).** Per trial: the sequence $(z_t,a_t)_{t<T}$ through two 1-D temporal
  convolutions (64 channels, kernel 3, ReLU) and mean pooling over time → $h_w\in\mathbb R^{64}$. Over a *set* of
  trials: mean of $h_w$ (permutation invariant), then MLP(64→64→$d_\phi$). $d_\phi=4$ for 2 parameters, $6$ for 3.
- **Dynamics $f$.** Interaction-network step (Battaglia et al. 2016, (verify)): per-object MLP on (own state, $a_t$,
  $\phi$) plus a sum of pairwise MLPs on (relative position, relative velocity, $\phi$); 2 hidden layers of 128;
  outputs a velocity change; positions integrate semi-implicitly. Open-loop rollout
  $\hat z_{t+1}=f(\hat z_t,a_t,\phi)$ from $\hat z_1=E(o_0,o_1)$.
- **Decoder $D$.** Gaussian heatmap per keypoint (learned width), concatenated with a learned static background
  image, then Conv(K+1→32,3), ReLU, Conv(32→32,3), ReLU, Conv(32→1,3), sigmoid.
- **Rollout loss of a trial under a descriptor:**
  $\ell(w;\phi)=\frac1{T-1}\sum_{t=2}^{T}\big\|D(\hat z_t)-o^w_t\big\|_2^2/(H^2)
  +\lambda_{kp}\frac1{T-1}\sum_t\|\hat k_t-E(o^w_{t-1},o^w_t)_{k}\|^2$,
  plus an autoencoding term $\|D(E(o_{t-1},o_t))-o_t\|^2$ that anchors the keypoints.

### 3.2 Completeness training (what it is and why it is not a VAE, ensemble or plain multi-window loss)

Each training episode has $M=6$ trials produced by an *identification protocol* that excites every parameter at
least twice (E1: two pushes that slide without reaching B, two that collide, two random; E2: two flights, two
bounces, two random; E3: two free swings, two torque pulses, two random). The protocol is a design over actions
and initial states, not over $\theta$, so it needs no labels. Split the trials into halves $A$ and $B$ that each
contain one trial of every excitation type. With $\phi_A=q(A)$, $\phi_B=q(B)$, $\phi_F=q(A\cup B)$:

$$
\mathcal L_{\rm comp}=\underbrace{\sum_{w\in B}\ell(w;\phi_A)+\sum_{w\in A}\ell(w;\phi_B)}_{\text{cross-half: explain trials not seen}}
+\underbrace{\sum_{w\in A\cup B}\ell(w;\phi_F)}_{\text{one descriptor explains all trials}}
+\lambda_{\rm ag}\frac{\|\phi_A-\phi_B\|^2}{\operatorname{tr}\widehat{\rm Cov}_{\rm batch}(\phi)+\epsilon}
+\lambda_{\rm var}\sum_{d}\max\big(0,1-\widehat{\rm sd}_{\rm batch}(\phi_d)\big).
$$

- The cross-half terms prevent $q$ from memorising trial-specific content (initial positions, noise): a descriptor
  that encoded trials of $A$ verbatim would not help predict trials of $B$. With $d_\phi$ small, the only
  information that transfers across trials of one episode is $\theta$.
- The full-episode term makes the anchor $\phi_F$ *realizable*: one descriptor explains every excitation type at
  once, which is what the inversion in 3.3 needs (Lemma 4 explains why).
- The agreement and variance terms are the VICReg-style pair (Bardes et al. 2022, (verify)) that prevents collapse.

Why this is not something else.
- *VAE / amortised posterior.* A VAE trains $q(\phi\mid C)$ toward the training-prior posterior (and its KL term
  toward a fixed prior), so its spread is a $\pi$-functional: Proposition 1 applies. ISR has no posterior anywhere.
- *Ensemble.* All members converge to the same $\pi$-posterior mean; their disagreement vanishes in the population
  limit while $Y_I$ does not (Proposition 1(a)).
- *Plain multi-window or neural-process loss* (Garnelo et al. 2018, (verify)): those condition on a context and
  predict targets, and at test time apply the encoder to the test context, which returns the posterior functional.
  The loss above is a multi-window loss too; we do not claim the loss is new by itself. What is specific is (i) the
  descriptor is only ever computed from excitation-complete trial sets, never from the test context, and (ii) it
  serves as a *support anchor for inversion*. The ablation A1 tests whether the extra terms matter.

### 3.3 Support library, anchored scores, and the identified set

**Data splits** (all by episode, all from the training prior $\pi$ unless stated):
$\mathcal D_{\rm tr}$ (fit $E,q,f,D$ and build the library), $\mathcal D_{\rm des}$ (design split: fixes cells,
strata cut points and hyperparameters; never used for thresholds), $\mathcal D_{\rm cal}$ (thresholds only),
$\mathcal D_{\rm te}^{(P)}$ (one test set per test prior $P$). Calibration and test episodes carry their
identification-protocol trials (6), $J_c=4$ context trials drawn from the context design, and one query trial per
context trial. Identification trials of test episodes are used only to define the anchor for evaluation; the
predictor never sees them.

**Library.** $\phi^*_i=q(\text{all identification trials of }i)$ for $i\in\mathcal D_{\rm tr}$. Thin by
farthest-point sampling in standardised $\phi$ to $|S|=1024$ (E1 kill test, E3) or $2048$ (E1-full and E2, with
three parameters). Thinning deliberately discards density: only the support matters below.

**Replay loss of a library member on a context.** $L(j;C)=\sum_{t=2}^{T}\|D(\hat z^{(j)}_t)-o^c_t\|^2/\hat\sigma^2$
with $\hat z^{(j)}$ the rollout of the context from $E(o^c_0,o^c_1)$ under actions $a^c$ and descriptor $\phi_j$,
and $\hat\sigma^2$ the pixel-noise variance (known in simulation; otherwise the median per-pixel residual of
known-descriptor replays on $\mathcal D_{\rm des}$).

**Score (primary: relative, likelihood-ratio type).** $s(j;C)=L(j;C)-\min_{j'\in S}L(j';C)$. Ablation: absolute
score $L(j;C)$, which is pivotal for an exact model but has far less power (Theorem 2).

**Cells.** $b(j)\in\{1..K_b\}$: k-means of the library descriptors ($K_b=6$ in the kill test, $8$ in full runs),
fitted on $S$. Observable identifiability stratum $t(C)\in\{1,2\}$ (kill test) or $\{1,2,3\}$ (full):
cut points of $\log|\{j:s(j;C)\le c_0\}|$, where $c_0$ and the cut points are the median score and the tertiles
(or median) of that quantity on $\mathcal D_{\rm des}$. A *cell* is $\kappa=(b,t)$. Cells whose expected calibration
count, estimated from $\mathcal D_{\rm des}$ and rescaled to $|\mathcal D_{\rm cal}|$, is below $n_{\min}=40$ are merged:
first across strata within a cluster, then with the nearest cluster centroid. Merges are fixed before any
calibration score is computed.

**Anchor of a calibration or test episode.** $j^*(i)=\arg\min_{j\in S}\|\phi^*_i-\phi_j\|$ (standardised), where
$\phi^*_i$ is computed from episode $i$'s own identification trials. The anchor is a library member, so its replay
score on the context is computable.

**Calibration.** For each calibration episode $i$ and each of its context trials $C_{i,c}$ (use one context trial per
episode for the guarantee; the others serve the $\omega$ diagnostic below):
- replay score $s_i=s(j^*(i);C_i)$, cell $\kappa_i=(b(j^*(i)),t(C_i))$;
- query residual $e_i=|y_i-\hat y(j^*(i);q_i)|$, where $\hat y(j;q)$ is the readout functional applied to the
  frames decoded from the query rollout under $\phi_j$ (vector readouts: max-normalised over components,
  scale fixed on $\mathcal D_{\rm des}$).

For each cell $k$ with $n_k$ calibration points and levels $\alpha_1=\alpha_2=\alpha/2$ ($\alpha=0.1$):
$$\tau_k=s_{(\lceil (n_k+1)(1-\alpha_1)\rceil)}\text{ among }\{s_i:\kappa_i=k\},\qquad
\delta_k=e_{(\lceil (n_k+1)(1-\alpha_2)\rceil)}\text{ among }\{e_i:\kappa_i=k\},$$
the usual split-conformal order statistics, $+\infty$ if the index exceeds $n_k$.

**Identified set (test).** $I(C)=\{j\in S:\ s(j;C)\le\tau_{(b(j),t(C))}\}$. If $I(C)=\varnothing$, return the full
readout range of the support and flag "context not reproducible" (out of support or model failure).

**Prediction set for query $(o^q_{0:1},a^q)$.**
$\widehat Y(C,a^q)=\bigcup_{j\in I(C)}\big[\hat y(j;q)-\delta_{(b(j),t(C))},\ \hat y(j;q)+\delta_{(b(j),t(C))}\big]$,
reported as its convex hull interval (the primary width) and as the union. Pixel envelope: per-pixel min and max of
the decoded query frames over $j\in I(C)$, with a frame-level radius $\delta^F_k$ calibrated in the same way from
$\|o^q-\hat o^q(j^*)\|_2$; reported, not used in pass/fail.

**Identification gap (hallucination-risk score).** $\mathrm{IG}(C,a^q)=\mathrm{width}\,\widehat Y/(2\delta_{\kappa})$:
the width relative to what ISR would report if the descriptor were known. $\mathrm{IG}\ge2$ flags "this prediction
depends on physics the clip did not reveal". For evaluation only, the direction of $I(C)$ is named by the true
$\theta_j$ of its members (Section 7).

**Diagnostic of within-cell heterogeneity.** Using the $J_c=4$ context trials per calibration episode, estimate each
episode's coverage $\hat c_i=\frac1{J_c}\sum_c 1[s(j^*(i);C_{i,c})\le\tau_{\kappa_{i,c}}]$; report
$\hat\omega_k=$ (90th − 10th percentile of $\hat c_i$ in cell $k$) minus its value under a binomial null
(permutation of context trials across episodes). This estimates the $\omega_k$ of Theorem 1(iii).

Variant ISR-rob (reported, not primary): choose $\tau_k$ as the smallest threshold such that the 10th percentile of
$\hat c_i$ in cell $k$ is at least $1-\alpha_1$. No finite-sample guarantee is claimed for it.

### 3.4 Probe selection (optional part d): minimax remaining width

Candidate probes $\mathcal B$ (finite: E1 8 push speeds × 2 start gaps; E2 8 throws; E3 8 torque pulses). For
$b\in\mathcal B$ and $j\in I(C)$ (thinned to at most 256 members by farthest-point sampling), imagine the probe
trial $\hat o^{b}(j)$ under $\phi_j$. Two members are *indistinguishable by $b$* if
$d_b(j,j')=\|\hat o^b(j)-\hat o^b(j')\|^2/\hat\sigma^2\le\tau_{\rm pr}$ (with $\tau_{\rm pr}$ the median of the
$\tau_k$). The worst-case remaining query width after probe $b$ is
$W(b)=\max_{j\in I(C)}\big[\max_{j'\in N_b(j)}\hat y(j';q)-\min_{j'\in N_b(j)}\hat y(j';q)\big]$, with
$N_b(j)=\{j'\in I(C): d_b(j,j')\le\tau_{\rm pr}\}$. Choose $b^*=\arg\min_b W(b)$. This is a minimax
(version-space) experiment-design rule in the model's own pixel space; it needs no posterior. Classical relatives:
query-by-committee (Seung et al. 1992, (verify)), model discrimination (Box and Hill 1967, (verify)).

After executing $b^*$, the context becomes $C\oplus(b^*,o^{b^*})$ and the set is recomputed with replay loss summed
over both trials. **Validity after probing requires that thresholds be calibrated on calibration episodes that ran
the same probe policy** (the probe is a function of $C$, so augmented contexts are not exchangeable with
unprobed ones). We do this in simulation: for each calibration episode, the policy chooses $b^*$ from the model and
the simulator renders the probe trial.

### 3.5 Robust decisions

For a finite set of query actions $\mathcal A_q$ and a target set $\mathcal G$ for the readout (E1: B ends in a
marked zone), ISR declares $a^q$ *safe* if $\widehat Y(C,a^q)\subseteq\mathcal G$, and returns the safe action with
the smallest cost; if none is safe it probes (if allowed) or abstains. Because the event $j^*\in I(C)$ does not
involve $a^q$, the parameter part of the guarantee holds simultaneously over $\mathcal A_q$; the residual part is
made simultaneous by calibrating $\delta_k$ on $\max_{a\in\mathcal A_q}|y_i(a)-\hat y(j^*(i);a)|$ (the simulator can
branch the query trial from the same initial state; this is a simulation convenience and is stated as such).

### 3.6 Pseudocode

```
TRAIN(D_tr):
  for step in 1..N_steps:
    sample batch of episodes; for each: split identification trials into halves A, B
    phi_A, phi_B, phi_F = q(A), q(B), q(A ∪ B)
    loss = sum_{w in B} ell(w; phi_A) + sum_{w in A} ell(w; phi_B) + sum_{w in A∪B} ell(w; phi_F)
           + lam_ag * agree(phi_A, phi_B) + lam_var * varfloor(phi) + lam_ae * autoenc
    Adam step
  return E, q, f, D

BUILD_LIBRARY(D_tr):
  Phi = [ q(ID trials of i) for i in D_tr ]
  S = farthest_point_sample(standardise(Phi), n=|S|)
  b = kmeans(S, K_b)                                   # cluster index per library member

DESIGN(D_des):                                         # fixed before calibration
  c0 = median over D_des of s(j*(i); C_i)
  cut points of log |{j : s(j;C) <= c0}|  -> t(C)
  cell merges from expected counts (n_min = 40)

CALIBRATE(D_cal, alpha1, alpha2):
  for each episode i:
    j* = argmin_j || q(ID trials of i) - phi_j ||
    C = first context trial of i;  k = (b(j*), t(C))
    s_i = L(j*; C) - min_j L(j; C);   e_i = | y_i - yhat(j*; query_i) |
  for each cell k: tau_k = conformal_quantile({s_i: k_i = k}, alpha1)
                   delta_k = conformal_quantile({e_i: k_i = k}, alpha2)

PREDICT(C, query):
  Lc = [ L(j; C) for j in S ]                          # batched rollouts + decoding
  s = Lc - min(Lc);  t = t(C)
  I = { j : s[j] <= tau[(b(j), t)] }
  if I empty: return SUPPORT_RANGE, flag
  intervals = [ yhat(j; query) ± delta[(b(j), t)] for j in I ]
  return hull(intervals), union(intervals), pixel_envelope(I), IG

PROBE(C, query, B):
  I = PREDICT(C, query).I  (thin to 256)
  for b in B:
    X = [ imagine(b; phi_j) for j in I ];  Dm = pairwise_sq_dist(X) / sigma2
    W[b] = max_j range{ yhat(j'; query) : Dm[j, j'] <= tau_pr }
  return argmin_b W[b]
```

Cost: one prediction rolls out and decodes $|S|\times T$ frames ($1024\times 12$ at 32 px ≈ 1 to 2 s on one core);
contexts are independent and run in parallel over 4 processes.

---

## 4. Theory

Standing assumptions (the paper's explicit physical assumptions):
- **A1 (episode-constant physics, fixed support).** $\theta$ is constant within an episode; the training prior $\pi$
  and every test prior $\pi'$ satisfy $\operatorname{supp}\pi'\subseteq\operatorname{supp}\pi=\Theta$ (compact).
- **A2 (pure prior shift).** Given $\theta$, the joint law of everything else (initial states, context and query
  design, actions, pixel noise, identification protocol) is the same in training, calibration and test. Only the
  law of $\theta$ changes.
- **A3 (deterministic rigid-body dynamics).** Dynamics are deterministic given state, $\theta$ and actions (planar
  rigid bodies, gravity, Coulomb friction, impulsive contact); pixel noise is i.i.d. Gaussian with variance
  $\sigma^2$.
- **A4 (appearance independent of $\theta$).** Rendering does not depend on $\theta$; fixed camera, known frame
  rate, no motion blur; known object count.
- **A5 (i.i.d. episodes).** Calibration episodes are i.i.d. from $\pi$; the test episode is drawn independently from
  $\pi'$; library, model, cells and strata are fixed before calibration.

Status labels: **[classical]** a known result restated; **[classical, new use]** known mechanism, our instantiation;
**[new, easy]** new statement with a short proof; **[new]**; **[sketch]** proof not yet written in full.

### Proposition 1 (prior dependence of amortised in-context uncertainty) [classical core; WM corollary new, easy]

*Setting.* Reparametrise $\theta=(u,v)$ and let $\mathcal E$ be a set of contexts (for example "A stops before B")
such that, for contexts in $\mathcal E$, the law of $C$ given $\theta$ depends only on $u$, $P(\mathcal E\mid\theta)$
depends only on $u$, and $u$ is a function of $C$ (exactly identified). Let the query readout be
$y=G(u,v,q)$ with no noise (A3), with $G(u,\cdot,q)$ continuous. Let $U(C,q)$ be any fixed set-valued predictor
(trained and calibrated under $\pi$, then frozen).

(a) *Collapse of ensembles.* If each ensemble member is a population minimiser of squared loss over a class that
contains $(C,q)\mapsto E_\pi[y\mid C,q]$, all members equal that function, so the member spread is zero on
$\mathcal E$, while $Y_I(C,q)=\{G(u,v,q):v\in\operatorname{supp}\pi(\cdot\mid u)\}$ has positive width whenever
$G$ depends on $v$. A heteroscedastic Gaussian head trained by negative log-likelihood converges to the
$\pi$-posterior predictive variance $\operatorname{Var}_\pi(y\mid C,q)$, a functional of $\pi(\cdot\mid u)$.

(b) *Same-support priors defeat any set that misses part of $Y_I$.* Fix $C_0\in\mathcal E$ with $u_0=u(C_0)$. Let
$V_{\rm out}(C_0)=\{v\in\operatorname{supp}\pi(\cdot\mid u_0):G(u_0,v,q)\notin U(C_0,q)\}$. If $V_{\rm out}(C_0)$
contains a nonempty relatively open subset $V_0$ of $\operatorname{supp}\pi(\cdot\mid u_0)$, then for every
$\varepsilon>0$ there is a prior $\pi'$ with $\operatorname{supp}\pi'=\operatorname{supp}\pi$ and the same marginal
of $u$ such that the conditional coverage at $C_0$ is
$P_{\pi'}(y\in U(C_0,q)\mid C=C_0)\le\varepsilon$.
Marginal version: if there is a measurable family $V_0(u)$ of relatively open sets with
$P_\pi\big(V_0(u)\subseteq V_{\rm out}(C)\mid C\in\mathcal E\big)\ge1-\gamma$, then a single $\pi'$ with the same
support gives $P_{\pi'}(y\in U\mid C\in\mathcal E)\le\varepsilon+\gamma$.

(c) *Which procedures satisfy the hypothesis.* An equal-tailed $(1-\alpha)$ credible interval of a posterior
predictive with continuous, strictly monotone $G(u,\cdot,q)$ leaves posterior mass $\alpha/2$ in each tail, hence
misses an open $v$-set; so do ensemble ranges in the limit of (a), heteroscedastic intervals, MC-dropout
quantiles, and split or Mondrian conformal intervals $[\hat y_\pi\pm\delta]$ whenever $2\delta$ is smaller than the
width of $Y_I$. Conversely, a fixed procedure whose conditional coverage on $\mathcal E$ is at least $1-\alpha$ for
*every* same-support prior must contain $Y_I(C,q)$ up to readout values attained only on sets of $v$ with empty
interior.

*Proof.* (a) The population squared-loss minimiser is the conditional mean, unique in $L^2(\pi)$. (b) On
$\mathcal E$ the posterior of $v$ given $C$ under any prior with the stated structure is the prior conditional
$\pi'(v\mid u)$, because the likelihood does not depend on $v$. Set
$\pi'(du,dv)=\pi_u(du)\,[(1-\varepsilon)\nu_{u}(dv)+\varepsilon\,\pi(dv\mid u)]$ with $\nu_{u_0}$ uniform on
$V_0$ (for the marginal version, on $V_0(u)$). Its support is that of $\pi$ (the $\varepsilon$ part keeps all of it,
and $V_0\subset\operatorname{supp}\pi(\cdot\mid u)$). The conditional coverage at $C_0$ is
$\pi'(V_{\rm in}(C_0)\mid u_0)\le\varepsilon$. The marginal version integrates the same bound over
$C\in\mathcal E$ and adds $\gamma$. (c) The converse is the contrapositive of (b). ∎

*What is classical.* That Bayesian credible sets in non-identified models are prior-dependent and need not cover
the identified set is known in econometrics: Poirier (1998), Gustafson (2015), Moon and Schorfheide (2012),
Imbens and Manski (2004) for the frequentist side (all (verify)). *What is new.* The statement for in-context
world-model descriptors and the list in (c), which covers every uncertainty method used for video world models in
[74-80]. Proposition 1 does **not** cover a context-only head whose target is the conditional *range* (extreme
quantiles): in the population limit its set contains $Y_I$. That is why B6 is a baseline, and why our claim
against it is empirical (data efficiency in sparse regions of the prior), not a theorem.

### Theorem 1 (coverage of anchored Mondrian identified sets) [classical, new use; part (iii) new, easy]

Let $\kappa_0=(b(j^*_0),t(C_0))$ be the test cell, $s_0=s(j^*_0;C_0)$ and $e_0=|y_0-\hat y(j^*_0;q_0)|$.

(i) *Training prior.* Under A5 with $\pi'=\pi$, for every cell $k$ with $P(\kappa_0=k)>0$:
$$P\big(j^*_0\in I(C_0)\mid\kappa_0=k\big)\ge1-\alpha_1,\qquad
P\big(y_0\in\widehat Y(C_0,q_0)\mid\kappa_0=k\big)\ge1-\alpha_1-\alpha_2 .$$
The probability is over the calibration set and the test episode jointly. It is **conditional on the cell**
(a region of descriptor space crossed with an observable stratum) and **marginal over $\theta$ within the cell, over
the context and query design, and over noise**. It is not conditional on $\theta$, on $C_0$, or on the
simulator-certified context type.

(ii) *Simultaneity.* The event $j^*_0\in I(C_0)$ does not depend on the query. If $\delta_k$ is calibrated on
$\max_{a\in\mathcal A_q}$ residuals, $P(y_0(a)\in\widehat Y(C_0,a)\ \forall a\in\mathcal A_q\mid\kappa_0=k)\ge1-\alpha_1-\alpha_2$.

(iii) *Prior shift with the same support.* Under A1, A2 and A5 with any test prior $\pi'$, define for
$\theta\in\Theta_k=\{\theta\in\Theta:P(\kappa=k\mid\theta)>0\}$ the within-cell score law
$G_{\theta,k}(t)=P(s\le t\mid\theta,\kappa=k)$ and residual law $R_{\theta,k}(t)=P(e\le t\mid\theta,\kappa=k)$
(defined by the fixed likelihood, not by a prior), and
$\omega^{s}_k=\sup_t\sup_{\theta,\theta'\in\Theta_k}|G_{\theta,k}(t)-G_{\theta',k}(t)|$, likewise $\omega^e_k$. Then
$$P_{\pi'}\big(j^*_0\in I(C_0)\mid\kappa_0=k\big)\ge1-\alpha_1-\omega^s_k,\qquad
P_{\pi'}\big(y_0\in\widehat Y\mid\kappa_0=k\big)\ge1-\alpha_1-\alpha_2-\omega^s_k-\omega^e_k .$$
In fact the bound holds conditionally on $\theta$: for every $\theta\in\Theta_k$,
$E_{\rm cal}[G_{\theta,k}(\tau_k)]\ge1-\alpha_1-\omega^s_k$. Two exact special cases: if
$\pi'(\cdot\mid\kappa=k)=\pi(\cdot\mid\kappa=k)$ (for example the density ratio $d\pi'/d\pi$ is constant on
$\Theta_k$), the bound is $1-\alpha_1$; if the score is pivotal within the cell ($G_{\theta,k}$ free of $\theta$),
$\omega^s_k=0$ for every $\pi'$.

(iv) *Training-conditional version.* With probability at least $1-\beta$ over the calibration set,
$P(j^*_0\in I(C_0)\mid\text{cal},\kappa_0=k)\ge1-\alpha_1-\sqrt{\log(1/\beta)/(2n_k)}$ (Vovk 2012, (verify)).

*Proof.* (i) Library, model and cells are fixed (A5), so $(s_i,e_i,\kappa_i)$, $i=0..n$, are i.i.d. under $\pi$.
Conditional on the cell labels and on $\kappa_0=k$, the scores in cell $k$ together with $s_0$ are i.i.d., hence
exchangeable; the rank argument of split conformal prediction gives
$P(s_0\le\tau_k\mid\kappa_0=k,n_k)\ge1-\alpha_1$, and averaging over $n_k$ keeps the bound. $s_0\le\tau_k$ is
exactly $j^*_0\in I(C_0)$ because $j^*_0$ is tested against its own cell's threshold (the same device as
class-conditional conformal classification, where each candidate label uses its own threshold). On
$\{j^*_0\in I\}\cap\{e_0\le\delta_k\}$, $y_0$ lies in the interval of $j^*_0$, so a union bound gives the second
claim. (ii) Same argument with the max residual. (iii) The thresholds are functions of calibration data drawn from
$\pi$, independent of the test episode. By A2, $P_{\pi'}(s_0\le\tau\mid\kappa_0=k,\tau)=\int G_{\theta,k}(\tau)\,
\pi'(d\theta\mid\kappa=k)$ with $\pi'(d\theta\mid k)\propto P(\kappa=k\mid\theta)\pi'(d\theta)$, a probability on
$\Theta_k$ (A1). The same expression with $\pi$ has expectation at least $1-\alpha_1$ by (i). For any two
probabilities $\mu,\nu$ on $\Theta_k$, $|\int G\,d\mu-\int G\,d\nu|\le\sup_{\theta,\theta'}|G_\theta-G_{\theta'}|$.
Take expectations over $\tau_k$. The pointwise-in-$\theta$ version takes $\mu=\delta_\theta$. (iv) DKW bound on the
empirical score distribution in cell $k$ (Vovk 2012). ∎

*What is classical.* Mondrian and class-conditional conformal prediction (Vovk, Gammerman and Shafer 2005;
Vovk 2012; Lei, Robins and Wasserman 2013, all (verify)); robustness of class-conditional conformal to label shift
(Podkopaev and Ramdas 2021, (verify)); criterion-function confidence sets for partially identified parameters
(Chernozhukov, Hong and Tamer 2007, (verify)); likelihood-free frequentist confidence sets with a calibrated
critical-value function over $\theta$ (Dalmasso, Izbicki and Lee 2020; Dalmasso et al., LF2I, arXiv 2107.03920;
Masserano et al. 2023, all (verify)). *What is new.* (1) The anchored score: the test episode's own anchor in a
finite library is what is tested, which makes finite-library coverage exact with no Lipschitz or covering
assumption; the discretisation error is absorbed into $\tau,\delta$. (2) The calibration needs neither $\theta$
labels nor a simulator: cells live in a *learned* descriptor space and the critical-value function is per cell of
that space, whereas LF2I needs $\theta$ and a simulator that can be sampled at any $\theta$. (3) Part (iii), the
explicit prior-shift term $\omega$ for Mondrian cells over a continuous parameter, and its empirical estimate from
repeated context trials of one episode. (3) is a two-line argument; we present it as such.

*What Theorem 1 does not give.* Exact coverage conditional on $\theta$ or on $C$ (impossible distribution-free in
general: Lei and Wasserman 2014; Foygel Barber et al. 2021, (verify)); coverage outside the support; coverage under a
shift of the context *design* (actions, initial states) — this is covariate shift, and since the design is chosen by
the experimenter its density ratio is known, so weighted conformal (Tibshirani et al. 2019, (verify)) applies, which
we state as an extension and do not test; coverage after adaptive probing unless the calibration ran the same probe
policy.

### Theorem 2 (set geometry and the Fisher information of the context) [classical; corollary for ISR new, easy]

*Setting (exact local model).* Let $h:\Theta\to\mathbb R^n$ be the noise-free context map, $o=h(\theta_0)+\varepsilon$,
$\varepsilon\sim N(0,\sigma^2I_n)$, and suppose $h$ is affine near $\theta_0$: $h(\theta)=h(\theta_0)+J(\theta-\theta_0)$
with $J\in\mathbb R^{n\times p}$ of rank $r$. Let $\mathcal I=J^\top J/\sigma^2$ (the Fisher information of the
context about $\theta$), and $A_c=\{\theta\in\Theta:s(\theta)\le c\}$ with the relative score
$s(\theta)=(\|o-h(\theta)\|^2-\min_{\theta'\in\mathbb R^p}\|o-h(\theta')\|^2)/\sigma^2$. Let the readout be locally
linear, $y=g^\top\theta$ (gradient $g$ of the readout with respect to $\theta$). Then:

1. $s(\theta)=(\theta-\hat\theta)^\top\mathcal I(\theta-\hat\theta)$ with $\hat\theta=\theta_0+J^+\varepsilon$, and
   $s(\theta_0)=\|P_J\varepsilon\|^2/\sigma^2\sim\chi^2_r$ for every $\theta_0$: the relative score at the truth is
   pivotal, and $c=\chi^2_r(1-\alpha)$ gives exact coverage for every $\theta_0$ (when $\Theta$ does not truncate).
   The absolute score at the truth is $\chi^2_n$, also pivotal, but its set has half-widths of order
   $\sigma\,(2n)^{1/4}/\sqrt{\lambda}$ instead of $\sigma\sqrt{c}/\sqrt\lambda$ along an eigen-direction with eigenvalue
   $\lambda$ of $J^\top J$ (sketch: the slack $\chi^2_n(1-\alpha)-\|\varepsilon\|^2$ is $O_p(\sqrt n)$), so the
   relative score is the primary score.
2. *Recession directions = Fisher null space.* $A_c=\Theta\cap\big(\hat\theta+\{x:x^\top\mathcal Ix\le c\}\big)$ is a
   cylinder whose unbounded directions are exactly $\operatorname{null}(\mathcal I)=\operatorname{null}(J)$; on the
   event $\theta_0\in A_c$, $A_c\supseteq\Theta\cap(\theta_0+\operatorname{null}J)$, the noise-free identified set.
3. *Width.* If $g\in\operatorname{range}(\mathcal I)$ and $\Theta$ does not truncate, the readout width of $A_c$ is
   $2\sqrt{c}\,\sqrt{g^\top\mathcal I^+g}=O(\sigma)$. If $g$ has a nonzero component in
   $\operatorname{null}(\mathcal I)$, the width is at least the width of $Y_I=\{g^\top\theta:\theta\in\Theta\cap(\theta_0+\operatorname{null}J)\}$,
   which does not shrink with $\sigma$.
4. *Nonlinear, noise-free.* If $h$ is $C^1$ with constant rank $r$ near $\theta_0$, the noise-free identified set is,
   near $\theta_0$, a $C^1$ manifold of dimension $p-r$ whose tangent space at $\theta_0$ is $\operatorname{null}J(\theta_0)$
   (constant-rank theorem). Local identification holds iff $\mathcal I(\theta_0)$ is nonsingular (Rothenberg 1971,
   (verify)).

*Proof.* 1–3: $o-h(\theta)=\varepsilon+J(\theta_0-\theta)$; the unconstrained minimum is $\|(I-P_J)\varepsilon\|^2$;
subtracting gives $\|P_J\varepsilon+J(\theta_0-\theta)\|^2=\|J(\hat\theta-\theta)\|^2$. $P_J\varepsilon/\sigma$ is
standard normal on an $r$-dimensional subspace. The support function of the ellipsoidal cylinder in direction $g$ is
$\sqrt{c\,g^\top\mathcal I^+g}$ when $g\perp\operatorname{null}\mathcal I$ and $+\infty$ otherwise; for
$\theta_0+v$, $v\in\operatorname{null}J$: $s(\theta_0+v)=s(\theta_0)$. 4: constant-rank theorem. ∎

*Corollary (ISR inherits the geometry up to model error) [new, easy].* Lemma 3 below transfers 1–3 to ISR: if the
learned replay losses are within $\eta$ of the true ones on the library, ISR's set is sandwiched between the true
relative-score sets at thresholds $\tau\mp2\eta$ restricted to the library's true parameters. This justifies the
two physical-validity metrics: the elongation of $I(C)$ should align with $\operatorname{null}\mathcal I_C$, and the
width ratio ISR/oracle should be near one on identifying contexts and dominated by $Y_I$ on non-identifying ones.

*Status.* Classical (Wald/likelihood-ratio geometry, Rothenberg 1971, constant-rank theorem). We do not claim
Theorem 2 as new; it is the reference geometry for the metrics. The non-affine, noisy case is not claimed: Wilks'
theorem fails at non-identified points (singular Fisher information), which is why thresholds are calibrated rather
than taken from $\chi^2_r$.

### Lemma 3 (sandwich) [new, easy]

Let $L^\star(j;C)$ be the replay loss of the true simulator and renderer at the library member's true parameter
$\theta_j$, and $s^\star$ its relative score. If $\max_{j\in S}|L(j;C)-L^\star(j;C)|\le\eta$, then
$|s(j;C)-s^\star(j;C)|\le2\eta$ for all $j$, hence
$\{j:s^\star(j;C)\le\tau-2\eta\}\subseteq I(C)\subseteq\{j:s^\star(j;C)\le\tau+2\eta\}$ (with the cell-wise $\tau$).
*Proof.* The minimum over $S$ is 1-Lipschitz in the sup norm. ∎ (Also: the library-relative score is at most the
continuum-relative score, since a minimum over a subset is larger; so restricting to a library only enlarges sets.)

### Lemma 4 (anchor merging forces uniform width) [new, easy]

Suppose two parameter values $\theta_1,\theta_2\in\Theta$ have the same population anchor (the identification trials
lead to the same library member $j$ with probability one, as happens when the descriptor does not resolve the
direction $\theta_1-\theta_2$), and a query has $|y(\theta_1)-y(\theta_2)|=\Delta$. If the cell $k$ of $j$ gives
$\pi(\cdot\mid\kappa=k)$ mass more than $\alpha_2$ to neighbourhoods of each of $\theta_1$ and $\theta_2$ on which
the readout varies by less than $\epsilon$, then $\delta_k\ge\Delta/2-\epsilon$ (up to finite-sample effects), so
every set that uses member $j$, including sets for contexts that identify $\theta$ exactly, has width at least
$\Delta-2\epsilon$. If instead coverage at level $1-\alpha_2$ is required for priors concentrated near either point
(prior robustness), the bound holds without the mass condition.
*Proof.* Both values share $\hat y(j;q)$, so one of the two residuals is at least $\Delta/2$; a $(1-\alpha_2)$ quantile
of a mixture giving both regions more than $\alpha_2$ mass is at least $\Delta/2-\epsilon$. ∎

This is the precise sense in which the anchor must be *excitation-complete*: it must resolve every direction that
some query depends on. It says nothing about which training loss achieves that; ablation A1 decides it empirically.

### Summary of theoretical status

| Result | Content | Status |
|---|---|---|
| Prop. 1 | amortised in-context uncertainty is a $\pi$-functional; any fixed set missing part of $Y_I$ fails under a same-support prior | classical core (Poirier, Moon–Schorfheide, Imbens–Manski); WM corollary new, easy |
| Thm. 1 (i), (ii), (iv) | finite-sample cell-conditional coverage of anchored identified sets, simultaneous over queries | classical mechanism (Mondrian / class-conditional conformal), new instantiation (anchored score, label-free, simulator-free cells) |
| Thm. 1 (iii) | coverage under same-support prior shift ≥ $1-\alpha-\omega$; exact when pivotal or when the shift is cell-constant | new, easy |
| Thm. 2 | relative-score sets: pivotal $\chi^2_r$, recession = Fisher null space, width $\sqrt{g^\top\mathcal I^+g}$ vs $Y_I$ | classical |
| Lemma 3 | model error $\eta$ ⇒ ISR sandwiched between oracle sets at $\tau\mp2\eta$ | new, easy |
| Lemma 4 | anchor merging ⇒ width ≥ $\Delta$ on all contexts | new, easy |
| B6 vs ISR data efficiency | inversion transfers support across context configurations; amortised range regression must see extremes per configuration | **hypothesis, not a theorem**; tested (criterion F6) |

We claim no deep theorem. The paper's contribution is the algorithm and the identifiability-stratified evaluation,
supported by short, correct statements.

---

## 5. Baselines and references

All learned baselines share the encoder, dynamics and decoder of Section 3.1, the training episodes (every trial of
every training episode is available to them as context or target), the number of gradient steps × batch size, the
calibration split, $\alpha=0.1$, and a tuning budget of 4 configurations each on $\mathcal D_{\rm des}$.

| id | Method | What it represents | Why it is a fair comparison |
|---|---|---|---|
| B1 | In-context point descriptor (PhysiCalWorld-style [21]): $d=q_{\rm ctx}(C)$ from the context trial, $f$ predicts the target trial under $d$; trained on (context trial, other trial of the same episode) pairs with the test context design | the recipe ISR replaces | same backbone and data; only the descriptor's role differs. Point output: coverage is reported for B1 + conformal (B4) |
| B2 | Deep ensemble, 5 × B1 with heteroscedastic readout heads; interval = 5%/95% quantiles of the Gaussian mixture [74,76] | ensemble epistemic uncertainty | standard in MBRL; Prop. 1(a) predicts collapse |
| B3 | MC dropout ($p=0.1$ in $q_{\rm ctx}$ and $f$, 30 samples) and a heteroscedastic head (Gal and Ghahramani 2016, (verify)) | cheap Bayesian approximations | standard |
| B4 | Split conformal on B1's readout residual: (a) marginal; (b) Mondrian by the **simulator-certified** context type | conformal on top of a point model | (b) is advantaged (uses oracle strata) and is the strongest conformal version |
| B5 | CQR (Romano et al. 2019, (verify)): quantile heads (5%, 95%) on $q_{\rm ctx}$, conformalised, Mondrian by certified type | best amortised interval method | advantaged by oracle strata |
| B6 | Range regression: quantile heads at 0.5% and 99.5% + Mondrian conformal by certified type | support-level amortised target; escapes Prop. 1 in the population | the strongest referee counter-proposal; ISR must beat it or we say so |
| B7 | Weighted conformal (Tibshirani et al. 2019) on B5 with the **true** density ratio $\pi'/\pi$ evaluated at calibration $\theta$ labels | what knowing the shift buys | oracle-advantaged upper reference for amortised methods |
| R1 | ABC posterior with the true simulator and renderer, (a) training prior, (b) uniform prior on $\Theta$; 90% equal-tailed credible interval of the readout | Bayesian inference with a perfect simulator | shows Prop. 1 is not about learning error: even with a perfect simulator, credible sets under-cover after a same-support shift |
| R2 | sim-ISR: Section 3.3 with the true simulator and renderer in place of the learned model and a dense $\theta$ grid in place of the library (relative score, cells in $\theta$-space, same calibration split) | the identified-set procedure with zero model error (the LF2I-style oracle) | efficiency reference: ISR's width / R2's width isolates learning error |
| R3 | Exact noise-free identified set $\Theta_I(C)$ from the simulator (grid; tolerance $10^{-6}$ in mean squared pixel difference) | ground truth of identifiability | structure metrics (alignment, Hausdorff distance), width floor |

Ablations of ISR (all pre-specified): A1 no completeness (descriptor trained as B1, anchors $=$ mean of
$q_{\rm ctx}$ over the identification trials, identical inversion and calibration); A2 absolute score; A3 one global
threshold (no Mondrian cells); A4 no observable strata $t(C)$; A5 library size $|S|\in\{256,1024,4096\}$;
A6 $d_\phi\in\{2,4,8\}$; A7 calibration split drawn from the uniform prior instead of $\pi$ (allowed by Theorem 1(i),
since only within-cell laws matter); A8 ISR-rob thresholds.

ABC (R1) implementation: per test context, simulate the context on a $\theta$ grid (E1 kill: $96\times96$ in
$(\log r,\mu)$; 3-parameter scenes: $40^3$) from the true initial state and actions, render vectorised, weight by the
Gaussian pixel likelihood times the prior (exact grid posterior, no rejection noise).

---

## 6. Environments

All scenes are 2-D, simulated in numpy with a fixed step (dt = 1/30 s, 4 substeps), rendered as anti-aliased
discs or segments on a uniform background, grayscale, with i.i.d. Gaussian pixel noise $\sigma=0.02$, then quantised
to uint8. The numbers below are starting values; *step 0 of each experiment* may tune geometry and action ranges on
$\mathcal D_{\rm des}$ only, to meet the stated design targets, before any baseline or ISR is trained. The targets are
part of the frozen specification; the tuned values are recorded in `DEVIATIONS.md`.

Priors: every training prior is a mixture $0.9\,\pi_{\rm mode}+0.1\,\mathrm{Unif}(\Theta)$ (log-uniform for ratios),
so its support is all of $\Theta$. Test priors: $P_0=\pi$, $P_1$ and $P_2$ (shifted, same support), $P_3=$ uniform,
$P_{\rm out}$ (outside the support; reported as a limitation only).

### E1: two pucks on a track (kill-test scene; full version adds restitution)

- **Physics.** Collinear motion. Puck A (mass 1) kicked with velocity $v$; puck B (mass $r$) at rest. Coulomb
  friction deceleration $\mu g$ for any moving puck. Instantaneous collision with restitution $e$:
  $v_A'=(1-er)v/(1+r)$, $v_B'=(1+e)v/(1+r)$. Walls at both ends with known restitution 0.5.
- **Parameters.** Kill test: $\theta=(r,\mu)$, $r\in[0.25,4]$, $\mu\in[0.05,0.8]$, $e=0.9$ known. Full (E1-full):
  $\theta=(r,\mu,e)$ with $e\in[0.5,0.95]$.
- **Rendering.** Track 2.0 m mapped to 32 px (kill) or 48 px (full); puck radius 0.1 m; 12 frames per trial (kill),
  16 (full).
- **Training prior.** $\pi_{\rm mode}$: $\log r\sim N(0,0.1^2)$, $\mu\sim N(0.3,0.03^2)$, $e\sim N(0.8,0.03^2)$ (full),
  truncated to $\Theta$.
- **Test priors.** $P_1$ "extreme mass": $\log r\sim\mathrm{Unif}([\log0.25,\log0.35]\cup[\log2.9,\log4])$,
  $\mu\sim\mathrm{Unif}[0.05,0.8]$; $P_2$ "slippery": $\mu\sim\mathrm{Unif}[0.05,0.15]$, $r$ log-uniform on
  $[0.25,4]$; $P_3$ uniform; $P_{\rm out}$: $r\in[4.5,6]$.
- **Context design** (fixed; same for all splits): gap $d\sim\mathrm{Unif}[0.2,0.8]$ m, kick
  $v\sim\mathrm{Unif}[0.5,1.5]$ m/s. Certified types from the simulator: (i) *collision* (identifies $r$, $\mu$, and
  $e$ in the full version), (ii) *stop before B* (identifies $\mu$; $r$, $e$ in the exact null), (iii) *still moving
  at the end, no contact* ($\mu$ identified from deceleration if A moves at least 3 frames; $r$, $e$ not).
  Design target: under $P_0$, types (i) and (ii)+(iii) each make 35–65% of contexts.
- **Query.** A new trial: gap 0.05 m, kick $v_q\sim\mathrm{Unif}[1.2,2.0]$ m/s, which guarantees a collision for every
  $\theta\in\Theta$. Readout $y$: horizontal centroid (pixels) of the right-most blob at frame 11 (kill) or 15
  (full). Decision zone: an interval of 4 px (kill) / 6 px (full) placed at the $P_3$ median of $y$.
  Design target: on type (ii) contexts the R3 readout width is at least 3× its value on type (i) contexts (median).
- **Probes.** 8 kick speeds × 2 gaps (0.05 m, 0.4 m).

### E2: bouncing ball (gravity and restitution; two-dimensional null space and graded identifiability)

- **Physics.** Side view, 2 m × 2 m, ball radius 0.06 m, floor restitution $e$, gravity $g$, no drag, small rolling
  friction fixed and known. Action: initial velocity $(v_x,v_y)$ at $t=0$ from a start height $h_0$.
- **Parameters.** $\theta=(g,e)$, $g\in[4,16]$ m/s², $e\in[0.3,0.95]$. Optional third parameter in an ablation: frame
  rate $\in\{10,30\}$ fps treated as known, to create weak identifiability of $e$ (bounce between frames).
- **Training prior.** $\pi_{\rm mode}$: $g\sim N(9.8,0.3^2)$, $e\sim N(0.7,0.03^2)$.
- **Test priors.** $P_1$ "low gravity, bouncy": $g\sim\mathrm{Unif}[4,6]$, $e\sim\mathrm{Unif}[0.85,0.95]$;
  $P_2$ "high gravity, dead": $g\sim\mathrm{Unif}[14,16]$, $e\sim\mathrm{Unif}[0.3,0.45]$; $P_3$ uniform;
  $P_{\rm out}$: $g\in[18,22]$.
- **Contexts.** (i) *flight without bounce* (identifies $g$ from the parabola; $e$ in the null space); (ii) *bounce*
  (identifies both); (iii) *at rest on the floor, no action* (identifies nothing: two-dimensional null space);
  (iv) *low drop* ($h_0<0.1$ m, tiny bounce: $e$ weakly identified; graded Fisher information). Design mixture
  30/40/10/20%.
- **Query.** Throw from $h_0=1$ m with $(v_x,v_y)\sim\mathrm{Unif}([0.3,0.8]\times[0,1])$; readouts: ball centroid
  height at frame 20 and horizontal position at the second floor contact (secondary). Decision: choose $v_x$ from 8
  values so that the second contact lands in a 6 px bin.
- **Probes.** 8 throws (drop heights × speeds).

### E3: torque-driven pendulum (visible length, hidden mass and damping)

- **Physics.** $\ddot\varphi=-(g/L)\sin\varphi-b\dot\varphi+u/(mL^2)$, $g=9.81$ known. Pivot drawn as a small fixed
  square, rod as a line, bob as a disc.
- **Parameters.** Hidden $\theta=(m,b)$, $m\in[0.5,2]$ kg, $b\in[0.02,0.5]$ s⁻¹. Visible nuisance $L\in[0.4,0.8]$ m,
  varying per episode and identified from any single frame. Its role: ISR must *not* widen sets for a parameter that
  the image reveals.
- **Training prior.** $\pi_{\rm mode}$: $\log m\sim N(0,0.1^2)$, $b\sim N(0.1,0.01^2)$.
- **Test priors.** $P_1$ "heavy, damped": $m\in[1.6,2]$, $b\in[0.35,0.5]$; $P_2$ "light, undamped":
  $m\in[0.5,0.6]$, $b\in[0.02,0.05]$; $P_3$ uniform; $P_{\rm out}$: $m\in[2.5,3]$.
- **Contexts.** (i) *free swing* from a released angle, no torque ($b$ identified, $m$ not); (ii) *torque pulse*
  from rest (both; $b$ from the decay over the window); (iii) *at rest, no torque* (neither). Mixture 40/40/20%.
- **Query.** Torque pulse $u\sim\mathrm{Unif}[0.5,3]$ N·m for 0.2 s from rest; readout: bob angle from the pivot at
  frame 15 (from blob centroids). Decision: choose $u$ from 8 values to reach a target angle band without exceeding
  a limit angle.
- **Probes.** 8 torque pulses.

### E4 (optional): MuJoCo block push with a launched striker, rendered offscreen (EGL, 64 px)

- Box on a plane, $\theta=(m_{\rm box}\in[0.2,2]$ kg, sliding friction $\mu\in[0.1,1.0])$; a free striker sphere of
  known mass launched at the box, or a kinematic pusher. Contexts: (i) slow kinematic push (quasi-static; neither
  parameter identified), (ii) fast push then stop (box slides on: $\mu$), (iii) striker impact ($m$ and $\mu$).
  Query: striker at a given speed; readout: box displacement at frame 15.
- Oracle R2/R3 computed at the **state** level (box trajectory with an equivalent noise model), because rendering a
  $\theta$ grid per context is too slow; reported as an approximation. Trained only after E1–E3 meet the criteria.

---

## 7. Metrics of physical validity

Every metric is computed per test prior, per environment, per seed, and stratified by the **simulator-certified
identifiability** of the context:
- *identifying*: R2 readout width ≤ 10% of the readout range over $\Theta$;
- *non-identifying*: R2 width ≥ 50% of that range;
- *weak*: otherwise.
Event flags (collision, slide, bounce, torque) are reported alongside.

1. **Coverage.** Fraction of test contexts with $y_{\rm true}\in\widehat Y$ (convex-hull interval), nominal 0.90.
   Also: anchor coverage $1[j^*\in I(C)]$ (nominal 0.95) and frame coverage (secondary).
2. **Width and efficiency.** Width $W$ of the hull interval (pixels). Efficiency
   $\mathrm{Eff}(C)=W_{\rm ISR}(C)/(W_{\rm R2}(C)+2\bar\delta)$ with $\bar\delta$ the median of $\delta_k$ over cells
   (the width ISR would have if its identification were as sharp as the oracle's and only its model error remained).
   Also $W/W_{\rm R3}$ on non-identifying contexts, and the identification gap IG.
3. **Structure.** For contexts where R3 has a one-dimensional null space ($\lambda_{\min}/\lambda_{\max}<10^{-3}$ of the
   finite-difference Fisher information $\mathcal I_C$ in standardised coordinates): the principal angle between the
   top principal axis of $\{\theta_j:j\in I(C)\}$ (true parameters of library members, standardised; requires
   $|I(C)|\ge5$) and the null eigenvector of $\mathcal I_C$. Two-dimensional null space (E2 type iii): the fraction of
   the R3 set's area covered by the convex hull of $\{\theta_j\}$. Also the Hausdorff distance between
   $\{\theta_j:j\in I(C)\}$ and $\Theta_I(C)$, relative to the diameter of $\Theta$.
4. **Graded identifiability.** Spearman correlation across contexts between $W_{\rm ISR}$ and $W_{\rm R2}$; and, on
   identifying contexts, between $W_{\rm ISR}$ and $\sqrt{g^\top\mathcal I_C^+g}$ (Theorem 2).
5. **Calibration under prior shift.** Coverage range over $P_0$–$P_3$; per-cell coverage; the estimated
   $\hat\omega_k$ compared with the observed coverage drop.
6. **Decisions.** False-confidence rate (declared safe, and the outcome missed the zone), success rate, abstention
   rate, and regret against the oracle that knows $\theta$.
7. **Probing.** Number of probes needed to bring the query width to at most $1.5\times(2\bar\delta+W_{\rm R2}^{\rm id})$
   (with $W_{\rm R2}^{\rm id}$ the R2 width on identifying contexts), against random probes, a fixed standard probe
   and an expected-information-gain oracle (posterior variance reduction of the readout under the true simulator and
   the uniform prior); coverage after probing (with policy-matched calibration).
8. **Support diagnostics.** Empty-set rate; on $P_{\rm out}$, detection rate of the flag
   $\min_jL(j;C)>\tau_{\rm supp}$ (0.99 quantile of $\min_jL$ on calibration), **reported separately for identifying and
   non-identifying contexts** (a support violation along an unidentified direction is undetectable from the context
   by definition; we predict near-zero detection there and say so).

---

## 8. Kill test (pre-specified; about one CPU day)

Scene E1 at 32 px, $\theta=(r,\mu)$, $e=0.9$ known. Splits: $|\mathcal D_{\rm tr}|=6000$, $|\mathcal D_{\rm des}|=500$,
$|\mathcal D_{\rm cal}|=3000$, $|\mathcal D_{\rm te}^{(P_0)}|=|\mathcal D_{\rm te}^{(P_1)}|=1500$ episodes. One training
seed. $\alpha=0.1$ ($\alpha_1=\alpha_2=0.05$). Library $|S|=1024$, $K_b=6$, two strata. Context types are the simulator
types (i) collision and (ii)∪(iii) no collision ("type ii" below).

**Step 0 (scene check, 45 min).** Generate data; compute R2 and R3 on $\mathcal D_{\rm des}$ contexts. *Gate (not a
kill of the idea, a scene fix):* median R3 readout width on type (ii) ≥ 3× that on type (i), each type 35–65% of
contexts under $P_0$, objects inside the frame in ≥ 95% of frames. If the gate fails, retune only the geometry and
action ranges (Section 6) and rerun step 0, at most twice.

**Step 1 (gap check, morning, about 3 h).** Train B1, B2 (5 members, run 4 at a time with one thread each), B5 and
B6. Compute B4(a), B4(b), B5, B6 on $\mathcal D_{\rm cal}$. Evaluate on $P_0$ and $P_1$.
- **K1 (kill: no gap).** Kill if *any* of B2, B4(b), B5 has coverage ≥ 0.80 on type (ii) under $P_1$ **and**
  coverage ≥ 0.80 on type (i) under $P_1$ **and** median width on type (i) under $P_0$ at most 0.5× its median width
  on type (ii) under $P_0$. (A baseline that covers under shift and already adapts its width to identifiability
  leaves no gap.) Expected by Proposition 1: coverage on type (ii) under $P_1$ far below 0.80.
- If B6 alone satisfies K1's three conditions, do not kill yet; it is decided by K4.

**Step 2 (method check, afternoon, about 4 h).** Before running it, commit the step-1 table. Train ISR (completeness
training), build the library, calibrate, evaluate on $P_0$ and $P_1$, and compute R2.
- *Model gate (inconclusive, not a kill):* if the median calibrated residual $\bar\delta$ exceeds 25% of the readout
  range over $\Theta$, the world model is too weak to test the idea. Allowed fix, once: train 2× longer or use 48 px;
  then rerun step 2.
- **PASS** if all hold:
  - P1: ISR coverage ≥ 0.85 on type (i) and on type (ii), under both $P_0$ and $P_1$ (four numbers);
  - P2: median Eff on type (i) under $P_0$ ≤ 1.5;
  - P3: median $W_{\rm ISR}$(type ii) / median $W_{\rm ISR}$(type i) ≥ 2 under $P_0$;
  - P4: ISR coverage on type (ii) under $P_1$ exceeds the best of B2, B4(b), B5 by at least 0.10.
- **K2 (kill: sets do not separate identifiability).** Kill if P3 fails (ratio < 2).
- **K3 (kill: no validity).** Kill if any of the four P1 coverages is below 0.75.
- **K4 (kill ISR as a method: amortised range regression suffices).** Kill if B6 has coverage ≥ 0.85 in all four P1
  cells **and** B6's median Eff on type (i) is at most 1.2× ISR's **and** B6's coverage on type (ii) under $P_1$ is at
  most 0.05 below ISR's.
- **Inconclusive band.** If no K fires but PASS fails (some P1 coverage in [0.75, 0.85), or P2 or P4 fails), one
  debugging iteration is allowed with only these knobs: $|S|\in\{2048\}$, $d_\phi\in\{2,6\}$, training steps ×2,
  $n_{\min}=60$. Rerun step 2 once on fresh calibration and test sets (new seeds); apply the same rules; if PASS
  still fails, kill.

**What we do after each outcome.**
- K1 fires: the gap is not real at this scale. Stop G1; run the G2 kill test (GAPS.md). Record the table as a
  negative result.
- K2 or K3 fires: the idea does not work with a small learned model. Stop G1, run G2. Keep R1/R2 code (useful for G3).
- K4 fires: the problem is real (K1 did not fire) but a simple amortised range head solves it. Do not write ISR.
  Option to consider separately: a short paper on Proposition 1 and the identifiability-stratified evaluation with
  B6 as the method (decision by the PI, not by this document).
- PASS: freeze the full-experiment plan (Section 9) without changes and start E1-full.

The kill-test outputs table (`results/kill_test.csv`) has one row per (method, prior, type) with n, coverage,
coverage SE, median width, median Eff, and is committed before step 2 starts and again after it ends.

---

## 9. Full experiments: pre-specified criteria and claims

Setup per environment (E1-full, E2, E3): 48 px; $|\mathcal D_{\rm tr}|=10000$, $|\mathcal D_{\rm des}|=1000$,
$|\mathcal D_{\rm cal}|=5000$, $|\mathcal D_{\rm te}^{(P)}|=1500$ for each of $P_0..P_3$ and 500 for $P_{\rm out}$;
three training seeds (data seeds fixed); $\alpha=0.1$. A criterion "holds in an environment" if it holds on the pooled
test sets of the three seeds **and** in at least two of the three seeds individually. Strata with fewer than 150
contexts are reported but not used in pass/fail.

Primary criteria (the headline claims depend on these):
- **F1 validity.** ISR coverage ≥ 0.87 under each of $P_0..P_3$, overall and in each certified stratum
  (identifying, weak, non-identifying), in all three environments.
- **F2 gap.** On non-identifying contexts under $P_1$ or $P_2$, the best of B2, B3, B4(b), B5 has coverage ≤ 0.80
  in at least two environments, and ISR exceeds it by at least 0.10 there.
- **F3 efficiency.** Median Eff ≤ 1.5 on identifying contexts and ≤ 1.3 on non-identifying contexts (where $Y_I$
  dominates), under $P_0$, in at least two environments.
- **F4 structure.** Median principal angle ≤ 20° on contexts with a one-dimensional Fisher null space, in every
  environment that has such contexts (E2 type i, E3 type i); on contexts with a two-dimensional null space (E1-full
  types ii–iii, E2 type iii), median hull-area coverage of the R3 set ≥ 0.7; Spearman($W_{\rm ISR}$, $W_{\rm R2}$) ≥ 0.7
  in at least two environments. (In the kill test, E1 type ii has a one-dimensional null space; the angle is reported
  there but is not a kill criterion.)
- **F5 prior robustness.** Max minus min ISR coverage over $P_0..P_3$ ≤ 0.05 in every environment.

Secondary criteria (each supports one specific sentence; failure removes that sentence only):
- **F6 inversion vs amortised range regression.** ISR beats B6 on non-identifying contexts under the shifted prior
  that is sparsest in training ($P_1$) by ≥ 0.05 coverage, or has ≥ 20% lower median Eff at equal or higher coverage,
  in at least two environments.
- **F7 completeness (ablation A1).** A1 has median Eff ≥ 1.25× ISR's, or coverage ≥ 0.05 lower, in at least two
  environments.
- **F8 probing.** The minimax probe reaches the target width with ≥ 25% fewer probes on average than random probes in
  at least two environments, and within one probe of the EIG oracle on average; coverage after probing ≥ 0.87.
- **F9 decisions.** ISR false-confidence rate ≤ 0.13 (α plus 0.03) under every prior; B2 and B5 above 0.20 under $P_1$
  in at least two environments.
- **F10 visible parameters.** In E3, the median ISR width on contexts with identical certified identifiability does
  not depend on $L$ (Spearman |ρ| ≤ 0.2 between $L$ and $W$ within strata).
- **F11 out of support (limitation).** On $P_{\rm out}$ we report coverage and detection; we pre-state the prediction
  that coverage fails on non-identifying contexts and that detection there is near zero.

What we claim, by outcome:
- F1–F5 hold: "ISR gives prediction sets whose coverage holds across same-support shifts of the physical prior and
  across identifiability strata, whose width tracks what the clip identifies (aligned with the Fisher null space),
  while ensembles, MC dropout, conformal and CQR on in-context descriptors are confidently wrong on clips that do not
  excite the parameter." Title and abstract as planned.
- F1 and F5 hold but F3 fails: claim validity and the gap, report efficiency as the main limitation, and present the
  efficiency gap against R2 as the cost of learning; no "tight" in the title.
- F1 fails in a stratum: report the failure; if $\hat\omega_k$ predicted it (observed drop within 0.03 of
  $\max_k\hat\omega_k$), present Theorem 1(iii) as the explanation and ISR-rob (A8) as the remedy if A8 passes F1;
  otherwise the paper is not submitted in this form.
- F2 fails (the baselines are not miscalibrated under shift at our scale): the paper loses its motivation; stop.
- F6 fails: state that amortised range regression matches ISR on these scenes; present ISR's advantages as the
  structured set, probing and decisions only; F6's hypothesis becomes a limitation.
- F7 fails: drop the claim that the completeness loss matters; describe ISR with the simpler multi-trial anchor (A1)
  and say that inversion and anchoring, not the loss, carry the result.
- F8 or F9 fails: drop the corresponding section or report it as negative.

---

## 10. Compute budget and schedule

Hardware: 4 CPU cores, 15 GB RAM. Times are estimates to be replaced by measurements after the kill test. Data are
stored as uint8 memmaps (E1 kill: 6000 × 6 × 12 frames × 32² ≈ 0.44 GB; full scenes at 48 px ≈ 2.5 GB each, or
rendered on the fly).

| Experiment | Item | Core-hours | Wall (4 cores) |
|---|---|---|---|
| Kill test (E1, 32 px) | data + R2/R3 on des/test | 1.5 | 0.5 h |
| | B1, B5, B6 (1 seed each) | 3 | 1 h |
| | B2 (5 members) | 5 | 1.5 h |
| | ISR training | 2.5 | 1.5 h (2 threads) |
| | calibration + inference (|S|=1024, 6000 contexts) | 4 | 1 h |
| | ABC R1 | 1 | 0.3 h |
| | **total** | **≈17** | **≈7 h** |
| Each full scene (48 px, 3 seeds) | data, R2/R3, R1 | 6 | 2 h |
| | ISR ×3 | 12 | 4 h |
| | B1, B3, B5, B6 ×3; B2 5 members ×1 seed | 25 | 7 h |
| | inference (≈ 6500 contexts × 3 seeds, |S| up to 2048) | 25 | 7 h |
| | **total per scene** | **≈70** | **≈20 h** |
| Ablations A1–A8 (E1-full and E3, 1 seed) | | 40 | 12 h |
| Probing + decisions (3 scenes, 300 contexts each, policy-matched calibration on 1000 episodes) | | 20 | 6 h |
| E4 MuJoCo (optional) | rendering ≈ 450k frames at 37 ms | 5 | 1.5 h |
| | training + inference | 25 | 7 h |

Total without E4 ≈ 290 core-hours ≈ 4 days of wall time at full load; with buffer, three weeks.

Schedule (2026–2027):
- Dec 16: commit this file (freezes Sections 7–9). Implement simulator, renderer, R2/R3, readouts; step 0.
- Dec 17: kill test steps 1–2. Dec 18: decision; commit results and verdict.
- Dec 19 – Dec 31: E1-full (3 seeds), then E3.
- Jan 2 – Jan 12: E2; ablations; probing and decisions.
- Jan 13 – Jan 20: E4 (only if F1–F5 hold on E1–E3); figures.
- Jan 21 – Feb 28: write-up; full proofs of Proposition 1 and Theorem 1 in the appendix; reference verification.
- Mar – Apr 2027: internal review, optional frozen-feature transfer on Colab; draft by April 2027 (GAPS.md target).

---

## 11. Risks and referee attacks

1. **"This is ABC/LF2I with a learned simulator plus Mondrian conformal."** Partly true, and the paper says so in its
   related-work section and in the status table above. The differences that matter for computer vision: (a) no
   simulator and no $\theta$ labels at any stage; the "simulator" is a pixel world model learned from unlabeled
   multi-trial episodes, and calibration cells live in its descriptor space; (b) anchored scores make finite-library
   coverage exact; (c) the identifiability-stratified evaluation against exact identified sets and Fisher null spaces,
   which nobody reports for world models; (d) R2 *is* the ABC + Mondrian procedure with the true simulator, so the
   paper quantifies exactly how close a learned model gets to it (Eff). R1 shows that the Bayesian version with a
   perfect simulator still fails under shift (Proposition 1), so the frequentist set, not the simulator, is what
   matters.
2. **"Coverage is only within cells, not per $\theta$."** Correct; Theorem 1 says exactly that, and (iii) bounds the
   gap by $\omega$, which we estimate and compare with observed coverage drops. Exact $\theta$-conditional coverage
   is impossible without assumptions; the pivotal-score case shows when it holds.
3. **"Just use range regression / CQR with extreme quantiles."** B6 is in the kill test (K4) and the full experiments
   (F6). We pre-committed to kill or weaken our claim if it matches ISR.
4. **"Multi-trial episodes with fixed physics are unrealistic."** Robot datasets often push the same object several
   times, and PhysiCalWorld [21] itself uses an exploratory interaction clip. We report results with $M\in\{2,4,6\}$
   identification trials (A1 uses the same data) and state the requirement as an assumption.
5. **"Toy scenes."** The call asks for controllable physical conditions with explicit assumptions; three scenes with
   exact identifiability ground truth plus MuJoCo. A frozen-feature transfer (V-JEPA 2 / LeWM features [15,16] with
   the ISR head on Physion++ [67]) is optional and would be claimed only as a feasibility demonstration.
6. **"Sets are wide because the model is weak."** Efficiency is reported against R2 (zero model error), and Lemma 3
   bounds the inflation by model error.
7. **Support mismatch.** Theorem 1 needs it; $P_{\rm out}$ shows the failure; the detection analysis states that
   support violations along unidentified directions are undetectable from the context.
8. **Library scaling with $\dim\theta$.** Farthest-point libraries need $O(\epsilon^{-p})$ members. We test $p=2,3$ and
   A5; $p\ge4$ is a stated limitation.
9. **Appearance correlated with $\theta$ in training** (violates A4): one extra E1 run where heavier pucks are darker
   in training only; we expect ISR's anchor to use appearance and fail on decorrelated test data, and report it.
10. **Identity of identical objects.** E1 relies on collinear motion to sort keypoints; a 2-D multi-puck scene would
    need slot matching. Stated as a limitation.
11. **Scoop.** PhysiCalWorld or IMPLY authors could add sets. The draft target stays April 2027.
12. **Probing validity.** Adaptive probes break exchangeability; we calibrate with the same policy in simulation and
    say that a real deployment needs calibration episodes run with the policy.

---

## 12. Separation from the Machine Learning manuscript (`paper_ml/main.tex`)

| | ML manuscript | This paper |
|---|---|---|
| Identified object | symmetric part of a cross-action covariance kernel of a shared disturbance | per-episode physical parameters seen through pixels, and the readouts they imply |
| Data | one factual action per episode; second moments | multi-trial episodes of rendered frames; one context clip at test time |
| Model | linear random-coefficient model, known action basis | nonlinear learned pixel world model with contact |
| Output | minimax / regret linear predictors, risk intervals, SDP certificates | conformal identified sets, set-valued rollouts, probes, robust decisions |
| Theorems | kernel split, identified spectrahedron, minimax structure, plug-in guarantees | Prop. 1, Thm. 1 (Mondrian anchored coverage under prior shift), Thm. 2 (classical Fisher geometry), Lemmas 3–4 |

The ML manuscript is cited once, for the partial-identification viewpoint. No result, figure, estimator or
experiment is reused. The counterfactual transport extension sketched as G5 is out of scope.

---

## 13. Frozen hyperparameters and implementation notes

- Optimiser Adam, learning rate 1e-3 with cosine decay, batch 16 episodes, 20k steps (kill test 8k), gradient clip 1.0.
- $\lambda_{kp}=0.1$, $\lambda_{\rm ae}=1$, $\lambda_{\rm ag}=0.1$, $\lambda_{\rm var}=0.1$; rollout length = full trial;
  first 2k steps with teacher forcing ratio decaying from 1 to 0.
- B-baselines: same optimiser and steps; quantile heads are 2-layer MLPs on the descriptor and the query's first-frame
  state; dropout 0.1 for B3.
- Torch with `torch.set_num_threads(1)` per process for parallel runs, 2 threads for single long runs.
- Random seeds: data seeds 0–4 per split fixed in the config; training seeds 0, 1, 2.
- All results are written to `paper_ijcv/results/` as CSV with the config hash; figures are generated only from those
  files.
- Before any run, commit: this file, the config files with the values above, and the evaluation script that computes
  the criteria of Sections 8–9 mechanically from the CSVs (so pass/fail is a script output, not a judgement).
