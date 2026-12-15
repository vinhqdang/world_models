# Referee report on DESIGN.md (Identified-Set Rollouts, ISR), before freezing Sections 8-9

Scope: DESIGN.md read together with GAPS.md and LITREVIEW.md. Section numbers refer to DESIGN.md unless stated.
Ranking: BLOCKING (fix before the freeze commit, otherwise a frozen criterion cannot answer its question or cannot be run),
SHOULD-FIX (fix before the paper, preferably in the same commit), MINOR.
Two numerical checks were run for this review (a 200k-sample Monte-Carlo of the E1 starting geometry, and FLOP
back-of-envelope for the CPU budget); both are described where used. FLOP numbers are order-of-magnitude and must be
replaced by a 10-minute benchmark.

## Verdict in five lines

1. The mathematics is mostly correct and honestly labelled. No theorem is false as an exact statement except the
   point-conditional form of Prop. 1(b), which is ill-posed (S-1). The weak point is what the theorems do not give: Thm 1
   is a validity statement about an unobservable latent anchor and cell, Thm 1(iii) is nearly vacuous as stated, and nothing
   proves the sets are small. Tightness is entirely empirical.
2. Novelty: a sound recombination (learned replay likelihood + relative-score confidence set + Mondrian calibration of an
   anchor + union push-forward + version-space probing). The genuinely new parts are the anchored label-free calibration and
   the stratified identifiability evaluation. A statistician will call it LF2I/criterion-function sets with a learned simulator.
3. The kill test as written cannot kill what a referee will attack (baseline set, B6 mis-specified, calibration prior), and
   it can kill for reasons unrelated to the idea (no positive control, gate/threshold inconsistency, single seed, compute).
4. The compute table is optimistic by roughly 5-30x for the pixel-replay inference, so the one-day kill test and the
   full plan are not runnable as specified.
5. IJCV fit as specified: a statistics paper on 32-48 px grayscale discs. It needs a rendered-3D task and a real or
   public multi-trial video demo promoted from "optional" to pre-registered.

---

## BLOCKING

### BL-1. The baseline set and kill criteria do not test the central claim; B6 contradicts Proposition 1(c) (Sec. 5, 8, 9)

Problems, all in the frozen text:

a) **The gap is produced by the training prior, not discovered.** Sec. 6 makes pi = 0.9 N(log r; 0, 0.1^2) + 0.1 Unif. A
   10-sigma-in-log-r tail event is only reachable through the 10% uniform component. P1 ("extreme mass") lives entirely
   there. Every baseline in K1/P4/F2 is calibrated on D_cal drawn from pi. A conformal interval calibrated at the 90% level
   on such data has delta set by the central cluster, so coverage on type (ii) under P1 is near zero by construction.
   Proposition 1 only proves that some prior defeats a fixed set; the experiment measures how bad it is for a chosen,
   very large shift. K1 therefore will not fire and F2 will pass almost regardless of the quality of ISR.

b) **The obvious competitor is missing from K1/F2/P4.** Calibrate the same baselines on a support-flattened or uniform
   calibration set: B4(b)-U (Mondrian by certified type, uniform calibration), B5-U, B6-U. ISR is itself allowed to do this
   (ablation A7). On type (ii) contexts these baselines give wide intervals for every theta and will cover a large part of
   P1/P2 (P1 is a subset of the uniform support). If B4(b)-U reaches coverage >= 0.80 on type (ii) under P1 and its width
   ratio type(i)/type(ii) <= 0.5 (it will, because Mondrian by certified type enforces that ratio by definition), K1 fires
   and the project is killed by a baseline that is not in the criteria. A referee will propose exactly this. Note also that
   in E1 the certified type is observable from pixels (B moves or not), so B4(b) is not an "oracle advantage"; it is a
   realisable baseline.

c) **B7 (weighted conformal with the true density ratio) is excluded from K1, P4 and F2.** It is the textbook remedy for a
   known prior shift and the strongest amortised reference. If it passes, "calibration under shift" is not a gap.

d) **B6 as specified is not the "support-level" regressor the text claims.** B6 uses quantile heads at 0.5% and 99.5%.
   Prop. 1(c) lists equal-tailed credible-type intervals at fixed tail level as failing, and a population 0.5/99.5%
   conditional quantile under pi is exactly that. With the 90/10 mixture the 99.5% quantile of log r sits at roughly the
   95th percentile of the uniform component, i.e. it misses about half of P1's extreme mass. Sec. 2.1 and Sec. 4 ("escapes
   Prop. 1 in the population limit") are therefore wrong for the B6 that is actually specified; only a min/max (level -> 0)
   head trained on support-flattened data escapes. As specified, K4 cannot fire fairly and the "strongest referee
   counter-proposal" is a strawman.

e) **Asymmetries that must be equalised or declared.** (i) ISR sees 12 trial-losses per episode per step; "same steps x
   batch" is not equal compute. (ii) B5/B6 regress the readout directly with supervision on y, bypassing f and D; ISR is
   trained on pixels only and pays decoder/readout-functional bias. (iii) ISR's calibration uses privileged ID trials; the
   baselines' calibration does not. Add B4(d): Mondrian by clusters of the baseline's own in-context descriptor (observable
   at test), which is the natural way to give baselines cell-conditional calibration.

**Concrete fix (before freezing).**
1. Define every calibration-dependent baseline in two versions: calibrated on pi (as now) and on a support-flattened set
   (uniform in theta for the simulator study; label-free inverse-density weights in the baseline's own or ISR's descriptor
   space as the deployable version).
2. Redefine B6 as min/max (or level <= 0.05%) regression with support-flattened importance weights; also report B6 with oracle
   theta-weights as an upper bound.
3. K1 and F2 take the best over {B2, B3, B4(b), B4(b)-U, B5, B5-U, B7} (and B6/B6-U for K4). Add a scalar that cannot be gamed by
   width, for example the Winkler/interval score or "width at equal coverage", reported under P0-P3.
4. Match compute (FLOPs or wall-clock) or report both; say explicitly that baselines regress the readout directly.
5. Re-state the claim the paper can honestly make if B4(b)-U/B7 cover: efficiency, structure along the Fisher null space,
   probing and decisions, not "confidently wrong under shift". Decide now which of those survive K1, and write that in Sec. 8.

### BL-2. Compute and oracle cost are under-estimated by about 5-30x; the kill test is not runnable in ~7 h (Sec. 8, 10)

Back-of-envelope, decoder of Sec. 3.1 at 32 px: Conv(3->32) + Conv(32->32) + Conv(32->1), 3x3, about 10.6 M MACs = 21 MFLOP
per decoded frame.
- **Training.** L_comp evaluates 12 trial-losses per episode (6 cross-half, 6 full), each decoding 11 predicted + 11
  autoencoding frames = 264 decodes/episode, batch 16 = about 4.2k decodes/step = about 90 GFLOP forward, about 270 GFLOP with
  backward. At a realistic 20-40 GFLOP/s on 2 CPU threads that is roughly 7-13 s/step, so 8k steps is 15-30 h, against the
  budgeted 1.5 h (2.5 core-hours, i.e. about 1 core-second per step). The same applies, scaled, to B1/B2/B5/B6.
- **Inference.** One context = |S| x T = 1024 x 12 = 12.3k decodes = 260 GFLOP, about 10-25 s per core, not "1-2 s".
  Calibration + test need 3000 (guarantee context) + 9000 (omega-diagnostic contexts) + 3000 (P0 test) + 1500 (P1 test) +
  des. That is at least 45 core-hours (about 11 h wall) against the budgeted 4 core-hours.
- **Full scenes.** 48 px, |S| = 2048, T = 16: about 1.5 TFLOP per context. Roughly 6500 contexts x 3 seeds gives hundreds of
  core-hours versus the budgeted 25 core-hours per scene.
- **Oracles.** R1/R2/R3 on 40^3 grids in the full scenes cost about 20x the kill-test per-context cost (7x grid, 2.25x pixels,
  1.3x frames). The budget of 6 core-hours per scene for data + R1 + R2 + R3 is short by roughly 5-10x. R2 also needs its own
  calibration pass of 5000 episodes against the full grid.
- The allowed "fixes" in Sec. 8 (train 2x longer, |S| = 2048, 48 px) multiply this again.

**Fix.** Before the freeze, run a 10-minute throughput benchmark for one training step and one |S|-wide replay and put the
measured numbers in Sec. 10. Then restructure to fit: compute the replay loss on a region of interest around the keypoints
or on every third frame; or score in keypoint space (cheap) and decode pixels only for the final envelope, stating the
approximation; or reduce the decoder width (16) and the library (512) for the kill test; or coarse-to-fine screening of the
library (keypoint distance first, pixel replay for the surviving 5%). Whatever is chosen must be fixed in the frozen text
because it changes the score definition, and the scores define thresholds.

### BL-3. Kill-test logic can kill, or pass, for reasons unrelated to the idea (Sec. 8)

a) **No positive or negative control.** A first-run bug in a new calibration/evaluation pipeline produces K3 (<0.75) and
   kills the idea with no debugging round, while a coverage of 0.80 gets one. The band and the kills are inconsistent.
   Fix: make step 2 contingent on a control gate run first on the same evaluation script: R2 (sim-ISR, zero model error) must
   pass P1-P3 on the same splits (positive control), and a shuffled-anchor version must fail P1 (negative control). K2/K3
   apply only if the controls pass; otherwise "pipeline bug, not a kill".

b) **Model gate vs P2/P3 are mutually inconsistent.** The gate lets delta-bar be up to 25% of the readout range. Then
   P3 (width ratio type(ii)/type(i) >= 2) is nearly infeasible: ISR width on type (i) is at least 2 delta, on type (ii) at
   most R + 2 delta, so the ratio is bounded by about (R + 2 delta)/(2 delta) which is about 3 at the gate edge, and about 2 for
   any realistic partial null segment. K2 then fires because of the model, which the gate claims to treat as "inconclusive".
   Conversely P2 (Eff <= 1.5) passes vacuously when delta dominates, because Eff = W_ISR/(W_R2 + 2 delta-bar) and W_ISR >=
   2 delta_k. Fix: gate at delta-bar <= 10% of the readout range, and define P2 against W_R2 only (report both).

c) **Step 0 gate is ill-posed.** "Median R3 width on type (ii) >= 3x type (i)": on type (i) the noise-free identified set is a
   point, so the denominator is about 0 and the ratio is undefined or infinite. R3 "tolerance 1e-6 MSE on a 96x96 grid" also
   cannot return the set: no grid point is within 1e-6 of a noisy-free truth that lies between grid points, and the type (ii)
   null segment is only found if the true mu is exactly on the grid. Fix: define R3 by continuation (fix the identified
   coordinates at truth and scan the null coordinates analytically/finely), and gate on an absolute floor
   (e.g. R3 width on type (ii) >= 20% of the readout range and <= 1 px on type (i)).

d) **E1 starting geometry fails Step 0 badly (Monte-Carlo, 200k contexts, Sec. 6 values, frames at dt = 1/30 s).** Collision
   happens in 5.3% of contexts under P0 (and 4.9% under uniform), stop-before-B in 59%, still-moving-no-contact in 36%. The
   frozen design target is 35-65% collision. The gate will fail on the first pass and need a large retune (gap range and
   window length), after which the type mix, the readout ranges and the P1/P2 type frequencies all change. Do the retune
   before the freeze, on D_des, and put the tuned geometry in the frozen text. Related: with the stated kick speeds the
   centroid readout at r in [2.9, 4] varies by under about 2 px (y is roughly proportional to 1/(1 + r)), so the "extreme heavy"
   half of P1 has almost no readout signal.

e) **One training seed, no confidence rule.** The thresholds 0.75/0.85/0.10 are compared with point estimates on strata that can
   have about 100 contexts (SE about 0.03). Fix: require a Wilson lower bound for K3/PASS comparisons, and a minimum stratum size
   (as Sec. 9 already has, 150) in the kill test as well.

f) **K4 vs F6 conflict.** K4 says "do not write ISR" if B6 matches coverage and efficiency; F6 says that if B6 matches, drop
   one sentence and keep structure/probing/decisions. Choose one. I recommend K4 = "reframe, do not kill" unless B6 also
   matches structure (F4) and decisions (F9), which the kill test never measures.

g) **P4 and K1 use best-of-three baselines on one seed and one training prior**; with BL-1 the set changes and the margin
   (0.10) should be checked against baseline seed variance (at least 2 seeds of each baseline are cheap).

### BL-4. The headline claim "coverage survives same-support prior shift" is not supported by the stated theory or by the calibration design (Sec. 2.3, 3.3, 4 Thm 1(iii), 9)

a) **The design contradicts its own logic.** Sec. 3.3 says only the support enters: the library is thinned by farthest-point
   sampling to discard density. But calibration is on D_cal drawn from pi (90% at a point). Tail cells (where P1/P2 live) then
   get about 10% of 3000 = 300 episodes spread over 12 cells; with n_min = 40 they are merged first across strata and then with
   neighbouring clusters. The merged tail threshold mixes score laws (e.g. chi-square with different rank for type (i)
   and (ii), and model misfit that is much larger in sparsely trained regions), exactly where the test lives. Under P1,
   coverage is governed by omega, not by the 1 - alpha guarantee.

b) **omega is not estimated by the proposed diagnostic.** omega^s_k is a sup over theta, theta' in Theta_k and over t of
   |G_theta - G_theta'|. The proposed estimate is (90th - 10th percentile of episode-level coverage c_i-hat over J_c = 4 context
   trials) minus a binomial null. (i) With J_c = 4, c_i-hat takes five values; the percentile range at nominal 0.95 is
   dominated by binomial noise and cannot resolve a 0.05 effect. (ii) Episode-level heterogeneity includes anchor and ID-trial
   variation that is not theta-heterogeneity, so it is not G_theta. (iii) A percentile range is neither an upper nor a lower
   bound on a sup, and the sup over t is evaluated at one t. So "estimates the omega_k of Theorem 1(iii)" is false, and the
   Sec. 9 rule "observed drop within 0.03 of max omega-hat means Thm 1(iii) explains it" is unfounded. Also Theta_k is
   essentially all of Theta because the cell is a function of a noisy learned anchor (P(kappa = k | theta) > 0 for almost
   every theta), so omega^s_k is a sup over the whole parameter space and the bound is vacuous in practice (model misfit
   differs by orders of magnitude between the mode and the tails).

c) **F1 asks for coverage per simulator-certified stratum, which Thm 1 explicitly does not promise** ("not conditional on the
   simulator-certified context type"). Strata t(C) are learned proxies, not the certified types.

**Fix.**
1. Make support-flattened calibration the primary: calibrate on a theta-uniform (simulator study) or label-free
   inverse-density-weighted calibration set (deployable). This is what "only the support matters" requires, and it makes the
   within-cell conditional close to what any same-support test prior sees. Keep calibration-on-pi as an ablation.
2. Replace the sup-omega bound by the sharper standard one: |int G d(mu - nu)| <= TV(mu, nu) * osc_theta(G), with
   mu = pi'(.|k), nu = pi(.|k). It uses only the cell-weighted theta-range, is estimable in simulation (theta known), and
   reduces to zero under flattened calibration when the test prior is flat inside cells. State that this is the Mondrian
   specialisation of Barber, Candes, Ramdas, Tibshirani (2023, TV-based bound, verify) and Cauchois et al. (robust conformal,
   verify), not a new theorem.
3. Remove omega-hat as an "estimator of omega". Replace it by the directly measurable quantity: cell-wise coverage per true
   theta-bin in simulation (theta is known for evaluation), and report the largest deviation.
4. Either make the observable stratum t(C) include a pixel-observable event flag (B moved or not; ball bounced or not) so
   that "certified type" is partly an observable Mondrian category with an exact guarantee, or state that per-certified-stratum
   coverage in F1 is an empirical criterion with no theorem behind it. Do not write the claims table as if the theorem delivered it.

---

## SHOULD-FIX

### Mathematics (item 1)

S-1. **Prop. 1(b), point version is ill-posed.** The prior pi'(du, dv) = pi_u(du)[(1 - eps) nu_u(dv) + eps pi(dv | u)] with nu_u
specified only at u0 changes the kernel on a null set, so pi' = pi as a joint measure and "conditional coverage at C_0" is
unchanged almost everywhere. Only the marginal version (a measurable family V_0(u) on a positive-mass set of u) is meaningful.
Fix: state (b) on the event {u in N} for a neighbourhood N of positive mass, with U(C, q) missing V_0(u) for all u in N. The
hypothesis "u is a function of C" is also false under A3 (pixel noise): u is a function of the noise-free context only. Replace
by "p(u | C) concentrates" or work with the posterior mixture, which gives the same conclusion (the posterior of v given C is the
average of pi'(v | u) over p(u | C)).

S-2. **Prop. 1 is a one-line observation**; (c) restates it for method classes. It is fine as motivation (it is correctly marked
"classical core") but it should be a short proposition in the main text with the proof in the appendix and no claim of
technical depth. The "ensemble collapse" in (a) is a population-limit statement; finite ensembles do disagree through
initialisation, so the empirical statement is about magnitude, not zero.

S-3. **Thm 1 (i)/(ii)/(iv) are correct.** On the question asked: exchangeability is not broken by the anchor. The score is a
deterministic function of (the episode's ID trials, one context trial) for both calibration and test; the test value is never
computed, but the event s_0 <= tau_k is exactly "j*_0 in I(C_0)" because j*_0 is tested against its own cell's threshold, so
the rank argument goes through. Library, model, cells and strata are fixed before calibration (A5), and D_des is separate.
What the theorem delivers, and what the text should say in one place:
- the guarantee is for an unobservable latent (the anchor) and is conditional on an unobservable cell kappa_0 = (b(j*_0), t(C_0)),
  where b depends on privileged data of the test episode. A user cannot know which cell they are in, so the usable statement is
  the marginal one, sum_k P(kappa_0 = k) coverage_k, and under shift the cell weights change as well as the within-cell law;
- the target is the anchor defined by the encoder q applied to the test episode's (unobserved) ID trials. "The encoder never
  runs on the test context" is true only of q on the context; q still defines the coverage target, the library and the cells,
  so the guarantee is relative to q. If q merges directions that matter, validity survives (delta grows, Lemma 4) but tightness
  does not;
- coverage for y is obtained by a Bonferroni (union) split between "anchor in I" and "anchor residual <= delta". That is the
  textbook confidence-set-then-predict argument; any superset (for example I = S) is also valid. Thm 1 therefore says nothing
  about sizes. The paper's tightness claim has no theorem outside the exact affine model of Thm 2.

S-4. **Thm 1(iii) is correct as a bound but vacuous in practice** (BL-4b). The pointwise-in-theta claim E_cal[G_theta,k(tau_k)] >=
1 - alpha1 - omega is true but is the definition of omega. Status label should be "classical (TV/f-divergence-robust conformal),
specialised to Mondrian cells", not "[new, easy]".

S-5. **A7 is justified by the wrong theorem.** Sec. 5 says calibration on the uniform prior is "allowed by Theorem 1(i), since
only within-cell laws matter". Calibrating on pi_cal != pi_test is covered by (iii), exact only when the within-cell conditionals
agree. It is not exact for uniform vs pi inside a cell.

S-6. **Thm 2 is correct and classical.** Checks: relative score identity, chi-square_r pivot, truncation by Theta only makes the
set larger (s_Theta <= s_R^p), cylinder geometry, support function, and the (2n)^{1/4} versus chi-square_r half-width scaling
(slack of order sqrt(n)). Two edits: Rothenberg's "local identification iff the information matrix is nonsingular" needs that
theta_0 is a regular point (constant rank in a neighbourhood), which item 4 assumes but item 4's last sentence does not state;
and "set is empty with probability about alpha" for the absolute score deserves a remark. With n = 32^2 x 11 about 11k pixels,
the absolute-score set is about 12x wider than the relative one, so A2 is not an informative ablation; it is a demonstration of
a classical fact.

S-7. **Corollary of Lemma 3 is not proved.** Lemma 3 gives |s - s*| <= 2 eta for the same thresholds. R2 uses its own
anchors (nearest grid point to the true theta) and its own tau^{R2}_k, not tau_k +/- 2 eta. The inheritance of the Thm 2
geometry, and any statement "Eff is near 1", need the same cells, same anchors and a bound on |tau - tau*|. More importantly
eta is not small: the replay loss is in units of sigma^2 = 4e-4 per pixel over about 11k pixels, so a decoder with rms error
0.01 (half the noise level) contributes about 3000 sigma^2 of j-dependent misfit, far above any chi-square-scale threshold. The
thresholds will be calibrated to model misfit, not noise. Say so, and either score in a lower-dimensional space where eta is
controllable or accept that sets are defined by the model's own consistency.

S-8. **Lemma 4 and Lemma 3 are remarks.** Lemma 3 is the 1-Lipschitz property of a minimum; Lemma 4 is "merged states imply
irreducible residual". Fine as remarks. Lemma 4's "including contexts that identify theta exactly" needs the mass condition in each
stratum cell (b, t), since delta is calibrated per (b, t); and since e_i does not depend on the context beyond the anchor, delta
could be calibrated per b only, giving more data per cell.

S-9. **Probing (Sec. 3.4)**: after the probe the cell structure and the stratum statistic must be re-defined for the augmented
context and re-fitted on D_des; the text says only "thresholds calibrated with the same policy". Also the probe threshold
tau_pr = median of tau_k is arbitrary and untested; the version-space rule is classical (query-by-committee, optimal
experimental design), as the text says.

### Novelty (item 2)

S-10. **Positioning against the nearest literature.** The pieces:
- relative score s = L - min L over a parameter set: the criterion-function confidence set of Chernozhukov-Hong-Tamer (2007) and,
  for finite-sample exactness, Sign-Perturbed Sums (Campi-Weyer 2005, Csaji-Campi-Weyer 2015, both verify) and set-membership
  identification (Milanese-Vicino 1991, verify). None is cited in DESIGN.md or LITREVIEW.md;
- calibrated critical-value function over parameter space: LF2I/ACORE/Waldo/BFF (Dalmasso et al. 2020, 2021; Masserano et al.
  2023). These calibrate conditionally on theta using simulations at sampled theta, which is a stronger guarantee than
  ISR's cell-conditional one and makes the prior-shift term omega unnecessary;
- learned forward model as a likelihood surrogate, amortised posteriors for system identification of simulators: BayesSim
  (Ramos et al. 2019), neural posterior domain randomisation (Muratore et al. 2021), NLE/NRE-style inference (verify all);
- conformal under shift and for latent targets: Tibshirani et al. 2019, Podkopaev-Ramdas 2021, Barber et al. 2023, Cauchois et al.
  (verify);
- two-half meta-learning loss with a DeepSets encoder is the neural-process training recipe (conceded in Sec. 3.2).
What is new: (a) the anchored score, which replaces theta labels by a learned multi-trial descriptor to calibrate cell-wise
with exact finite-library coverage; (b) completeness training as a means to a label-free support anchor; (c) the
identifiability-stratified evaluation against exact identified sets for pixel world models. The honest classification of the
algorithm is "new combination, new domain, modest algorithmic novelty"; novelty rests on empirical results that the criteria
actually test (BL-1).

S-11. **"No simulator and no theta labels" overstates.** The labels are replaced by ID-trial descriptors from 6 designed
trials of the same episode (privileged calibration data), and the ID protocol is designed using knowledge of the parameter
bounds (e.g. a push that is guaranteed to collide for every theta). In real data neither is free. State "no parameter labels,
but multi-trial episodes with an excitation-complete protocol". Add ablation A9 = the same learned model with theta-labelled
cells (LF2I-style on the learned model) to measure what label-freeness costs, and an LF2I baseline with the learned model.

S-12. **Is "encoder never runs on the test context" coherent, an advantage, or a weakness?** Coherent for q only; E (the keypoint
encoder), f and D run on the context, and the replay itself is the inference. Advantages: the set is a likelihood-type
(prior-free) object rather than a prior-dependent amortised posterior, so Prop. 1 does not apply; no amortisation gap on the
parameter side. Weaknesses: (1) inference cost O(|S|) rollouts per context, which is the binding cost in BL-2 and a curse of
dimension (library size grows like epsilon^{-p}; p >= 4 is out); (2) it needs excitation-complete multi-trial training episodes;
(3) the guarantee is relative to the anchor defined by q on data that is never seen at test; (4) amortised range regression (B6,
corrected as in BL-1) can in principle give the same set in O(1). The paper should present this as a trade-off, not as a
structural advantage, and F6 is the only place where the trade-off is tested.

### Criteria (item 3)

S-13. **F1 is not passable by a valid method with high probability.** With strata of 150-300 contexts, SE at 0.90 is 0.017-0.025;
the 0.87 floor is 1.2-1.8 SE below nominal. The criterion applies to 3 environments x 4 priors x 3 strata = 36 cells. If the true
coverage is exactly 0.90, the probability that all 36 pass is below 10%; at 0.93 it is about 90%. ISR's union-bound split
(0.05 + 0.05) probably gives actual coverage about 0.93-0.96 under pi, but under shift it is unknown. Fix: require the Wilson
95% lower bound >= 0.85 (or an exact binomial test against 0.85), not a point estimate >= 0.87; report the number of cells
failing; keep "2 of 3 seeds" but note that test sets are shared across seeds, so pooled seeds are not independent evidence.

S-14. **Efficiency is never tested under shift.** F3/P2 are under P0 only. ISR can pass every criterion with very wide tail cells
(delta_k large where the model is under-trained), because coverage then holds through delta. Add F3 under P1/P2 and the
interval score (BL-1).

S-15. **Empty set never happens, and the full-range fallback is dead code.** With the relative score the argmin member has
s = 0 <= tau_{(b, t)} (tau >= 0 as an order statistic of non-negative scores), so I(C) is never empty. The "empty-set rate" metric
and the "return the full range" rule in Sec. 3.3/7.8 are inert. Out-of-support detection uses min_j L > tau_supp (Sec. 7.8)
only. Remove the fallback or define the flag consistently.

S-16. **F10 tests the wrong thing.** The width of an angle readout at frame 15 legitimately depends on L, because the dynamics
do (g/L). "Spearman |rho| <= 0.2 between L and W within strata" can fail for physical reasons. Compare with R2: Spearman between L
and W_ISR/(W_R2 + 2 delta-bar), or between L and (W_ISR - W_R2).

S-17. **F4/F8/F9 internal ambiguities.** F4 needs coordinates for the principal angle (it is not coordinate-invariant; use
standardised (log r, mu) with ranges given). F8 "probes needed to reach target" needs a cap for contexts that never reach it
(model error), and the EIG oracle needs a definition. F9 needs the cost function and A_q size.

S-18. **IG is not computable at test.** IG = width / (2 delta_kappa) uses the test cell kappa, which depends on the unobserved
anchor. Define IG with a computable denominator (e.g. median delta over cells of the members of I(C)).

S-19. **Freeze scope is mislabelled.** The header says "Sections 7 (kill test) and 8 (full-experiment criteria) are frozen",
but Section 7 is the metrics section, Section 8 the kill test, Section 9 the full criteria; the schedule says "freezes Sections
7-9". Make the header consistent (freeze 7, 8, 9 and the config) in the same commit.

S-20. **Training data used by ISR vs. query distribution.** Sec. 3.2 trains f only on the 6 ID trials. The E1 query (gap 0.05 m,
kick 1.2-2.0 m/s) is not described as one of the ID excitations, so ISR may be asked to extrapolate. Either include the query
design in the ID protocol or state that baselines and ISR train on identical trial types, and what those are.

S-21. **Library by farthest-point sampling is outlier-attracting.** Noisy encodings of training ID trials off the descriptor
manifold (d_phi = 4 for 2 parameters) are picked first. Add outlier trimming (k-NN distance filter) before FPS, or report
library quality (distance of library members to the manifold).

S-22. **Simultaneity over queries (Thm 1(ii)) needs counterfactual queries.** Calibrating delta on max over A_q requires y for
every a in A_q from the same initial state, which is only possible in simulation (stated as a convenience in 3.5). F9 therefore
cannot be reproduced on real data; say so, or calibrate on one randomly chosen action with a Bonferroni factor.

### IJCV fit (item 5) - see the dedicated section below.

---

## MINOR

M-1. R1/R2/R3 acronyms are defined late; add a one-line glossary at the top of Sec. 5.
M-2. Sec. 6, E1: "type (iii) identifies mu if A moves at least 3 frames" implies a partial 2-D null space in type (iii); the kill-test
   statement "E1 type ii has a 1-D null space" is then not exact for the union (ii) union (iii).
M-3. Sec. 3.3: cell merging order is "first across strata within a cluster, then nearest cluster centroid"; specify the loop until
   all cells reach n_min, the metric for "nearest", and tie-breaking.
M-4. Sec. 3.1: the decoder (three 3x3 convolutions, receptive field 7x7) cannot draw the E3 rod (a line of up to 0.8 m) between pivot
   and bob; add coordinate channels or a line renderer from two keypoints. In E3 the dynamics f has no explicit L input; state that
   L is carried by keypoint geometry.
M-5. Readout functional "horizontal centroid of the right-most blob" must be defined (threshold, connected components,
   behaviour when blobs touch after the collision), applied to blurry decoded frames and to noisy true frames. This is a bias source
   for ISR that the direct-regression baselines do not have.
M-6. Theorem 1(iv): the one-sided DKW-Massart bound is exp(-2 n t^2), so log(1/beta) is correct; add the 1/n_k rank term.
M-7. Sec. 5, R1: with 11k pixels at sigma = 0.02 the grid likelihood concentrates on one grid point for type (i) contexts; state
   that the ABC set there is degenerate and report effective sample size.
M-8. Strata size under P2 ("slippery"): type (ii) will be rare; the 150-context rule may remove it from every criterion.
M-9. Sec. 10: E4 render cost (37 ms/frame) and the optional status. Do not leave E4 optional (see IJCV).
M-10. LITREVIEW verification protocol: "Does not" claims for non-(A) rows come from titles and prior knowledge. The novelty
   statements about [21], [82], [100], [19], [68] must be re-checked against full texts before submission; note that [100] already
   reports a non-identifiable direction.

---

## Implementation ambiguities (item 4), each of which an implementer would have to guess

1. Exact ID-protocol distributions per scene (initial states, speeds, gaps for "two slide, two collide, two random"), and whether
   the training trials include the query design (S-20).
2. Action representation a_t: kick impulse at t = 0 only? zeros afterwards? scale/units; how E2's (v_x, v_y) and E3's torque pulse are
   fed to f.
3. Time index convention: 12 frames means o_0..o_11, T = 11 in the loss sum; "frame 11" readout; replay starts at z_1 = E(o_0, o_1).
4. Soft-argmax temperature, keypoint assignment in E2/E3, the Gaussian heatmap width parameterisation, and the static background.
5. How "standardised phi" is standardised for FPS, k-means and the anchor (statistics of D_tr? of S?).
6. FPS start point and metric; k-means initialisation and seeds; outlier handling (S-21).
7. Definition of the stratum statistic t(C): c_0 is the median anchor score on D_des; cut points of log|{j: s <= c_0}|; ties and the
   count-equal-1 case.
8. Cell-merge algorithm (M-3), and the rescaling of D_des expected counts to D_cal.
9. Readout functional on decoded frames; vector-readout normalisation scale; second-contact detection in E2 (M-5).
10. How the pixel-noise variance sigma^2 enters L when the decoder bias is larger than sigma (S-7); whether sigma-hat is a constant or
    a per-pixel map.
11. B-baselines: head architectures, pinball-loss details, MC-dropout locations, heteroscedastic head loss, the four tuning
    configurations, and the input of B5/B6 heads ("descriptor and query first-frame state": which state, in what units).
12. R2: number of theta-cells, anchor choice, whether the R2 prediction set includes its own delta; R3 tolerance and grid (BL-3c).
13. "Readout range over Theta" used in the gate and in the identifying/weak/non-identifying classification: over which prior and which
    query distribution, and whether it is a range or a 5-95 percentile.
14. Probe policy for calibration: which model chooses b* for calibration episodes, how the augmented-context cells are defined, and
    the definition of "target width" (median over what).
15. EIG oracle and the cost function for decisions (F8, F9).
16. Fisher information finite-difference step, quantisation handling, and the coordinates for the principal angle (S-17).
17. Teacher-forcing schedule (2k steps) for the 8k kill-test runs and for 20k full runs.
18. What "type (ii)" means in the kill test when a context is both "stops before B" and "still moving": the union in K1-K4 versus the
    separate types in Sec. 6.
19. Which of the J_c = 4 context trials is the "one used for the guarantee", and whether D_cal episodes whose context is an ID trial
    are excluded.
20. Parallelism: B2 members "4 at a time with one thread each" in the same hour as ISR training with 2 threads is more than 4 cores.

---

## IJCV fit (item 5)

As specified, a reviewer will see a statistics paper on 32-48 px renders of discs on a flat background. The vision components are a
small keypoint CNN and a 3-layer decoder; the pixel envelope is "reported, not used in pass/fail"; the real-video element is optional
and unmodelled; the readout is a hand-written pixel functional; and the baselines are not vision models. Since the call asks for a
"substantive CV advance", the following minimal changes are, in my order of value:

1. **Make E4 (MuJoCo, rendered, textured, perspective, 64-96 px) a pre-registered fourth environment in the frozen criteria**, with
   F1, F2, F3 and F4-style criteria evaluated at the state-level oracle (R2 at state level is acceptable if labelled "approximate"). A
   conditional "only if F1-F5 hold on E1-E3" is a garden-of-forking-paths invitation and weakens the claim.
2. **Promote the pixel-space output to a primary result.** Define pixel-envelope coverage (fraction of true frame pixels inside the
   calibrated per-pixel envelope), sharpness (envelope area), and a hallucination score (IG) evaluated as a detector: AUROC of IG for
   "predicted frame is far from the true frame" on non-identifying vs identifying clips. Show figures of which pixels are
   unidentified (the envelope between two rollouts that differ along the null direction). This is the visual content IJCV reviewers will look for.
3. **Add a real or public multi-trial video evaluation.** CoPhy (BlocktowerCF, BallsCF, CollisionCF, [92]) and ComPhy [70] have episodes
   with shared hidden confounders (mass, friction); they are the natural public testbeds for "same theta, several trials". Failing that,
   record about 50 episodes of two real pucks on a table with a swapped mass and compute ISR sets from camera video, even at low
   resolution. State the excitation-complete protocol requirement as an assumption.
4. **Run the head on frozen foundation features** (V-JEPA 2 / DINO-WM latents [12,15,16]) in place of the toy encoder, on Colab, for at
   least E1/E4: this shows ISR is a calibration head over a vision backbone, not a toy encoder trick.
5. **Add a generative-video baseline family** (a small diffusion world model in the style of DIAMOND [4], with sampling-based
   intervals) so that the "uncertainty for video world models" comparison involves the model class the literature review discusses.
6. **Reframe the title/abstract** around the vision-side question ("what do these pixels not reveal about the physics?") with the
   statistics as the instrument, and lead the contributions with the identifiability-stratified evaluation of pixel world models.

Probability estimate (judgement, not computed): with the present design, about 40-50% chance of being read as a statistics paper;
with items 1-3 done and passing, about 20%.

---

## Summary table of the answer to the explicit questions

| Question | Answer |
|---|---|
| Is Prop. 1 true? | Yes in spirit; the point version of (b) is ill-posed and "u function of C" fails under pixel noise; fix to the marginal/neighbourhood form (S-1). B6 as specified (0.5/99.5%) falls under (c); the claim that B6 escapes is wrong (BL-1d). |
| Thm 1 (i), (ii), (iv)? | True and proofs valid; exchangeability is not broken by the anchor. The guarantee is for an unobservable latent anchor and an unobservable cell. |
| Thm 1 (iii) with omega? | True as a bound; sup-omega over Theta_k is nearly vacuous; omega-hat does not estimate it; label should be "classical specialisation" (BL-4, S-4). |
| Thm 2? | True, classical; truncation only helps coverage; fix Rothenberg's regularity (S-6). |
| Lemma 3, Lemma 4? | True, short remarks. Corollary of Lemma 3 not proved as stated (S-7). |
| Anything classical labelled new? | Thm 1(iii), the Lemma 3 corollary, Prop. 1 WM corollary (trivial); Lemma 3/4 are remarks. |
| Novel versus ABC/LF2I/CHT/conformal/NP? | A recombination; new parts are anchored label-free calibration, completeness training for a support anchor, stratified evaluation. Missing citations: CHT confidence sets are cited, SPS, set-membership ID, BayesSim, scenario approach are not (S-10). |
| Kill/full criteria mechanical? | Mostly mechanical; several contain undefined quantities (R3, IG, readout functional) and inconsistent gates (BL-3). |
| Can criteria pass trivially or fail unrelatedly? | Yes: P2 passes vacuously when delta dominates; P3 is infeasible near the gate; F1 fails for valid methods by sampling noise; K1/F2 pass by construction of the prior; K3 can fire on a bug. |
| Baselines fair? | No (BL-1). |
| Achievable in compute? | No, off by roughly 5-30x for pixel replay; kill-test geometry also fails its own Step 0 target (BL-2, BL-3d). |
