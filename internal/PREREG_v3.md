# PREREG v3: certificate under context shift, and confirmation of the centre rule

Status: fixed before any run of this round. Base: `internal/THEORY_v2.md` at 0b5453f (frozen; not edited) and the
results of round 2 in `results/paper/PI.md` at d63e202. Everything here is new; nothing in round 2 is re-labelled.

## 0. Why this round

Round 2 failed S7 and S9. The identified reuse risk was 2 to 6 % below the measured one. The diagnostic that used
the evaluation population's own context marginals halved the gap. This round decides between two readings:

1. The certificate is valid for its stated target (Section 1.2 of THEORY_v2: bin risk under the **factual**
   context law of the bin), and the failure comes from evaluating it under a different context law.
2. The certificate is biased for its own target.

Round 2 also found that the deterministic centre rule (`pi_centre`, the minimax-regret rule of Thm 5) beats the
mean single restart by 4 to 9 points. That is outside the pre-specified S4 band, so it was a failed prediction,
not a finding. This round tests it on fresh data.

## 1. Methods added (code: new module `cwk/pi_shift.py`; no change to `cwk/pid.py` semantics)

**F1 (target alignment by context reweighting).**
- **Stated target.** The certificate targets `R_b^Q(L)`: the bin risk under the query context law `Q`, taken here
  as the contexts of the evaluation population. Contexts only; no evaluation outcome is used anywhere in F1.
- **Weights.** Within each bin, a logistic regression separates fold-C contexts (label 0) from evaluation query
  contexts (label 1).
  - Features: the context vector the bin labeler uses, standardised.
  - Fit: L2 penalty, C = 1, `sklearn` lbfgs.
  - `w = p/(1-p) * n0/n1`, clipped at 20, self-normalised within the bin.
- **Weighted moments.** The fold-C moment regression and the Prop 6 functional `theta^` are computed with these
  weights. The se is an episode-clustered sandwich that includes the weights, with no correction for estimating
  them; the report says so.
- **Rule and set.** The rule `L` and `Y` are taken from fold B, as before (unweighted).
- **Variant F1B.** Fold B is reweighted the same way before the set and the rule are computed. This is reported
  as a variant, not as a criterion.
- **Effective sample size.** Report `n_eff = (sum w)^2 / sum w^2` per bin.

**F2 (detectable-misfit allowance; Prop 9).**
- **Action cells.** On fold C, per bin, split the actions into 9 cells: tertiles of `x_1` by tertiles of `x_2`.
- **Misfit.** `r_b` = cell-size-weighted mean of `|| E^_C[rho rho^T | cell] - T^(cell) ||_F`, where `T^(cell)`
  is the basis fit evaluated at the cell's mean `psi psi^T`. Subtract its noise level, estimated with 200
  within-cell episode permutations (mean of the permuted statistic), and take the positive part.
- **Loading-scale misfit.** `eps^_b = -g + sqrt(g^2 + r_b)`, with `g = max_a || G_psi(a) ||_F` at the nearest
  completable matrix.
- **Inflation.** The F1 upper bound is inflated by (6.2) with `eps = eps^_b`, applied to the square root of the
  signal part.
- **Coverage limit.** This covers only misfit that shows in factual moments. By Thm 7, undetectable misfit is not
  covered; the report says so.

**F3 (same mean predictor).** In P-cert, the measured risk on the evaluation population uses exactly the `mu^`
fitted on fold A that produced the fold-C residuals. Assert this in code and log a hash of the predictor's
parameters.

**Measured-risk noise (evaluation rule, fixed now).**
- **Strict.** A triple (cell, seed, bin) is covered strictly if `UCB >= measured`.
- **Noise-aware (primary).** It is covered noise-aware if `(measured - UCB)/se_meas <= 1.645`. Here `se_meas` is
  the parent-clustered standard error of the measured risk on the evaluation population; parents are the
  resampling unit. This is primary because the measured risk is an estimate of the population target with its own
  error. With 64 draws and few parents in a bin, a tight correct bound would fail the strict test about half the
  time.
- **Reporting.** Both are reported.

## 2. Experiments

**H1 (certificate on the round-2 G5 and G3 data).** Recompute P-cert for all round-2 (cell, seed) units with F1,
F1+F2, F1B and F3. Fits and data are reused from the cache. Rules: `pi_minimax`, `pi_centre`, `pi_lsym`, reuse,
blind, `hh_lift`.
- **Upper bound.** For non-minimax rules use the Prop 6 bound with `Y` from (4.3) at the rule. For `pi_centre`,
  `Y` = the dual certificate of `max_{S^_eta} R(L_c; .)`.
- **Ranking claim (one-sided).** Reuse is certified worse than the PI rule when the fold-C 95 % lower bound of the
  reuse risk exceeds the fold-C 95 % upper bound of the PI rule. A Bonferroni split (2.5 % each) keeps the joint
  level at 95 %.

**H2 (S7 redone).** Identified reuse risk computed under F1 weights on fold B moments, against the 2000-resample
parent bootstrap interval of the measured reuse risk. Same cells and seeds as round 2.

**H3 (fresh-data confirmation of the centre rule).**
- **Cells.** `GROT_E2o_rep`, `GROT_E2o_off_rep`, `GROT_E2o_weak_rep`, `GROT_E1o_rep`. Each is `grot_cell(...)` with
  `seed_offset = 1_000_000`, so collection, evaluation and development data are all new. Everything else matches
  round 2.
- **Seeds and protocol.** Fit seeds 0 to 4, with protocol P-acc exactly as in round 2.
- **Arms.** `rr_learned`, `hh_global`, `hh_binned_nug`, `hh_single[1..20]`, `pi_minimax`, `pi_centre`, `pi_lsym`,
  `oracle_kernel*`, `oracle_kernel_lm*`.
- **P-cert.** Run P-cert with F1+F3 for the same seeds.

**H4 (synthetic shift, G6 extension).**
- **Worlds and rules.** G6 worlds full rank and rank 3, `n ∈ {4000, 20000}`, 500 replications. Rules: plug-in
  minimax, centre, and the BLUP of an extreme lift.
- **Context dependence.** A scalar context `h ~ N(0,1)` scales the loading: `G(h) = (1 + 0.5 h) G_0`.
- **Laws.** The factual law is `N(0,1)`; the query law is `N(0.75, 1)`.
- **Target and comparison.** The target is the risk under the query law. Compare unweighted against F1 coverage.

## 3. Criteria (fixed now)

* **V1 (S7 under F1).** On every GROT cell, the F1-identified reuse risk lies inside the bootstrap interval in at
  least 4 of 5 seeds.
* **V2 (certificate, primary).** F1+F3 noise-aware coverage of the `pi_minimax` and the `pi_centre` upper bounds
  is at least 0.90, pooled over (cell, seed, bin) of the round-2 GROT units. It is also reported separately for
  the round-2 G3 units and the H3 units.
* **V3 (certificate with misfit allowance).** F1+F2+F3 noise-aware coverage is at least 0.90 on the round-2 G3
  units, which include the misfit-prone MIS cells.
* **V4 (not vacuous).** The median ratio of the F1+F3 upper bound to the measured risk is at most 1.30 for
  `pi_centre` on the GROT units.
* **V5 (certified ranking).** On the no-offset GROT cells (round 2 and H3), reuse is certified worse than
  `pi_centre` in at least 80 % of (cell, seed) pairs, with risks aggregated over bins (query-weighted).
* **V6 (centre rule, confirmation).** On every H3 cell, with transport share, P-acc, means over 5 seeds:
  - (a) `pi_centre` minus the mean `hh_single` is at least +2;
  - (b) `pi_centre` minus `hh_binned_nug` is at least -1;
  - (c) the seed sd of `pi_centre` is at most 1.5;
  - (d) `pi_centre` minus the worst `hh_single` is at least 20 on the no-offset cells and at least 5 on the
    offset cells.
* **V7 (synthetic).** F1 coverage is at least 0.93 in every H4 (world, rule, n) cell. Unweighted coverage is
  reported; the expectation, not a criterion, is that it falls below 0.93 in at least one cell.

**Interpretation fixed now.**
- **Reading 1 holds** if V1, V2 and V7 pass. Round-2 S7/S9 then failed because of target misalignment, and the
  paper states the certificate with an explicit query law.
- **Reading 2 holds** if V7 passes and V2 fails. The certificate is then wrong for the real cells for a reason
  other than context shift, and the paper keeps it only as a synthetic-validity result. It does not claim
  certification on the real cells.
- **V6 decides the centre-rule claim.** If V6 passes, the paper may claim that the regret rule matches or beats a
  typical restart and the shipped HH rule, deterministically. If V6 fails, it claims only determinism and the
  worst-case gain.
- **Minimax rule.** It is reported as the conservative rule. No eta retuning is done in this round.

## 4. Reporting

Write `results/paper/PI3.md` and `results/paper/PI3.json` (generated by `experiments/paper_pi3report.py`), with a
V1 to V7 verdict table labelled "pre-specified in internal/PREREG_v3.md". Any departure is reported as a
departure. Raw files go to `results/paper/raw/pi3_*`.
