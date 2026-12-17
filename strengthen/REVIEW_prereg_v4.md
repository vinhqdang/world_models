# Referee report on PREREG_v4 (strengthened counterfactual-transport paper, target: Statistics and Computing)

Reviewer role: hard, fair, before any confirmatory run. Read in full: `PREREG_v4.md`, `PLAN.md`, `out/w1_results.md`,
`out/w2_results.md`, `out/w3_results.md`, `out/w3s_results.txt`, `out/w2_run.log`, `scripts/decide_v4.py`,
`scripts/test_decide_v4.py`, `scripts/w2_g2f.py` (to check what the go/no-go actually computed), `DATA_LICENCE.md`,
`internal/SUBMISSION.md`, and the related-work and provenance table of `paper_ml/main.tex`. I did not run anything.
`genkd.py` does not exist yet, which is consistent with "written before any v4 run".

**Verdict: FREEZE AFTER FIXES.** Fix the 3 blocking items and the serious items marked "before freeze".
The design is honest and the decision logic is mechanical. The weak points are what the gates measure, a few thresholds
sitting just beside the go/no-go numbers, and a real-data arm design that a plant-breeding referee will take apart.
Details follow.

---

## 1. Theory G1–G5

I re-derived the main identities by hand.

**Correct as stated**
- G1.2: the null direction `(−E_00⊗Z, Z)` under unknown noise is correct, because `φ_0 ≡ 1`.
- G1.4: the examples are fine in substance (but see A-1 for notation).
- G2.1: the risk change `−tr Z − 2⟨L, V X Uᵀ⟩` is correct. The quadratic terms cancel exactly as claimed, using
  `UXUᵀ = −Z` on the support and `a' ∈ supp`.
- G2.2: the subspace `𝓛_id` follows. The q = 1 check `sym L = I/2` follows (`−tr Z + 2⟨L, Z⟩ = 0`).
- G2.3: L_id does not depend on which centre is used. The change along `ker D` is independent of the base point,
  so the argmin over `𝓛_id` is the same at every point of the affine solution set.
- G2.5: the Lagrangian is right, including the `tr(L N_lb Lᵀ)` constant and the two LMIs.
- G2.6: the Schur forms are right. Sion applies because R is convex in L and linear in (Γ, N), and 𝒮 is compact.
  Compactness holds because `∫UᵀU ≻ 0` bounds Γ.
- G5: unbiasedness under a known design, weak duality, and the nonnegative supermartingale with Ville's inequality.
  Upper-boundedness is indeed what an upper confidence bound needs.

**Problems**
- **G2.3, "best identified-risk rule".** It is best only among rules whose risk is identified. L_id can have a
  worst-case risk well above the minimax rule's. The paper must not describe it as "the" optimal rule, and the label
  "primary" for L_id in simulators, against PI-UN (minimax) in G2F, is an arm-switching problem (S-9).
- **G1.3 (converse).** The condition "relative-interior point whose cone directions span ker D ∩ (𝒮−𝒮)" is vague.
  Strict feasibility (`Γ ≻ 0`, `N ≻ N_lb`) gives it directly. If the true Γ is low-rank, then 𝒮 may have empty interior
  and PSD constraints identify *more* than range(D*). Low-rank Γ is typical of the GROT and dm_control cells
  (one or two drivers). In that case the converse fails and `𝓛_id` (computed from ker D) is only sufficient, not
  necessary. State this. (Sufficiency is what the certificate needs, so no result is wrong, but "iff" statements must be
  conditioned.)
- **G2.6 is a per-pair minimax.** Each pair (a, a') has its own worst-case Γ. The real world has one Γ. Per-pair minimax
  is therefore more conservative than a rule minimax over a family of pairs. This is fine, but say it. It is also one
  reason PI-UN may sit near blind on G2F.
- **G4(ii) is not a proof.** "Symmetric functions vanishing on the diagonal are dense, so blind is minimax for a
  universal kernel" holds only for the unrestricted class of PSD kernels with prescribed diagonal. For smoothness-restricted
  RKHS or Lipschitz classes, nearby actions *are* informative and reuse helps. State the proposition for the
  unrestricted class and say what is open for smooth classes.
- **G4(i).** "Support functions non-decreasing in q" needs nested bases. "dim ker D ~ q²d²/4" holds under A1 only.
  Both should say so.
- **G5, a.s. bound.** The theorem assumes `g_i ≤ hi` almost surely, but section 5 sets `hi = B²·max λ_max` with
  `B = 1.2 max‖ρ‖` estimated on fold B. Zero exceedances in 131 080 points is evidence, not a guarantee, so the label
  "valid finite-sample certificate" overclaims unless hi comes from a deterministic bound (S-5).
- **G5, model assumption.** Validity is conditional on the model being exactly right: the loading lies in span(φ) and
  (Γ, N) ∈ 𝒮, so that weak duality applies. State this as an assumption of the theorem and test misspecification
  explicitly (the dm_control cells do this only incidentally).
- **G3 (nonlinear in ξ).** It is correct, and trivial: any second-moment method ignores the law of b. It must be
  presented as a remark, not a contribution. The real scope limit stays: the loading is linear in a finite feature
  basis of the action.
- **Gate T0 tolerances.** (b) asks for constancy to 1e-6 relative across extremisers on the boundary of 𝒮. Interior-point
  solutions on the boundary of a spectrahedron will not reliably reach 1e-6. A solver-accuracy failure would trigger
  HOLD and read as a theory failure. Use 1e-4 for (b) and (c), and keep the exact-algebra checks (a), (d), (f) at tight
  tolerances.

**Is anything classical presented as new?**
`main.tex` already tags the classical items [C] (Poor 1980, Verdú–Poor 1984, Kassam–Poor 1985, Eldar et al. 2004/05/08,
Manski, Stoye, Aronow–Green–Lee) and cites Hildreth–Houck/Swamy. PREREG_v4 itself still wording-wise lists as "contributions":
- "sharp risk intervals, range(D*) certificates, identified-risk subspace, minimax rule. Each is an SDP or a closed
  form". These are Lagrangian duality plus robust Wiener/minimax-regret SDP, classical.
- "partial identification is governed by ker D". This is linear algebra on the moment map, the same structure as
  non-identification of random-coefficient covariances (Hildreth–Houck) and Fréchet/Neyman cross-world non-identification.
- The betting certificate is the Waudby-Smith–Ramdas construction. Their paper is not in `refs.bib`. Also verify the
  year: the JRSSB version is 2024, not 2023.
- Missing precedents a stats referee will name: Donoho (1994) and Juditsky–Nemirovski (convex-programming minimax linear
  estimators), Fan and Park / Heckman–Smith–Clements (bounds on joint counterfactual distributions), Tamer (2010) and
  Molinari (2020) on partially identified sets, PSD-completion (Grone et al., Bakonyi–Woerdeman), and Ben-Tal–Nemirovski
  robust SDP.

What *is* new and defensible, in my reading: the kernel of the factual map for arbitrary feature bases including the
A1-failure case (ker D beyond the τ-odd part), the observation that under unknown noise the intercept direction creates
a null space `(−E_00⊗Z, Z)`, the identified-risk rule subspace, and the combination (identification ⇒ SDP bound ⇒
exactly-valid certificate) for transport. That is a modest but real contribution. A Statistics and Computing referee
will accept "a computational framework with software and an application", and will reject "new theory".
The paper's first page must say this, and the contributions list must be demoted accordingly (S-1).

---

## 2. Does the plan answer the two editors?

| Complaint | What v4 does | Residual risk (where a referee says "same problem") |
|---|---|---|
| Narrow linear setting | G1–G3 generalise to any finite feature basis, A1 failure, nonlinear-in-ξ | Rules are still linear, the loading is still finite-dimensional in a, and G4 itself says rich or universal bases are out. G3 is trivial. A referee reads this as the same linear random-coefficient setting with a better theorem. The plan also *excludes* rich bases from all claims. The fix has to be in framing (S-1) and in the real-data/natural cells actually stressing misspecification. |
| Gains concentrated in a few simulated cells | G2F, 4 dm_control cells, 8 GROT cells | The GROT cells are the old cell definitions with new seeds, and the plan admits it. The dm_control cells are author-built (MD, GO), and gear and mass multipliers acting on a constant command are close to linear in x, which favours basis (1, x). "Natural" is overstated (S-8). The real-data arm is the only independent evidence, and it is the arm most likely to fail (B-1, S-2). Earlier results: new rules at best tie the Hildreth–Houck predictor and the zero-skew completion, and v4 explicitly gives up claiming otherwise. |
| Bounds short of coverage | Switch to an exchangeable betting certificate, C1 gate | C1 is almost vacuous (B-3). BET covered 280/280 in the go/no-go, so the gate passes by construction, and the tightness claim is where a referee will push (synthetic ratios 3.8–66 at n ≤ 1000; hi/measured ≈ 380). No finite-sample certificate on real data (design unknown). |
| Limited evidence of applicability/reliability | Real benchmark + dm_control + certificate | See S-2 to S-4: G2F is a handicapped version of a standard plant-breeding problem, and the "factual-only" restriction is imposed. |

The honest summary: v4 answers the *coverage* complaint (validly, but loosely), partly answers *breadth*, and only
re-frames *scope*. Under outcome NARROW (G2F fails), the submission is close to the ML paper, and Statistics and
Computing is *not* a safe destination (see section 5 and S-10).

---

## 3. G2F design

### The A1 violation
Confirmed from `w2_g2f.py`: `psi = (1, m, s)` with `s ∈ {±1}`, so `s² = 1 = φ_0²`, and `pid.moment_regression` used
a ridge, which pins the min-norm split of Γ_00 vs Γ_ss. Consequences:
- The go/no-go shares for L_sym and zc (50.5 etc.), "oracle inside" (R4) and the width (0.36–0.48) were computed with
  an arbitrary pin of an unidentified quantity. They carry no evidential weight for v4. The plan correctly says so.
  But `PLAN.md` still lists them as "GO" evidence, and the decision to use S&C partly rests on them. Treat them as void.
- Under **unknown noise** the kernel is larger still: `(−E_00⊗Z, Z)` plus `E_00 − E_ss`. PI-UN will be pushed
  toward a hedge between reuse and blind. The prereg predicts "may be conservative, close to blind" and accepts it.
  That is honest, but it means the primary test has no demonstrated power. There is no calculation or pilot of what
  share PI-UN can reach (S-2).
- The choice `s ∈ {±1}` is a design choice (a plant-breeding referee would not code a tester this way); the basis `(1, m)`
  satisfies A1. As designed, the *primary* real-data test combines two unidentifiability sources. If you want a real-data
  instance of the A1 failure, make it a *secondary* arm. Make the primary the A1-valid basis, or pre-register both and
  declare now which is primary. (Choosing after seeing the data would be a deviation. The go/no-go numbers are void
  anyway, so choosing now is not data-dependent.)

### "Factual-only" on a dataset with cross-hybrid data
Not credible as a *practical* test: the privileged oracle is just the standard method (reaction-norm / BLUP across
hybrids within environments), and PI-UN is at best ~10 share points below it. A breeding referee will say "you handicapped
yourself on data that contain the answer". Needed:
- State the restriction as a benchmark device in the abstract, not buried: it measures how much cross-action coupling
  second moments recover. Report the oracle in the same table as the primary result (not a separate table) so the
  gap is visible.
- Identify a genuinely factual-only real setting, or say plainly that none is available in the paper.
- Add a cold-start variant (new hybrids a' never seen in training environments) as a pre-registered secondary: it is
  the one G2F scenario where cross-products truly do not exist for the target.

### Leakage and independence
- **Fold leakage.** Environments = location × year. Random environment folds put other years of the *same location*
  (soil, management) and other locations of the *same year* (weather) in training. μ(a) and the moment regression see
  them. This is mild for second-moment rules, but the claim "new environments" is then optimistic. LOYO (secondary, only
  gates a claim) covers year but not location. Fix: add leave-one-location-out as a second robustness scheme and
  report; cluster the bootstrap by location and year, not environment (S-3).
- **Assignment not independent of disturbance (A4).** Hybrids are entered by programme and region, so m and s correlate
  with environment type. Pooled `E[ρρᵀ | a]` then mixes environment composition with hybrid loading. This violates the
  random-design assumption that the certificate and the moment regression rely on. Add a diagnostic (distribution of m, s
  across region/year bins) and a region/year-stratified moment regression as sensitivity (S-3).
- **Pair-level noise floor.** `R_floor = tr N_rep / n_plots(a')` treats outside-basis hybrid-specific GxE of a' as zero.
  It is part of the target's variance but not part of the floor. Shares are thereby compressed and thresholds such as
  "share ≥ 5" are not interpretable across the oracle gap. State it, and report absolute risks next to shares.
- **Environment heteroscedasticity.** One pooled Γ across environments whose yield variance differs by large factors
  is the same issue; standardising by the global training sd does not remove it.

### Baselines: strong and fairly tuned?
No. A plant-breeding referee will name these and the plan includes few of them:
1. **Shrunk reuse (scalar empirical-Bayes factor)**: basis `(1)` with known N_rep, equivalent to ρ̂ = c·ρ_a. This is the
   obvious factual-only competitor, and the minimal "transport" version. It is *not* an arm. The arm "KN L_id" uses
   the full basis `(1, m, s)`, so the contribution of the features cannot be separated from the contribution of shrinkage.
   Reuse (c = 1) is the strawman. Add arm `shrunk_reuse` (BLUP of the common environment effect) and make H_G1 a
   comparison against *it* (and report vs plain reuse). This can change the headline sign (S-2).
2. **Environmental-covariate models** (factorial regression, Jarquín et al. reaction norms): `ec_ridge` predicts only an
   environment-mean residual. Plant breeders would use covariate × hybrid interactions. It is secondary and droppable.
   If a referee's field is GxE prediction, this should be at least a pre-registered *reported* arm with a stated
   fair tuning budget.
3. **Factor-analytic mixed models, AMMI, GGE**: these require cross-hybrid data, so they are the oracle's family. Name
   the oracle as "FA/BLUP-type" and cite Smith et al. 2001 and Finlay–Wilkinson. The oracle is a free-Γ least-squares
   fit in the same basis; "oracle share" thus also measures basis adequacy.
4. **Matrix completion** across environments × hybrids: same family; one sentence on why it is out of scope.
5. **HH**: restarts and best-of-k are tuned with the same budget as PI-UN's η? Fix: state the η and rank budget of every
   arm in the prereg table.
6. Tuning budget parity: α in `ec_ridge` has a 5-fold CV; PI-UN has no tuned parameters except η (a deterministic bound).
   Fine, but say so.

### Multiplicity
- Family {H_G1, H_G2, H_G3} with Holm at 0.05 over 3 is conservative for the label: H_G3 (HH non-inferiority) does
  not gate G_primary but takes α/3 away from H_G1 and H_G2. Use gatekeeping: Holm over {H_G1, H_G2} for the label, and
  H_G3 tested only if both reject, at α = 0.05. That is more powerful with no inflation (S-6).
- The count criteria (G_R1, G_P1, G_P2) are conjuncts, so they cannot inflate type I error.
- Two trait pairs, 3 split schemes, ~12 arms: only pair 1 / 25 folds gates. This is acceptable if the paper states
  explicitly that every other number is descriptive.
- Fold counts are not independent: 5 repetitions re-test the same environments in different splits. "≥ 20/25 folds"
  is a descriptive stability statement; do not describe it as 25 independent trials.
- Inference unit: p = max over 5 repetitions is valid but conservative. The recentred bootstrap formula is right
  (`Δ*−Δ ≤ Δ_obs`, H0: Δ ≥ 0). It conditions on the fitted rule and ignores training-set variability. State that.

### Thresholds with suspicious margins (set after seeing go/no-go numbers)
| Constant | Value | Go/no-go value | Comment |
|---|---|---|---|
| `W1_N2_GAIN` + N2 rule | reuse + 5 in all worlds | NL2, rff6 CV: 84.4 vs reuse 79.2 = **+5.2** | 0.2 margin. (v4 CV now includes poly bases, where NL2 gives ≈ 89, so the old number is moot. But the threshold is clearly tuned to the old pass.) |
| `G_MEAN_GAIN_REUSE` | 2.0 | L_sym − reuse per split [1.5, 4.3, 2.0, 9.3, 8.0] | Two of five splits at 1.5 and 2.0. A threshold at the lower quartile of go/no-go numbers. Those numbers were for a different rule (known noise, pinned split), so PI-UN may well fall under it. |
| `G_SHARE_MIN` | 5 | L_sym shares 29–51 | Not a margin problem for the old rule, but for PI-UN (hedge) it may be near 0–10, the zone of the threshold. Not data-selected, but uninformed. |
| `C_CLT` | 0.93 | CLT pooled 0.939 | 0.9 point under the observed value, with a binomial se ≈ 1.4 points on 280 bounds. Pass probability ≈ 0.7 at the go/no-go truth. Fine as a *claim-only* criterion, but it looks like a threshold placed just below what was seen. |
| `C_TIGHT` | 2.0 | L_sym ratio 1.74 | 13 % margin. Passing on GROT/dm cells, while synthetic ratios at n = 200–1000 are 3.8–66, so the claim "within a factor 2" is true only at n_C ≈ 4000 on these cells. |
| `W1_GEN_N_TOL` | 0.05 | NL3b gave 3.8 % (per seed 0.1/4.0/7.2) | Chosen just above 3.8 %. Mean of per-seed abs error with seed sd ≈ 4 points: pass probability roughly 0.6–0.7, and it affects no label or claim (see section 5). |
| `W1_N_TOL` | 0.03 | 3.8 % | Unchanged, honest, and expected to fail again with probability ≈ 0.6. The plan handles it through the slope window. |
| `W1_POP_TOL` | 0.01 | n/a | Gates HOLD. The truth by 2·10⁵ draws per pair has relative MC noise of order 0.3–1 % per pair (heavier tails for NL3/NL4). The gate sits inside the MC noise, so a false HOLD is possible. Compute the MC se analytically and set the gate at ≥ 3 se, or use common random numbers (S-7). |
| `D_HH_MARGIN` | −2 | NL3b L_sym 96.8 vs HH 97.1 | Matches the earlier gap. Claim-only. |

Thresholds `G_ORACLE_MIN` (10 vs 42–61) and `D_ORACLE_MIN` are not tuned; they are also nearly uninformative (always pass).

---

## 4. dm_control design, certificate criteria, and the 3.8 % test

### dm_control
- The constant command over 10 control steps plus bounded ctrlrange (clipping) make `y(x)` nearly linear in x for gear
  and mass perturbations. Basis (1, x₁, x₂) is then almost exactly right, which favours the method. The cells are
  author-built perturbation families, not "natural disturbances" (S-8). Rename them "simulated parameter-shift cells" and
  say so. Add one cell where the gain is nonlinear in x (e.g. longer horizon, contact).
- μ(H, x) is an MLP with its own approximation error. Its error is a deterministic function of (H, x), not noise, so
  "N = 0 known" is false in effect. The error enters ρ as a context-dependent disturbance that violates E[b | H] = 0. State
  the MLP residual level on fold B (reported) and consider fitting μ on fold A with a larger network or checking
  `N_unknown` rules.
- The "one bin" pooling over H is justified only because x is independent of H and R is linear in Γ. State it; it does not
  hold for the certificate if the evaluation context law differs (it is exchangeable by design here).
- Ambiguities that change results: is the actuator bias added before or after clipping to ctrlrange; are link inertias
  scaled with mass; which `y` for each domain; physics timestep vs control step (the "60–100 µs per control step" figure
  looks like a physics step, not a Python `env.step`) (A-6 to A-9).

### Certificate criteria C1–C3
- **C1 is a near-tautology.** BET covers 280/280 and synthetic BET coverage is 1.000 in all 18 cells. C1 therefore passes
  unless a bug occurs. Its thresholds (0.95/0.90/0.90/0.94) are far from the operating point. That is fine as a
  *validity* test, but then FULL/NARROW should not hinge on it as if it were evidence about reliability. The real
  reliability question is tightness, which C2 only covers as a claim.
- The weak-duality bound requires that (Γ, N) ∈ 𝒮. The synthetic check and GROT cells are in-model. Misspecified
  loadings appear only in dm_control and NL4. Add a pre-registered misspecified synthetic world (the loading *not* in
  span φ) and report coverage; if C1 fails there it is a finding, not a gate.
- **C2 scope.** Median ratio for L_id ≤ 2.0 pooled over units at n_C ≈ 4000. Synthetic ratios are 1.4–66 depending
  on n. The claim string "certificate within a factor 2 for the identified-risk rule (median)" must carry n_C and the
  family, otherwise it overstates. Also report the range term `hi·log(1/δ)/n` (hi/measured ≈ 380 in GROT).
- **Measured-risk noise.** The eval set has 2000 episodes × 3 queries. For tight rules (ratio ~1.05) the measurement
  se can exceed the slack; "strict coverage against a noisy truth" can fail for a valid bound. The prereg says it
  will report expected coverage for a calibrated bound; make that the *criterion* for tight rules or enlarge the eval set.
- **I3** is a reasonable single pre-registered attempt. Its SDP has 1681 grid LMIs per unit; the compute estimate
  (+150 s per GROT unit) looks too small for 40–60 units (S-11).

### Bias-vs-noise test for the 3.8 % failure
- **N1_pop is not a test of identification unless it is built from moments.** "R_id,pop from Γ_s by MC" is ambiguous. If
  it evaluates `⟨Q_L, Γ_s⟩ + tr(LNLᵀ)` from the true Γ_s, then it checks only G3 (second-moment sufficiency) and the
  risk algebra, and it is *independent of ker D*. For NL3 with poly2 (A1 fails) it would then pass even if the ker D code
  is wrong. The identification check is: compute m_pop(a) by MC, run genkd (centre Γ_c, L_id), evaluate `R(L_id; Γ_c)`
  and compare to the MC truth (B-2). T0(b)/(f) do part of this on exact moments in-model, but the gate that decides HOLD
  must be this one.
- **Slope window is a (partial) free pass, and also mis-aimed.** With 5 seeds and a mean of absolute errors with seed
  spread 0.1–7.2 %, the standard error of the 3-point log-log slope is about 0.18. A pure estimation-noise error has slope
  −0.5 and lands inside [−0.75, −0.25] with about 85 % probability, a pure bias (slope 0) lands inside with about 8 %.
  A bias of 1 % (allowed by N1_pop ≤ 0.01) added in quadrature to 3.8 %-at-20k noise gives slope ≈ −0.38, inside the window.
  So the test certifies "noise, not bias" while permitting a bias a third as large as the failed threshold.
  Conversely, an *estimator* bias decaying like 1/n (e.g. regularisation, PSD projection) has slope ≈ −1 and falls
  *outside* the window, which would exclude finite-n accuracy even though the error shrinks faster than noise.
  Fix: one-sided rule, slope ≤ −0.25 **and** error at n = 320 000 ≤ the same population tolerance (0.01), with the
  slope computed by regressing squared error on 1/n across seeds, bootstrap CI over seeds.
- Unstated: are the n = 80 000 and 320 000 samples nested in the 20 000 one, and do they share seeds/pairs? Nesting
  halves the variance of the slope.

---

## 5. Decision table and `decide_v4.py`

I read the code and test against section 6. The table is total, mechanical and monotone in the three gates, and the
unit test genuinely enumerates 2^16 outcomes of the booleans that `decide()` reads. No optional redraws exist.
Holm is implemented correctly (step-down, NaN → not rejected). The `p > α/(m−i)` stop rule is right.

**Problems**
- **Criteria without consequences.** `N1_acc`, `N4_n`, `N4_acc`, `N1_slope`, `D1_oracle`, `D2_gain`, `D3_vs_hh` (as
  stand-alone) are computed but `decide()` never reads `N1_acc`, `N4_n`, `N4_acc`. A failed N4 accuracy (L_id worse than
  zc on the A1-failing world) produces no claim, no exclusion and no disclosure. The prereg lists them as criteria
  (section 3), so the paper may silently drop them. Either map each to a claim/exclusion string or delete the criterion
  (B-3 is a different item; this is S-12).
- **No disclosure of a failed G2F primary.** When G_primary fails and G_R1 passes and KN fails, `claims` is silent about
  G2F. Add a mandatory claim "G2F primary criterion failed; reported as negative" for every non-primary branch.
- **`test_decide_v4.py` covers `decide()` thoroughly but `criteria()` only at hand-picked edges.** The slope-window
  edges (−0.25, −0.75) and `N1_acc/N4_*` are untested, although the prereg text says "threshold edges behave as written".
  `criteria` also raises KeyError on a missing key; define the schema check in `merge_v4.py` before `decide`.
- **Label granularity.** The label depends only on G_primary and C1. G_primary is a 5-way conjunction including the
  uninformative G_R1. The outcome space is coarse: "FULL" vs "NARROW" hinges on a single hard real-data test whose power
  is unknown (S-2), while C1 is nearly always true. Net effect: the table is effectively *"G2F passes or not"*.
- **Outcomes → honest claims.** Mostly yes. FULL's claim "valid finite-sample certificate" needs the assumption list
  (model correct, bounded g, known design) in the claim string (S-5). NARROW's venue text says
  "Statistics and Computing as a shorter methods paper, or EJS". A paper whose only novelty is the identification
  theorem plus a conservative certificate plus simulators is what two editors have just declined. Pre-register that
  NARROW and THEORY_NOTE mean *do not submit to S&C*, because "venue decided by the user" is the escape that lets the
  desk-rejection loop run again (S-10).
- **HOLD is triggered by `theory_exact = T0 ∧ N1_pop ∧ N4_pop`.** See B-2 and S-7: this gate has the false-HOLD risk
  and may not test what it names.

---

## 6. Compute estimate

Nominal 46 CPU-h, margin ×2 = 93 CPU-h. Previous overruns were 2–4×, so 4× = 184 CPU-h ≈ 46 h wall on 4 CPUs; the
prereg quotes 12 h nominal and 23 h with margin. Credibility:
- G2F is 29.4 of 46 CPU-h (64 %), and its estimate is the least grounded. The go/no-go (90 s per split) used *closed-form*
  rules, with no per-pair SDP. v4 needs per pair: PI-UN minimax SDP, known-noise minimax SDP, interval (2 SDPs), certificate,
  centre, ≈ 6 SDPs × ~8 600 pairs per fold ≈ 52 000 SDPs per fold, ×25 folds ×2 pairs plus LOYO. The "25 ms per small SDP"
  is not a measurement. With cvxpy canonicalisation overhead 10–50 ms per problem is typical unless the problems are DPP-parameterised.
  If 25 ms becomes 100 ms, a G2F fold takes about 1.5 h rather than 30 min, and G2F alone is ~100 CPU-h.
- The cost-only rule (200 → 100 pairs) is triggered by the *first G2F fold* only. There is no cost rule for GROT/dm_control,
  where I3's 1 681-LMI SDP per unit is almost certainly underestimated (+150 s per unit).
- dm_control at "60–100 µs per control step" looks like physics stepping, not a Python `env.step` with observation
  construction and resets (typically hundreds of µs). The smoke test would reveal this; make the smoke test report seconds per
  episode, per SDP and per HH restart, and re-estimate before freezing.
- The ec_ridge file download (765 covariates) has no proxy-availability check in the budget. The licence file notes the
  readme docx is still unread.

Recommendation: before freezing, run a timing-only microbenchmark (no outcomes): time per SDP for each rule type on one
synthetic fold, with the real problem sizes. Put the measured number in the prereg and extend the cost-only rule to all
parts (drop to 100 pairs / 3 seeds only by a rule written now, never after seeing results). Plan for 3–4 days of wall time,
not 1.

---

## 7. Findings

### BLOCKING

**B-1. The primary real-data test is designed to be near-unwinnable and its power is unknown, and it decides the label.**
Basis (1, m, s) violates A1 *and* unknown noise adds a second null direction, so PI-UN is likely a hedge near blind
(the prereg says so). The go/no-go that justifies "GO" is void (computed with a min-norm pin on unidentified directions).
There is no pilot or calculation of the share PI-UN can reach, yet G_primary (share ≥ 5, beat reuse by ≥ 2 on average)
gates FULL. A freeze now commits the project to a coin flip with unknown odds and a fallback that two editors have
already rejected.
*Fix:* (a) state the primary basis now as an A1-valid basis (1, m) [or pre-register both with the A1-valid one primary],
with (1, m, s) as the secondary instance of the A1 failure; (b) do a *power check on the identified set only*: using the
training data of one repetition and no test outcomes, compute the minimax value vs blind and reuse risks under the
estimated m̂ (these are model-based worst-case numbers, no test outcome is read). If PI-UN's worst-case improvement
over blind is under the share threshold, the criterion cannot pass and must be replaced now by one that can; (c) add
the shrunk-reuse arm (S-2) before computing anything.

**B-2. `theory_exact` (N1_pop, N4_pop) may not test identification, and may produce a false HOLD.**
"R_id,pop from Γ_s by MC" is the risk algebra evaluated at the *true* Γ_s; it checks G3, not the ker D / L_id machinery.
In the A1-failing world the identification test requires running genkd on the *population moment function* and
evaluating the returned L_id at the returned centre, then comparing to the MC truth. In addition the gate 0.01 is
inside the MC noise of a 2·10⁵-draw per-pair truth. HOLD stops everything.
*Fix:* define N1_pop and N4_pop as: m_pop(a) by 2·10⁶ MC draws → genkd (centre, L_id, identified risk) → compare with
the MC truth of R(L_id) from 2·10⁶ draws with common random numbers; gate at max(0.01, 3·se_MC) with se computed and
reported. Keep T0 on exact moments separately. Say in the prereg which of the two a failed gate means.

**B-3. C1 passes by construction, so the label's second axis measures nothing, and the criteria that do carry information
(tightness, misspecification) have no consequence.**
The reliability complaint of both editors is that bounds undercover. C1 (coverage ≥ 0.95/0.90/0.90/0.94) will be met
by a bound that is 1.05–66× too wide. As built, a FULL label says "valid", not "useful".
*Fix:* keep C1 as a validity gate, but (a) report coverage *and* the tightness curve as a function of n_C for every
family (GROT, dm, synthetic) as headline results; (b) make C2 a label-relevant criterion in the sense that FULL requires
C2 *for at least one real-sized family* (e.g. dm_control cells at n_C = 4000), or else rename the label FULL_VALID_BUT_LOOSE;
(c) add a misspecified-loading synthetic world to C1's scope (Section 4).

### SERIOUS

**S-1. Novelty framing for Statistics and Computing.** The contributions list in §1 calls classical results
(Lagrangian dual, robust Wiener SDP, null spaces of moment maps) contributions. Re-state as: "unifying framework and
computation for partial identification of cross-action transport, new kernel analysis for arbitrary feature bases (A1
failure and unknown noise), an exactly valid certificate with measured tightness, software". Add the missing precedents
(Waudby-Smith–Ramdas, Donoho, Juditsky–Nemirovski, Tamer/Molinari, Fan–Park, Heckman–Smith–Clements, PSD completion). Offer software
(package, vignette) because S&C reviews computational contribution.

**S-2. Missing and unfair baselines on G2F.** Add `shrunk_reuse` (basis (1), known N_rep, BLUP of the common
environment effect) as an arm and as a Holm comparator (H_G1 versus *shrunk reuse*, and report vs plain reuse). Add a
q = 1 arm of PI-UN. Move `ec_ridge`/`pi_un_ec` from "secondary, droppable" to a mandatory reported arm, or drop the
claim that environmental covariates were considered. Put the oracle in the main table. State the tuning budget of every arm.
Without this, a GxE referee will say the reported "gain over reuse" is the gain from shrinkage alone.

**S-3. Leakage, clustering and non-independent assignment on G2F.** Cluster the bootstrap by location *and* year
(or run both: environment-level as in the prereg, plus location-clustered and year-clustered sensitivity). Add
leave-one-location-out as a pre-registered robustness scheme. Add the diagnostic on hybrid (m, s) versus region/year and a
stratified sensitivity fit.

**S-4. Real-data claim wording.** The "factual-only restriction" must be in the abstract. Add a cold-start (new a')
secondary. State that G2F's model is misspecified (GxE is not rank-q in (1,m,s)) and that no certificate is claimed.

**S-5. G5's a.s. bound.** `hi` from `1.2 max‖ρ‖` on fold B is data-estimated. Use a deterministic bound (e.g. workspace
geometry in dm_control, clipping at a pre-declared quantile and then bounding the clipped quantity, with the clipped
tail reported as a separate (non-covered) term). Otherwise change the claim to "valid conditional on |ρ| ≤ B".
Claim strings must list the assumptions (model correct, known design, bounded).

**S-6. Holm family.** Use gatekeeping (Holm over {H_G1, H_G2} for the label, H_G3 afterwards) as in section 3. Also
define H_G1 against shrunk reuse (S-2).

**S-7. N1_pop / N4_pop tolerance vs MC noise** (see B-2): compute se; use a tolerance of max(0.01, 3·se).
**S-8. dm_control framing and favourable design.** Rename "natural disturbance" to "simulated parameter-shift cells";
add one cell with a clearly nonlinear action loading; pre-declare the MLP residual level and the treatment of μ error.
**S-9. Arm switching.** The headline arm is L_id (simulators), PI-UN (G2F) and centre/minimax (W3). Fix one headline
rule per claim type in the paper's abstract, and put a single table that shows all arms in all studies.
**S-10. Venue commitments.** Decide now: NARROW and THEORY_NOTE do not go to Statistics and Computing. The IJAR and ML
rejections both read the same underlying evidence ("limited scope, thin empirical evidence"); a NARROW paper has the same
evidence. Also check the S&C mandatory forms and word limits before submission (the ML desk reject was a missing form;
`JOURNAL_REQUIREMENTS.md` exists, so cite it in the prereg as a pre-submission checklist item).
**S-11. Compute** (section 6): measure SDP timing first; extend the cost rule to all parts.
**S-12. Criteria with no consequence** (section 5): wire `N1_acc`, `N4_n`, `N4_acc` to claims/exclusions or delete them.
**S-13. Slope window** (section 4): one-sided, with the 320k error tolerance.

### MINOR

- **M-1.** Cite Waudby-Smith and Ramdas (JRSSB 2024), not "2023"; add it to `refs.bib`.
- **M-2.** `G_R1_oracle` (oracle share ≥ 10 in ≥ 20 folds) is uninformative: go/no-go oracle shares are 42–61. Keep it as a
  sanity check but do not present it as evidence.
- **M-3.** "Oracle inside 𝒮" is vacuous under unknown noise (the set is huge). Report the set's width rather than
  containment.
- **M-4.** The reported 0.1/4.0/7.2 % seed spread of N1 suggests a signed error with sd ≈ 4 points; report signed errors, not
  only absolute means.
- **M-5.** The unit test claims "threshold edges behave as written" including the slope window. Add the −0.25 and −0.75
  edges, N4/N1_acc, and the 24-fold error.
- **M-6.** RNG seeds 100–104 for G2F folds coincide with the older go/no-go oracle seed offset `100 + SEED`. No effect on
  v4 but avoid confusion by using a different namespace.
- **M-7.** The licence file says the release-level `COMPETITION_DATA_README.docx` is unchecked. It is step 0 of the run
  order; keep it blocking for publication, not for running.
- **M-8.** The per-fold share is unstable if `R_blind − R_floor` is small in some environments; pool at fold level (as
  specified) and report the denominator.
- **M-9.** `D3_determinism` compares sd across only 5 seeds; call it descriptive.
- **M-10.** The G2F second pair (yield, plant height) has a different available plot set (118 450 with all three traits);
  define how plots are subset.

### AMBIGUITIES an implementer would have to guess

- **A-1.** Notation `sym(X_jk)` in G1.2: is it `X_jk + X_jkᵀ` or `(X_jk + X_jkᵀ)/2`, and is the sum over ordered pairs?
  The scalar example "X_11 = 2E, sym X_02 = −E" is consistent only for one reading.
- **A-2.** "Min-norm" for the zc completion: norm over Γ only or over (Γ, N), and which scaling between the blocks. The answer
  changes zc, and zc is a comparator in D3, N1_acc and N4_acc.
- **A-3.** G2F `m`: per-hybrid mean silking from training environments (as in the go/no-go script) or per plot? Only the first is leak-free.
  `s`: coded by `Hybrid_Parent2 == LH195` (script) but the prereg says "tester"; confirm the column and the handling of
  hybrids with missing parent.
- **A-4.** The "privileged oracle": free-Γ least squares on 300 random cross-hybrid pairs per training environment
  (as in the script) or BLUP with PSD constraint? It enters G_R1.
- **A-5.** Basis CV in W1 and dm_control: "2-fold CV of the moment regression": which loss (Frobenius error of m̂(a) against
  held-out ρρᵀ? weighted?), and tie-breaks.
- **A-6.** dm_control: actuator bias added before or after the ctrlrange clip; inertia scaled with mass or not; which site
  or body gives y for each domain, and which plane coordinates for the finger.
- **A-7.** Physics substeps per control step and the control timestep for each task (the "k = 10 control steps" horizon
  differs in seconds between reacher and finger).
- **A-8.** Whether n = 80 000 and 320 000 factual samples in the n-sweep are nested in the 20 000 one and share seeds.
- **A-9.** "Rules: L_id, centre/minimax (as defined per family)" for GROT cells: what are the bases and is A1 valid
  there? Are the dm_control W2-b runs the *same 20 units* as the W3 certificate units (the budget table counts them
  separately)?
- **A-10.** Which hybrids are in the pair pool after the training-fold filters (≥ 3 training environments, silking
  present), and whether the filter is applied per fold (it is in the script).
- **A-11.** H_G3's comparator "mean over k of R(HH single k)": over 20 restarts per fold, pooled before the bootstrap?
- **A-12.** For η in the unknown-noise case: the Frobenius-geometry η is derived for (Γ, N) jointly; is the N-block
  rescaled?

---

## 8. Verdict and summary

**FREEZE AFTER FIXES** (not "redesign", not "not worth it").

The pre-registration is unusually disciplined: the decision is mechanical, the thresholds are in code, previous looks are
disclosed, and the authors found and reported their own A1 violation. The theory (G1–G2, G5) is correct in what I
re-derived, and the claim that matters (kernel of the factual map beyond the τ-odd part, identified-risk subspace,
minimax SDP, valid certificate) is a modest but real contribution if it is framed as a computational framework rather than
as new theory. What I would not freeze as written: the primary real-data test (B-1) combines two sources of
unidentifiability with a threshold of unknown reachability, and lacks the one baseline (shrunk reuse) that a GxE referee
names first; the HOLD gate (B-2) may test the risk algebra rather than identification and sits inside Monte Carlo noise; and
the certificate gate (B-3) passes by construction because the bound is conservative, so the label does not measure the
reliability both editors complained about. A handful of thresholds sit right beside go/no-go numbers (C_CLT 0.93 vs 0.939,
C_TIGHT 2.0 vs 1.74, the gain-over-reuse constant 2.0 vs split values 1.5/2.0, N2 +5 vs +5.2), but each affects only a claim,
so they should be disclosed, not moved. The scope complaint is only reframed, not answered, and under outcome NARROW the
paper is essentially the one the Machine Learning editor declined, so decide now that NARROW means "do not send to
Statistics and Computing". Plan for 3–4 days of wall time and measure SDP timing first.
