# Strengthening plan after two desk rejections (IJAR, Machine Learning)

Scope of this folder: plan + go/no-go checks only. Nothing in `paper_ml/`, `internal/` or the git history was changed;
nothing was committed. Every criterion below was written to `strengthen/prereg_*.txt` before the run it governs;
two amendments (`prereg_w3_amend.txt`, `prereg_w1_amend.txt`) were written mid-way and say exactly what had been seen.

| weakness | go/no-go result (pre-registered verdict) | can it be fixed? | work |
|---|---|---|---|
| W1 scope (linear only) | Theory: exact extension to any fixed feature basis and to loadings **nonlinear in the disturbance**; numerically N2 PASS, N1 (amended) FAIL narrowly (identified-risk error 3.8 % vs 3 % threshold, accuracy part passed). Rich bases (q ≥ 5) make the skew set vacuous (width 6-39 x tr M). | **Partly**: exact for "nonlinear in xi, finite basis in a"; approximate for smooth loadings with low-dimensional bases; not for universal/kernel-rich classes. | ~11 days |
| W2 evidence breadth | **Real data GO**: G2F maize (217 environments, 136k plots). Symmetric rule beats reuse in 5/5 splits (+1.5 to +9.3 share points) and the Hildreth-Houck single restart by ~5 points; ties the zero-skew completion; 11 points below the privileged cross-moment oracle. MIT push: structurally unusable. Omnipush: offline. | **Yes** (one real benchmark with true counterfactuals + one new simulator family). | ~13 days |
| W3 reliability | **PARTIAL** (valid but loose). Diagnosis confirmed: the certification data and the target had different context laws. With exchangeable certification data, the asymptotic bound's strict coverage rises from 0.768 to 0.939; the finite-sample betting bound covers **280/280** but is 1.74x (symmetric rule) to 1.05x (blind) the measured risk. | **Yes for validity**; tightness for low-risk rules needs ~5x more exchangeable certification data. | ~6 days |

Overall recommendation: **(i) strengthen**, re-positioned as a statistics/ML methods paper with one real
benchmark, then submit to **Statistics and Computing** (Springer, Q1; computational statistics fits the SDP + certificate
content). The fallback is the Electronic Journal of Statistics. Aim at JMLR only if the W1 general theorem and a second real dataset both land.
Total about 40 working days including the rewrite. Option (ii), a narrower honest paper, stays the fallback if the full
G2F pre-registered study (step W2-a) fails its criteria. See the end of this file.

---

## W1. Beyond a known linear random-coefficient model

### What the math says (to be written as one new section and one theorem)

Let `g(a) = y(a) - mu(a) - nu` be the disturbance field over actions, with E g = 0 within a context bin. A linear rule
`mu(a') + L rho` has risk depending only on the matrix kernel `k(a',a) = E[g(a') g(a)^T]` and on `N`. Factual data reveal
only the **factual map** `D: Gamma -> (a -> E[rho rho^T | a])` evaluated on the action support.

1. **Exact extension, nonlinear in xi.** Suppose `g(a, xi) = sum_s psi_s(a) b_s(xi)` with *arbitrary* measurable `b_s`
   (no linearity, no Gaussianity, any number of drivers). Equivalently, the field lies in the span of the features in L2
   (Karhunen-Loeve). Then `k(a',a) = (psi(a')^T (x) I) Gamma (psi(a) (x) I)` with `Gamma = E[b b^T]`. Every result of
   the paper about **linear rules** holds verbatim with this Gamma. That covers the identified symmetric part, the
   skew spectrahedron, the identified risk of L_sym, the sharp risk intervals, the dual certificates, and the
   minimax and regret rules. Only Lemma P1(2), minimaxity among *all measurable* rules, needs Gaussianity and is lost.
   Numerical check NL3b (action in [-1,1]^2, `b_1 = B_1 tanh(xi) + e_1 xi_1 xi_2`, strongly non-Gaussian):
   L_sym transport share 96.8 (zero-skew completion 87.7, HH 97.1 ± 1.4), identified-risk error 3.8 % at
   n = 20 000 (per seed 0.1 %, 4.0 %, 7.2 %). This is probably estimation error, not bias, but that was not checked
   with a larger n.
2. **General feature maps: the right object is `ker D`, not the tau-odd subspace.** For features `phi: A -> H` (finite
   dimension q, or a finite-rank RKHS / random features), `D(Gamma)(a) = (phi(a) (x) I)^T Gamma (phi(a) (x) I)`.
   - tau-odd Gamma is always in `ker D`, so the skew part is never identified. This is the paper's result.
   - A1 (products `phi_j phi_k` linearly independent) is exactly `ker D = tau-odd`. If A1 fails, `ker D` also has
     **tau-even directions**. Example: a scalar action with the polynomial basis (1, a, a^2), where a·a = 1·a^2.
     Then even the "symmetric part" is not identified.
   - All the machinery carries over with tau-even replaced by `range(D*)`:
     - identified set `S = {Gamma >= 0 : D Gamma = m}` (still a spectrahedron);
     - support functions and minimax SDPs unchanged;
     - certificates `Y >= Q_L`, `Y in range(D*)`, with value a linear functional of factual moments.
   - The rules with identified risk are a **linear subspace**: `{L : <L, V X U^T> = 0 for all X in ker D}`. The
     quadratic terms vanish on `ker D` because `D X(a) = 0`. The best identified-risk rule is a projection, which
     generalises L_sym.
   - Numerical check NL3 (scalar a, poly2, A1 fails): the current code pins the tau-even part. Its identified risk
     is off by 45 %, and L_sym (84.7) is *worse* than the misspecified linear basis (92.7). So the generalisation is
     needed, not cosmetic.
3. **Approximation for smooth nonlinear loadings.** If `g(a)` is only approximately in span(phi), the paper's
   misspecification proposition (loading error epsilon) gives the cost. A richer basis lowers epsilon but raises
   `dim ker D` by about q^2 d^2 / 4. Numerically the skew set widens fast:
   - median width / tr M is 0.22 → 0.41 → 0.93 → 6.3 → 7.0 for q = 2..5 and 7 random features (NL1);
   - it reaches 39 for q = 7 in NL2.

   With q ≥ 5 the bounds are vacuous and the "identified" risk of L_sym is meaningless: a relative error of 10 to 120
   with random features, from an ill-conditioned moment regression.
4. **Does not extend.**
   - **Universal / infinite-dimensional feature spaces.** For a universal kernel, symmetric functions vanishing on
     the diagonal are dense, so `ker D` contains tau-even directions arbitrarily close to anything. The necessity
     theorem is the limit: the blind rule is minimax.
   - **Nonlinear rules.** Their risk depends on the coupling of the laws across actions (a multi-marginal transport
     problem), not on second moments. Only outer bounds via moment relaxations are available.

### Go/no-go numbers (`out/w1_results.md`, 3 seeds, n = 20 000, 300 query pairs, truth by 2·10^5 MC draws)

| world | basis (CV choice) | L_sym | centre | zero-skew | HH single (mean) | reuse |
|---|---|---|---|---|---|---|
| NL1 saturating rotation | lin | -0.6 | -5.2 | -5.1 | -9.8 | -10.6 |
| NL1 | rff6 (CV) | 19.1 | 19.9 | 19.6 | **51.2** | |
| NL2 RKHS loading | lin | 85.2 | 84.6 | 85.0 | 85.5 | 79.2 |
| NL2 | rff6 (CV among A1-valid) | 84.4 | 84.1 | 84.1 | 64.4 | |
| NL2 | poly2 (A1 fails) | 89.8 | 92.0 | 89.2 | 92.4 | |
| NL3b nonlinear in xi | lin2 | 96.8 | 96.8 | 87.7 | 97.1 | 56.2 |

Verdicts:
- **N2 PASS.** NL1 goes from −0.6 to 19.1 with features, above reuse + 5 in both worlds.
- **N1 (amended) FAIL** on the 3 % identification threshold (3.8 %). Its accuracy parts passed: L_sym ≥ HH − 1 and
  ≥ zero-skew − 1.

Honest caveat: in NL1 a rank-capped Burer-Monteiro lift (HH) is far better than every PSD-set rule (51 vs 19). With rich
bases the rank restriction carries information that the convex set discards. The exploratory, not pre-registered,
minimum-trace completion (a deterministic rank surrogate, `out/w1x/`) was excellent on NL3b (99.1) but catastrophic on
NL1 and NL2 with rich bases (down to −65). **A rank-aware deterministic rule is therefore an open problem; do not claim one.**

### Work (≈ 11 days)
- 5 days: theorem "factual map, its kernel, certificates in range(D*)" with proofs, nonlinear-in-xi corollary, A1-failure
  example, universal-kernel limit.
- 3 days: code for the general `ker D` case (moment regression on the distinct monomials, SDPs with `range(D*)`
  constraints, projection rule).
- 2 days: pre-registered re-run of NL1-NL3b with the generalised rule plus a basis-dimension sweep. Report the width
  explosion.
- 1 day: rank-restricted bounds (`S_r`, Theorem 2(6)) as a *diagnostic* only.

## W2. Evidence breadth

### Searched and tested (downloads in `strengthen/ext/`, read with `python3 -I`)
- **G2F maize GxE, 2022 prediction-competition release (CyVerse DOI 10.25739/tq5e-ak26; downloads freely).**
  - Contents: 217 environments × ~400 hybrids, 136k plots, multi-trait.
  - Mapping: unit = environment (weather/soil = shared disturbance xi), action = hybrid, outcome
    (yield, grain moisture), basis (1, maturity, tester).
  - Factual methods use only per-plot second moments. The privileged oracle uses cross-hybrid products.
  - Truth for the counterfactual "hybrid a' in this environment" is the observed plot mean. **This is real data with
    real counterfactual truth.**
  - Licence: not stated in the readme. G2F declares its data public; **confirm before publication**.
- **MIT pushing dataset** (rect1/plywood, 638 MB, CC BY-NC-SA): repetitions of a push configuration are consecutive in
  time (rep is the inner loop). The cross-configuration residual correlation at equal rep is 0.005, while the lag-1
  temporal autocorrelation is 0.98. No disturbance is shared across *different* actions, so it is not usable.
- **Omnipush** (CC BY 4.0): data offline since the 2021 incident ("contact the authors"). Not tested.
- **IHDP/ACIC**: binary treatment and scalar outcome, so d = 1 and nothing is partially identified. Independent arm noise
  means the necessity theorem applies trivially. Useful only as a sanity check; not recommended.
- **dm_control 1.0 / MuJoCo 3.11** import and render (EGL) here.

### G2F go/no-go (`out/w2_results.md`, 5 environment splits 70/30, 13 200 test pairs each)

| split | reuse | L_sym | centre | zero-skew | HH single mean | HH best-of-4 | oracle (cross-moments) |
|---|---|---|---|---|---|---|---|
| 0 | 49.0 | 50.5 | 50.5 | 50.5 | 45.5 | 45.2 | 61.1 |
| 1 | 38.2 | 42.5 | 42.6 | 42.6 | 41.6 | 41.2 | 53.1 |
| 2 | 49.0 | 51.0 | 51.0 | 51.0 | 46.7 | 45.2 | 61.3 |
| 3 | 19.8 | 29.1 | 29.1 | 29.1 | 21.3 | 21.4 | 42.4 |
| 4 | 32.8 | 40.7 | 40.8 | 40.8 | 34.2 | 34.1 | 51.0 |

Transport share is 100 at the noise floor and 0 for the blind rule (hybrid mean only).
Verdicts: R1 PASS (oracle ≥ 10), R2 PASS (L_sym > reuse and ≥ 5 in 5/5), R3 PASS (vs HH and zero-skew), R4 PASS (skew
width 0.36-0.48 of tr M, oracle skew inside the estimated interval for 99-100 % of pairs) → **GO**.

Caveats a referee will raise, to be addressed in the full study:
- **The factual-only restriction is imposed.** G2F has cross-hybrid data, so this is a benchmark with real
  counterfactual truth, not a setting where the problem is forced.
- **Large symmetric-part mismatch.** The factual symmetric part differs from the oracle's by 91 % (relative Frobenius
  norm). The environment-by-hybrid interaction outside the basis acts as unshared noise confounded with Gamma_00.
  The unknown-noise mode (Appendix unknownN) is the principled fix and must be the pre-registered primary.
- The new rules tie the zero-skew completion here, and the skew interval contains 0. The gain is from transport through
  the basis and from determinism, not from choosing the skew.

### Work (≈ 13 days)
- **W2-a, 6 days: full pre-registered G2F study.**
  - Unknown-N mode primary; 10 splits; context bins by region/year.
  - Second trait pair (yield, plant height) and a genomic-PC basis from the VCF.
  - Certificates with the W3 design.
  - Baselines: reuse, HH, zero-skew completion, factor-analytic BLUP fitted to factual moments, the cross-moment oracle.
- **W2-b, 6 days: one new simulator family with *natural*, not designed, disturbances.**
  - dm_control reacher/finger with per-episode hidden link mass, joint damping and actuator gear.
  - Basis chosen by CV over A1-valid bases.
  - About 20 min of simulation per cell; 4 cells × 5 seeds fit in about 1 day of 4 CPUs.
- 1 day: licence confirmation and a data statement.

## W3. Certificate reliability

### Diagnosis (existing results, `scripts/w3_diag_existing.py`)
1. **Target mismatch (main cause).**
   - The certificate used all five fold-C transitions. Transitions 0-1 follow the behaviour policy (a different action
     law and different contexts).
   - The evaluation parents are exactly transition 2 of the same process: the simulator spec differs only by its seed,
     and the actions are uniform.
   - The F1 density-ratio weights only patched this: n_eff/n ≈ 0.12, clip binding, weights estimated, the se
     ignores them.
   - Unweighted, the standardised error (measured − theta) has mean +0.43 to +0.60. With F1 it is about 0.
2. **Evaluation noise in the "original criterion".** Per-bin targets with 1-9 parents are measured with noise comparable
   to the slack. Even an exactly calibrated 95 % bound has expected strict coverage of only 0.90-0.93 against the
   measured value.
3. **Asymptotics: not the problem.** The z-scores of the identified-risk rules have sd ≈ 1.0.

### Proposed certificate (implemented in `scripts/w3_unit.py`)
- **Exchangeable certification data:** the design-matched transition, one i.i.d. point per fold-C episode.
- **Population target:** the risk over the evaluation context law, with every bin's rule at every evaluation action pair.
- **Per-point unbiased term with the known action design:** `g_i = phi_i^T A^{-1} t_i(Y_b)`, with
  `E g = sum_b p_b <Y_b, Gamma_s,b> >= R` by weak duality, for any rank and any distribution.
- **Finite-sample bound:**
  - one-sided hedged-capital betting (Waudby-Smith & Ramdas 2023), valid for g bounded above;
  - bound `B^2 max_a lambda_max(M(a))`, with `B = 1.2 max ||rho||` fixed on fold B. Exceedances on fold C: 0 of
    131 080 points.
  - Theorem to write: `P(R > UCB) <= delta` for all n under A4, a known action law and bounded residuals. A distribution-free
    finite-sample bound needs a one-sided bound on the variable (Bahadur-Savage), so this assumption is necessary.

### Go/no-go (`out/w3_results.md`; 8 cells × 5 seeds × 7 rules = 280 bounds; strict criterion UCB ≥ measured)

| bound | strict coverage | worst rule | median UCB/measured: L_sym / centre / minimax / blind / reuse / HH lift |
|---|---|---|---|
| paper's certificate, aggregated, unweighted | 0.768 | blind 0.50 | 1.07 / 1.11 / 1.00 / 1.00 / 1.01 / 1.45 |
| paper's certificate + F1 weights | 0.896 | minimax 0.75 | 1.12 / 1.16 / 1.01 / 1.02 / 1.03 / 1.53 |
| exchangeable, CLT | 0.939 | minimax 0.825 | 1.19 / 1.23 / 1.04 / 1.03 / 1.10 / 1.62 |
| exchangeable, bootstrap | 0.943 | minimax 0.825 | 1.18 / 1.23 / 1.04 / 1.03 / 1.10 / 1.62 |
| exchangeable, empirical Bernstein | 1.000 | – | 3.46 / 3.92 / 1.45 / 1.11 / 1.60 / 3.60 |
| **exchangeable, betting (primary)** | **1.000 (280/280)** | – | **1.74 / 1.93 / 1.17 / 1.05 / 1.21 / 2.07** |
| exchangeable + control variate, betting (amendment) | 1.000 | – | 1.73 / 1.90 / 1.15 / 1.04 / 1.17 / 2.05 |

Verdicts:
- **P1 PASS** (validity).
- **P2 FAIL** (tightness: 1.74 > 1.35 for L_sym, 1.93 > 1.50 for centre).
- **P3 PASS:** the exchangeable design alone takes CLT coverage from 0.768 to 0.939, confirming cause 1.
- Amendment: **A1 FAIL** (the control variate reduces se only to 0.81×), **A2 FAIL** (CLT+CV 0.936), **A3 FAIL**.

Prereg decision: **PARTIAL (valid but loose)**.

P4: the exchangeable estimator is calibrated for L_sym (z mean −0.05, sd 0.98). Reuse retains a small positive bias
(+0.34), consistent with mild basis misfit. The finite-sample slack absorbs it; the CLT bound does not (reuse 0.875,
minimax 0.825).

Synthetic exact-truth check (`out/w3s_results.txt`, 3 worlds × n ∈ {200, 1000, 5000} × 1000 replications):
- **S1 PASS:** betting coverage is 1.000 in all 18 cells.
- The expectation that the CLT would fail at small n was **not** met: CLT ≥ 0.944 everywhere.
- Betting is loose: 1.4-1.7× at n = 5000 and 8-15× at n = 200 for L_sym.

**Why it is loose (a result worth stating).** The certificate of a low-risk rule is a signed combination of factual
second moments across actions. Its per-point range is about 380× the risk (median hi/measured for L_sym). Any
distribution-free bound pays roughly `range · log(1/delta) / n`. Two remedies were tried and gave little:
- an optimised estimating function W(a) (an SDP), which cut the range only 1.5×;
- a control variate, which cut the se only 0.81×.

What does help is more exchangeable data: the slack scales as 1/n. The design-matched transition gives one point per
episode (3277 here). A collection policy that randomises actions at every step, with a context law matched to
deployment, would multiply n by 5.

### Fix to put in the paper (≈ 6 days)
- Certificate section rewritten around exchangeability:
  - the target is defined by the certification context law;
  - a mismatch is a *design* error, with reweighting only as a labelled extension.
- Two certificates:
  - asymptotic: CLT/bootstrap, coverage 0.94;
  - finite-sample: betting, provable and 280/280, ×1.05-1.9 loose.

  Report both honestly, plus the range/n explanation.
- Evaluation protocol for the next prereg:
  - strict coverage against the measured risk at the population level;
  - state the expected strict coverage of a perfect bound given evaluation noise.
- Re-run the 19 cells (≈ 2 h compute) and the G2F certificates.

## Overall recommendation

**(i) Strengthen and resubmit to a Q1 computational-statistics / ML venue. Recommended: Statistics and Computing
(Springer). Fallback: Electronic Journal of Statistics.** Before submitting, check that journal's mandatory forms; a
missing Contribution Information Sheet triggered the second rejection.

The three editor objections have concrete, checked answers:
- **Scope:** an exact theorem for any feature basis and any nonlinearity in the disturbance, plus an honest limit.
- **Breadth:** a real dataset with real counterfactual truth where the method beats reuse and HH on every split, plus
  one natural-disturbance simulator family.
- **Reliability:** a certificate that is provably valid and covered 280/280, with the cause of the old failure diagnosed.

What must **not** be claimed:
- that the rules beat a deterministic zero-skew completion (they tie on G2F and on NL1/NL2);
- that the finite-sample certificate is tight for low-risk rules;
- that rich nonlinear feature spaces are supported (the set becomes vacuous);
- any rank-aware improvement.

Fallback **(ii)**: if the pre-registered full G2F study fails R1/R2 under the unknown-N primary, write a narrower paper:
the identification theorem plus the exchangeable certificate, with the simulators only, for a stats venue's short-paper
track. **(iii) stop** is not indicated by these checks.

Timeline: W1 11 d + W2 13 d + W3 6 d + rewrite and internal review 10 d ≈ **40 working days**.

## Files
- Pre-registrations: `prereg_w1.txt`, `prereg_w1_amend.txt`, `prereg_w2.txt`, `prereg_w3.txt`, `prereg_w3_amend.txt`.
- Scripts (`scripts/`):
  - W3: `w3_diag_existing.py`, `w3_unit.py`, `w3_synth.py`, `bounds.py`, `run_w3.sh`, `run_w3s.sh`, `w3_analyze.py`.
  - W2: `w2_g2f.py`, `w2_parse_mitpush.py`.
  - W1: `w1_nonlinear.py`.
  - Analysis: `w12_analyze.py`; `proto_optW.py` (prototype, dropped).
- Outputs (`out/`): `w3/`, `w3_results.md`, `w3s/`, `w3s_tight/`, `w3s_results.txt`, `w2/`, `w2_results.md`, `w1/`,
  `w1x/` (exploratory min-trace), `w1_results.md`, run logs.
- External data (untrusted, not to be committed): `ext/g2f/` (26 MB), `ext/mitpush/` (610 MB, can be deleted),
  `ext/omnipush/` (index page only).
