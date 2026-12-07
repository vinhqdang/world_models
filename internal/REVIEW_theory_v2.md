# Referee review of `internal/THEORY_v2.md` (target: Machine Learning, Springer)

Reviewer stance: a demanding referee for *Machine Learning* who knows robust estimation, SDP, and partial
identification. Scope: correctness, novelty, fit with the IJAR desk-rejection reasons, and what to change before
any implementation starts.

Numerical checks are in
`/tmp/claude-0/-home-user-world-models/7a8731cc-5f08-5928-a11b-35b52e0811dc/scratchpad/review_v2/`:
`check1.py` (Thm 4 against an independent joint SDP; growth of the relaxed set), `check2.py` (a pinned world
with sqrt(eta) growth), and `v8c_mod.py` (the Prop 6 coverage simulation, with diagnostics added).

---

## Verdict

**Proceed with changes.** The algebra is correct. I re-derived Thm 2, Thm 4 and Thm 5 and confirmed Thm 4
numerically. The document answers editor point (1) properly: the partially identified set now gives bounds, a
rule and a lower bound. Three things are not ready. First, the estimation and certification layer (Thm 6,
Prop 6, Algorithm 1) has gaps that matter in exactly the regime the real cells occupy. Second, one "observed"
claim is wrong. Third, editor point (2) (the basis) is only partly addressed. The empirical plan still cannot
support an algorithmic claim unless the G5 cells are run. Fix the items in Section 4 (must-fix) before writing
`cwk/pid.py`.

---

## 1. Correctness

### 1.1 Results that check out (re-derived)

* **Prop 1 / Thm 1(1),(3),(4),(5).** Correct. `V X U^T` is symmetric for tau-even `X`. For tau-odd `X` it is
  the skew sum with `w_jk = psi_j(a')psi_k(a) - psi_k(a')psi_j(a)`. The contraction form for `p = 1`, the gauge
  form and the eigenvalue formula for `d = 2` are correct, including the signs of `E ⊗ J`. I checked the
  misalignment counterexample (eigenvalue -1/2) by hand. The dimension `f` and the Pataki count `m` are
  consistent: `m = n(n+1)/2 - f`, e.g. 9 for `q = d = 2`.
* **Thm 2.** Correct, including the `d = 2` factor 4 (`<lJ, deltaJ> = 2 l delta`) and `tr(L M L) = <L, K_s>` at
  `L_sym`. Sharpness holds pair by pair: a linear functional on a compact convex set attains every value between
  its extremes.
* **Thm 3.** Correct. `Y = cI` is tau-even and strictly dual feasible, so there is no duality gap and the primal
  is attained. Dual attainment needs a primal Slater point, as stated. The relaxed dual with `eta ||Y||_F` is
  correct.
* **Thm 4' (2).** Correct. The Carathéodory prior works because all worlds share the Gaussian law of `rho`. The
  posterior equals the prior, the Bayes rule is `L° rho`, and its Bayes risk equals its maximum risk by the
  saddle point.
* **Thm 4.** Correct. `D*` is skew because `sym(L_sym M) = K_s`. In the Pythagoras identity the cross term
  `<L_sym, D - D*>` vanishes (symmetric against skew). The dichotomy, the reuse and blind conditions
  (`M - K_s` is symmetric and `D` is skew, so `M ∈ K_s + D` iff `K_s = M` and `0 ∈ D`), the gap formula and the
  `d = 2` clip formula all check. **Independent numerical check** (`check1.py`): I computed `min_L max_S R` as a
  single joint SDP over `(L, Y)` using the Thm 3 dual and the Schur form of `Y >= (V-LU)^T(V-LU)`. This does not
  use the structure of Thm 4. It matches `R_+(L_sym) - dist_M(D*, D)^2` to 1e-6 in 9 configurations
  (`(q,d,r)` from `(2,2,1)` to `(3,3,9)`, clipped and unclipped cases), and the rules agree to about 3e-5.
* **Thm 5.** Correct. The variance/circumradius duality in (2) is clean. Because the law of `rho` does not
  depend on the world index, the Bayes rule is `K_pi M^{-1} rho` and the excess is `E_pi ||K - K_pi||_M^2`.
  Jung's bounds and the rotation numbers (`8(a'-a)^2/(1+a^2)` and `2(a'-a)^2/(1+a^2)`) check. A small wording
  point: the Chebyshev centre lies in `D` itself because projecting onto a closed convex set shrinks all
  distances in any inner-product norm. "Affine hull" is true but weaker. Note that Skew(d) is **not**
  M-orthogonal to Sym(d), so the argument must use convexity and not orthogonality.
* **Prop 2.** The risk identity checks: `-tr[(I-L)N(I-L)^T] + tr LNL^T = tr[N(L+L^T-I)]`. The `p = 0` case is
  right, but the kernel ranges over the PSD order interval `{0 <= K <= T_00}`, not over a scalar interval.
* **Prop 3.** Correct. `Omega Gamma_0 = 0` and positive definiteness on `Ker` give `range Omega = Ker`. The rest
  follows.
* **Prop 7, Prop 8.** The arguments are correct, up to the constant noted in 1.2(h).
* **Cor 1, Cor 2.** Correct. In Cor 1, `SO(r)` is connected, so the continuous fields exist.

### 1.2 Errors, gaps and overstatements

**(a) Wrong "observation": point identification *can* be fragile (sqrt growth).** Section 0, Section 6(3) and
Table 10 say the relaxed set always grew linearly in the pinned worlds tried. That holds only for generic random
`B`. `check2.py` builds a point-identified world (`q = d = 2`, rank 2, width of `S` about 1e-7) whose kernel `K`
is isotropic for the tau-odd generator `F` (`K^T F K = 0`). Its relaxed-set width grows like `eta^{1/2}`: the
log-slopes are 0.50 over `eta` from 1e-6 to 1e-2, in all 5 pinned trials. The mechanism is that a tau-odd
direction lying in the tangent space of the rank-`r` face costs only second order. **What is provable, and should
replace the observation:**

> *Prop 3' (stable point identification).* Let `T` be the tangent cone of the PSD cone at `Gamma_0`. If
> `T ∩ V_- = {0}`, then `S_eta(Gamma_S) ⊂ Gamma_0 + (eta/c) Ball` with `c = min{||Pi_+ W|| : W ∈ T, ||W|| = 1} > 0`.
> Under (C1) this condition reduces to the linear-algebra check
> **(C2')** `{X ∈ V_- : P_Ker X P_Ker = 0} = {0}`,
> which is stronger than (C2).

Proof: `PSD ⊂ Gamma_0 + T`, and `T ∩ unit sphere` is compact. (C1) forces `P_Ker W P_Ker = 0` for every
`W ∈ T ∩ V_-`. This gives a linear rate with an explicit constant in the pinned regime. It also repairs
Thm 6(2), which is vacuous there (see (c)). In the random draws (C2') evidently holds, which explains the linear
slopes in `check1.py` (misalignment world and random pinned worlds all have slope 1.00).

**(b) Thm 1(2) overclaims.** "The truth then sits at an end of every identified interval for some rule" does not
follow from extremality. It needs an *exposed* point, and an exposing functional of the restricted form
`Q_L = (V-LU)^T(V-LU)` for some `L` and some pair. Delete the sentence or prove it. Also, the statement "relative
interior only if ranges are contained" is a necessary condition. Do not let it read as a characterisation.

**(c) Thm 6(2) is vacuous in the regime that matters.** The oracle inequality needs a positive definite element
of `S`. If `Gamma_0` is positive definite then `S` has full dimension `f` (not pinned). In every pinned or nearly
pinned world, `S` has no Slater point and `||Y*||` is infinite or huge. The pinned worlds include all the real
cells, by the document's own account ("narrow sets"). Thm 6(3) then gives only a Hölder rate with an unknown
exponent. Prop 3' fixes the pinned case: `Rbar_n(L) - Rbar(L) <= 2 ||Q_L|| eta / c`, by Lipschitz continuity of
`<Q_L, .>` over an `eta/c` ball. State both regimes. Also, "`L^ -> L°` by strict convexity" deserves a rate:
strong convexity of `R_+` with modulus `lambda_min(M)` gives `||(L^ - L°) M^{1/2}||_F^2 <= V^ - V`, hence `O(eta^{1/2})`.

**(d) Prop 6 pilot is misinterpreted, and the experiment does not test the certificate.** I re-ran `v8c.py` with
diagnostics (`v8c_mod.py`). The *population* identification slack `(<Y, Gamma_S> - R)/R` is **0.000** (median)
for the full-rank world and 0.02 for the rank-2 world. The certificate is essentially tight because the plug-in
minimax rule is usually the symmetric equaliser `L_sym`, whose risk is point-identified. The "median slack 0.6 to
2.5 times the true risk" in the document is the `1.645 se` term relative to a tiny true risk (oracle risk 0.085),
not conservativeness of the bound. Coverage of 113/120 and 114/120 is just the CLT for a point-identified linear
functional: the 5 % quantile of `(est - true)/se` is -1.76 and -1.54. **Consequences.** Rewrite the paragraph.
Rerun G6 for rules with a non-degenerate identified interval: an HH lift, the centre rule, and a deliberately
skew `L`. Also rerun it for near-boundary and sqrt-growth worlds. Report the identification slack and the
sampling slack separately.

**(e) Algorithm 1 is not the rule the theorems are about.** Line 11 adds a selected nugget to `M`. With a nugget
the rule is no longer `L°`, and none of the minimax or regret statements apply. The principled replacement is
already in the document: treat `N` as unknown and use `Theta` from Prop 2, which is convex and needs a single SDP.
Note that with unknown `N` reuse is no longer point-identified, and Thm 4 (which needs `M` and `K_s` fixed) does
not apply. Say which version the paper uses. Also, Prop 2's claim that Thm 6 "applies verbatim with `Theta`" is
loose: the dual gains a multiplier for `N >= 0`. Write it out.

**(f) Certification covers only the exact-mean part of the risk.** Every bound concerns `R(L; Gamma_0)` with the
true mean. On the real pipeline the mean-predictor term `E||e(a') - L e(a)||^2` is not small (the old paper's
Prop ceiling and R6), and it also contaminates `T^` through `E[e e^T | a]`. The `o(n^{-1/4})` condition of
Thm 6(4) is then a hope, not a fact. Either (i) state every "certified" claim as certifying the *transport
component*, or (ii) add a bound on the mean term. For example, Cauchy-Schwarz with a held-out estimate of the
mean-predictor MSE, which needs replicates. The simulator offers 64 draws per parent, but that is privileged and
must be labelled so. Without one of these, a referee will say the "certified bound" does not bound the error of
the deployed predictor.

**(g) The estimand under context binning is not defined.** `Gamma` depends on `H`. Because the risk is linear in
`Gamma`, a bin-constant `L` has bin-average risk `R(L; E_bin Gamma(H))`. That is fine, but the identified set is
that of the *pooled* matrix, which is wider than the per-context sets (the document notes this). The paper must
define the target as the bin-averaged risk of bin-constant rules, and state that the oracle reference
(per-context) is a different object.

**(h) Minor points.**
* Prop 7: `eps(a)` depends on the factorisation (gauge) of `G_psi`. Take the infimum over `B` with
  `B B^T = Gamma`, using a common rotation across actions. The constant has a factor-of-2 issue for off-diagonal
  coefficients (`coef = 2 sym Gamma_jk`) when passing between the coefficient vector and `||.||_F`.
* Prop 6 notation: `T^_2` raw or minus `N`? The text subtracts `N` twice if `T^` is defined as in Section 7.
* Thm 4'(3): requires `M_theta > 0` on `Theta`, or use `M^+`.
* Thm 5(4): "worst-case regret up to `diam^2`" is a statement about the worst lift *and* world. Phrase it as
  `sup_{lift} sup_{world}`.
* Table 2 "both outcomes on open sets": plausible, but no evidence is given. Either say "observed" or cite the
  typical-rank and semialgebraic argument.
* Thm 1(6): the Pataki bound is weak here (rank <= 3 for `n = 4`, <= 5 for `n = 6`). Do not oversell it as
  making the rank cap irrelevant.
* Corollary 2 and Algorithm "centre" mode: no guarantee for `d >= 3`. Use the relaxed Chebyshev centre SDP of
  Eldar-Beck-Teboulle (2008) instead of the analytic centre, which has no relation to the regret criterion.

---

## 2. Novelty: what a knowledgeable referee will say

| result | verdict |
|---|---|
| Thm 4' (minimax linear rule = BLUP at the least favourable covariance; Gaussian ⇒ minimax among all estimators) | **Classical.** Robust Wiener filtering (Poor 1980; Kassam & Poor 1985; Verdú & Poor 1984), minimax MSE under covariance uncertainty (Eldar, Ben-Tal & Nemirovski 2005), and the Gaussian/affine Nash equilibrium of Nguyen, Shafieezadeh-Abadeh, Kuhn & Mohajerin Esfahani (MOR 2023). Present it as a lemma with citations. |
| Thm 5 (minimax regret = squared Chebyshev radius; `diam^2/4` lower bound) | **Abstract form classical**: competitive minimax/regret (Eldar & Merhav 2004), Chebyshev-centre estimation (Eldar, Beck & Teboulle 2008; Beck & Eldar 2007), Le Cam two-point bound. New only as an instantiation. The "factor 4 versus an arbitrary lift" is a nice *interpretation* of Burer-Monteiro restarts and should be used that way. |
| Thm 1 (identified set = fibre of the partial transpose; spectrahedron) | **New in this application, technically light.** It is PSD completion with linear constraints (Grone et al. 1984; Laurent's surveys). A referee will call the characterisation immediate. The real content is the structural identification: the tau-even part is identified and the tau-odd part is free. Cite partial identification in general (Manski 2003; Tamer 2010). The closest analogues are the unidentified cross-world covariance of potential outcomes, sharp variance bounds (Aronow, Green & Lee 2014), and Fréchet-Hoeffding bounds (Heckman, Smith & Clements 1997; Fan & Park 2010). The PPT/separability connection (Peres 1996; Horodecki et al. 1996) is a genuine, attractive observation for item 5. |
| Prop 1 / Thm 2 (only `sym K` identified; risk depends on the unidentified part only through `<skew L, D>`; **every symmetric rule has identified risk**) | **The most distinctive result.** Simple, but it is new, specific to counterfactual transport and practically useful (reuse risk is identifiable from factual data). Lead with it. |
| Thm 4 (projection of the virtual skew kernel `D*`; dichotomy; exact conditions for reuse and blind minimaxity) | **New and the paper's best theorem.** The abstract saddle point is classical, but the explicit `D*`, the dichotomy "symmetric equaliser vs boundary BLUP", and "reuse minimax iff `K_s = M` and `0 ∈ D`" are specific and testable. They also connect directly to the reuse-minimaxity result of Balestriero et al. Expect a referee to call the support-function-penalty form "standard robust-optimisation duality" (El Ghaoui & Lebret 1997). |
| Prop 3 (certificate of point identification) | **Standard technique**: dual-certificate plus injectivity, as in SDP uniqueness (Alizadeh-Haeberly-Overton) and low-rank recovery. Expect the comparison with universal rigidity (Connelly's PSD stress certificates; Alfakih). Fine as a proposition. Add (C2') and the linear rate (1.2(a)) to make it more than folklore. |
| Thm 3, Thm 6, Prop 6 (dual certificates; plug-in; split-sample bound) | **Mostly standard.** Conic duality, plus the support-function inference ideas of partial identification (Beresteanu & Molinari 2008; Imbens & Manski 2004; Chernozhukov, Hong & Tamer 2007; Kaido, Molinari & Stoye 2019). The split-sample linear certificate is simple and valid. Be explicit that it is a one-sided bound for a fixed rule, not a confidence set for the identified set. Also cite minimax-regret treatment choice under partial identification (Manski 2004/2007; Stoye 2012) as the decision-theoretic precedent. |
| Props 7, 8 (basis robustness and falsification) | **Modest.** Sensitivity-analysis style. Expect "`eps` is unknown, so this replaces one unverifiable input with another." |
| Cor 1 | Trivial extension. One sentence. |

**Summary for the referee report:** the contribution is the instantiation of classical robust and partial
identification machinery for counterfactual transport, with three pieces of genuinely specific structure (the
symmetric/skew split, identified risk of symmetric rules, the `D*` dichotomy) and a useful re-reading of
HH/Burer-Monteiro. That is enough for *Machine Learning* only if the paper is honest about what is classical and
the algorithm shows a concrete benefit.

**Citation check of the [C] items** (web search, 2026-12-07):

| citation | status | what it proves |
|---|---|---|
| Eldar & Merhav, "A competitive minimax approach to robust estimation of random parameters", IEEE TSP 52(7):1931-1946, 2004 | **verified** | Minimax-regret linear estimator under covariance uncertainty (known model matrix). It is about uncertain signal covariance, not cross-covariance, so cite it as the abstract form of Thm 5(1). |
| Eldar, Beck & Teboulle, "A minimax Chebyshev estimator for bounded error estimation", IEEE TSP 56(4):1388-1397, 2008; Beck & Eldar, SIMAX 2007 | **verified** | Chebyshev centre over an intersection of ellipsoids, with the SDP-relaxed Chebyshev centre. Use it for `d >= 3`. |
| Nguyen, Shafieezadeh-Abadeh, Kuhn & Mohajerin Esfahani, MOR 48(1):1-37, 2023 | **verified** | Nash equilibrium of an affine estimator and a Gaussian prior over Wasserstein balls. This is very close to Thm 4'(2). Must be cited. |
| Aronow, Green & Lee, Ann. Statist. 42(3):850-871, 2014 | **verified** | Sharp bounds on the unidentified cross-potential-outcome covariance. This is the closest analogue of "only part of the cross-world covariance is identified". |
| Sturm, "Error bounds for linear matrix inequalities", SIAM J. Optim. 2000 | **verified indirectly** (Sremac, Woerdeman & Wolkowicz, SIOPT 31(1), 2021; Drusvyatskiy, Li & Wolkowicz) | Hölder error bound with exponent `2^{-s}`, `s` the singularity degree. |
| Stoye, J. Econometrics 166(1):138-156, 2012; Beresteanu & Molinari, Econometrica 76(4):763-814, 2008 | **verified** | Minimax-regret treatment choice under partial identification; support-function inference. |
| Pataki 1998 (MOR 23(2)) rank of extreme points; Peres 1996 PRL / Horodecki 1996 PLA; Jung 1901; Sion 1958; Poor 1980 IEEE TAC; Kassam & Poor 1985 Proc. IEEE; Verdú & Poor 1984 | **not web-verified**, but standard and well known | As used in the document. Pataki: `rho(rho+1)/2 <= m` at extreme points. Check page numbers before citing. |
| "Robust Wiener filtering; minimax MSE under covariance uncertainty" (unnamed) | **must be named** | Use Poor 1980, Kassam & Poor 1985, and Eldar, Ben-Tal & Nemirovski, IEEE TSP 2005. |

---

## 3. Sufficiency for *Machine Learning*

**Editor point (1) (elementary theory; partial identification not used).** Largely answered. The set is now used
to bound risks (Thm 2), choose a rule (Thm 4), and set a limit for any procedure (Thm 5). A referee will still
call the core "classical robust estimation applied to a new set", so the paper must lead with the specific
structure: the symmetric/skew split, identified risk of reuse, and the `D*` dichotomy. It must also fix 1.2(a)
and 1.2(c) so that the estimation layer is not the weak point.

**Editor point (2) (knowledge not from data: the basis).** **Only partly answered.** Props 7 and 8 inflate the
bounds by an unknown `eps` and test only for misspecification that changes the moments. An honest framing is to
make the basis an explicit, *falsifiable modelling assumption*, with (i) the falsification test (Prop 8),
(ii) data-driven selection among nested bases by held-out factual likelihood, and (iii) bounds reported as a
function of `eps` (a sensitivity curve, in the style of Rosenbaum). Cor 1 shows that without *some* structural
assumption the blind rule is minimax, so the basis is necessary, not optional. Say this explicitly; it turns the
weakness into a theorem. A cheap and valuable addition: the identified set under a *union* of candidate bases,
`S = ∪_psi S_psi` with the products checked for falsification. Its interval is the hull of the per-basis
intervals, which removes the need to pick one basis.

**Editor point (3) (few environments; failed predictions; no algorithmic claim).** **Not answered without G5.**
On the existing real cells the new rule ties with HH. Constructed "gain + rotate" cells will look engineered
unless they are motivated physically (actuator cross-coupling or misalignment that varies with the command) and
fixed before the runs. The defensible algorithmic claims are:
(a) **stability**: PI-BLUP is deterministic and convex, while Burer-Monteiro restarts are bimodal, with up to 4
times the regret (Thm 5(4)). This is demonstrable on the existing `rd2` cells and the synthetic worlds.
(b) **certification**: valid upper bounds with coverage, and identified intervals that contain the measured risks.
(c) **diagnosis**: `lambda_min(T^) < 0` flags when the symmetric completion fails (the MIS cells, where `hh_sym`
collapses).
Drop the "registered predictions" format: it caused point (4).

**Editor point (4) (unclear message).** The outline in Section 11 is good. The one-sentence message works.

**Strongest honest framing.** *"What factual data identify about counterfactual transport: identified sets,
certified risk bounds, and minimax rules for linear counterfactual prediction."* The empirical role is
(i) verifying the theory (synthetic), (ii) certifying and explaining when HH/reuse are safe on real cells (narrow
sets, identified reuse risk), and (iii) showing the stability gain over the non-convex lift. Do not claim a better
predictor on existing cells.

**Will it clear desk review and survive peer review at *Machine Learning*?** Desk review: probably yes, if the
introduction is framed as above and the classical parts are cited up front. Peer review: borderline-to-positive.
The likely objections are (i) linear-Gaussian second-moment scope, (ii) a known basis, (iii) a gain shown only on
constructed cells, and (iv) "certified" not covering the mean-predictor error.

**What would most raise acceptance odds (ranked by value/cost):**

1. *(high value, low cost)* Fix the theory items in Section 4: Prop 3' with a linear rate, a correct Thm 6, the
   nugget replaced by `Theta`, and the scope of certification stated. This removes the referee's easy kills.
2. *(high, low)* A coverage experiment where the certificate is not trivially tight: non-symmetric rules,
   near-boundary worlds, sqrt-growth worlds, 500 reps (redesigned G6).
3. *(high, medium)* The G5 gain+rotate cells on a real simulator (2 to 3 cells, 3 seeds), physically motivated
   and fixed before the runs. This is the only route to an algorithmic gain on non-synthetic data.
4. *(high, low)* Stability results on existing cells: seed variance of HH restarts versus PI-BLUP, and the
   bimodality of lifts falling inside the identified interval.
5. *(medium, low)* The union-of-bases identified set plus the falsification test (answers point 2 more directly
   than Prop 7).
6. *(medium, medium)* A mean-predictor term in the certificate (Cauchy-Schwarz with a held-out MSE bound),
   making "certified" apply to the deployed predictor.
7. *(medium, high)* One more environment family beyond Ball-in-Cup and hand (e.g. a second DMC/MuJoCo task with
   randomised actuator faults). This raises ML relevance and answers "few environments".
8. *(low, medium)* The non-Gaussian fourth-cumulant identification remark. Keep it as a remark; do not develop it.

---

## 4. Required changes before implementation

### Must-fix
1. **Replace the "linear growth observed" claim** (Section 0 row 4, Thm 6(3), Section 10) with Prop 3'
   (tangent-cone condition / (C2')) and an explicit linear rate. Mention the sqrt(eta) counterexample
   (`check2.py`). Add `stable_pinned_certificate` to `pid.py` (a linear-algebra check of (C2')).
2. **Restate Thm 6(2)** for both regimes: Slater, and pinned under Prop 3'. Add the `O(eta^{1/2})` rate for `L^`.
   Say explicitly that the Slater version does not cover the real cells.
3. **Remove the nugget from the theory-facing rule.** Implement the unknown-`N` version via `Theta` (Prop 2),
   with its dual written out, or present the nugget arm as a heuristic outside the theorems.
4. **Define the estimand under binning** (bin-averaged risk of bin-constant rules) and state the scope of
   "certified" (transport component with exact means). Otherwise add the mean-error term (Section 3, item 6).
5. **Correct the Prop 6 paragraph** (the slack is sampling noise; the certificate is tight for symmetric rules)
   and redesign G6 as in item 2 of the ranking.
6. **Delete or prove** the Thm 1(2) "end of every interval for some rule" sentence.
7. **Name and cite the classical sources** (Section 2 table). Move Thm 4' and the abstract part of Thm 5 into a
   cited "Preliminaries: robust linear prediction" lemma, and claim only the structure (Prop 1, Thm 2, Thm 4,
   instantiations of Thm 5).
8. **Use a principled centre for `d >= 3`** (relaxed Chebyshev centre SDP) or restrict the regret rule to `d = 2`
   in the experiments. The analytic centre has no regret meaning.
9. **Fix the G5 cell specifications before running them** (world parameters, metrics, comparison arms). Decide
   now whether G5 is in the paper. Without it, write the paper as "theory + certification + stability", with no
   predictor-gain claim.

### Nice-to-have
* The union-of-bases identified set and a sensitivity curve in `eps` for Prop 7. Fix the gauge and factor-2
  issues in Prop 7.
* A figure of the identified interval against `||skew L||`, and the bimodal Burer-Monteiro restarts overlaid on
  the interval.
* The Jung-ratio statement in Thm 5(4) phrased as `sup_lift sup_world`.
* A sentence connecting Thm 4(5) to the reuse-minimaxity result of Balestriero et al. (their separate-channel
  family satisfies `K_s = M`, `0 ∈ D`?). Check this. If true, it is a strong selling point: their result becomes
  a corollary.
* Rename the "[V]" tags in the paper. Readers do not care about scratch-script verification. Keep it in a
  reproducibility appendix.

---

## Sources (web-verified citations)
- [Eldar & Merhav 2004 (Technion PDF)](https://www.ee.technion.ac.il/people/merhav/papers/robustestimation.pdf); [record](https://search.isc.ac/Inventory/49/1011608.htm)
- [Eldar, Beck & Teboulle 2008 (PDF)](https://www.tau.ac.il/~becka/CHfinal.pdf)
- [Nguyen, Shafieezadeh-Abadeh, Kuhn & Mohajerin Esfahani, arXiv 1911.03539](https://arxiv.org/abs/1911.03539v2); [MOR record](https://ideas.repec.org/a/inm/ormoor/v48y2023i1p1-37.html)
- [Aronow, Green & Lee 2014](https://projecteuclid.org/journals/annals-of-statistics/volume-42/issue-3/Sharp-bounds-on-the-variance-in-randomized-experiments/10.1214/13-AOS1200.pdf)
- [Sremac, Woerdeman & Wolkowicz, Error bounds and singularity degree in SDP](https://arxiv.org/pdf/1908.04357); [Drusvyatskiy, Li & Wolkowicz](https://sites.math.washington.edu/~ddrusv/SDP_ill.pdf)
- [Stoye 2012, J. Econometrics](https://econpapers.repec.org/RePEc:eee:econom:v:166:y:2012:i:1:p:138-156)
- [Beresteanu & Molinari 2008, Econometrica](https://ideas.repec.org/a/ecm/emetrp/v76y2008i4p763-814.html)
