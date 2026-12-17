VERDICT: PROOFS-FIXED

# Proof review: the results the re-scoped paper relies on

Scope: `paper_ml/main.tex` (Sections 2-4 and Appendices A, C, F), `paper_ml/supplementary.tex` and `supp_moved.tex`
(they contain no further theorem; they only point to the main text), the generalised identification theory G1-G5 of
`strengthen/PREREG_v4_3.md`, which inherits it from `PREREG_v4_2.md` §2, `PREREG_v4_1.md` §2 and `PREREG_v4.md` §2,
the module `strengthen/scripts/genkd.py`, and the certificate code (`bounds.py`, `w3_unit.py`, `w42_cert.py`,
`w42_grot.py`, `w42_dm.py`, `w42_w3synth.py`).

I re-derived every proof step by hand. I checked every claim that can be checked numerically with numpy/cvxpy
(CLARABEL, one thread), using scratch scripts outside the repository. They are summarised in §4.

**Why the verdict is PROOFS-FIXED.** No claimed main result is false. Two *stated* claims are false as written:

1. Appendix C ("Unknown fresh-noise covariance") says that for $p=0$ the blind rule is minimax. The minimax rule is
   in fact $I/2$.
2. The intermediate step of PREREG G2(3c) says the risk is maximised at a vertex $G\in\{0,M-N_{\mathrm{lb}}\}$. This
   is false for $d\ge2$.

Both have a complete corrected statement and proof below. The conclusion of G2(3c), "$q=1$ minimax $=I/2$ iff
$N_{\mathrm{lb}}\preceq M/2$", is true.

The other items are:
- one proof that is only numerical (Prop. `stable`(c)); an analytic proof is given below;
- a few unstated assumptions;
- wording overclaims;
- four code/statement mismatches (genkd `lid_constraints` off the support, no exact dual feasibility in
  `w42_cert.dual_at`, the grid-based `hi`, and the "conditional on $\|\rho\|\le B$" validity claim).

Each has a fix.

---

## 1. Results table

Status codes:
- **OK**: correct as stated and proved.
- **GAP**: proof incomplete; a fix is given.
- **UA**: unstated assumption.
- **WORD**: overclaim or imprecise wording.
- **WRONG**: false as written; a corrected statement is given.
- **CODE**: the code does not match the statement.

| # | Result (location) | Status | Action |
|---|---|---|---|
| 1 | Lemma `bin` (exactness of the bin-level model) | OK + UA | State $\E[\nu\mid H,a]=0$, $\mathrm{Cov}(\nu\mid H,a)=N$ (independent of $H$ and $a$), and $\nu\perp\xi\mid H$. The identification sentence needs A1 (§3.1). |
| 2 | Lemma `p1` (robust linear prediction) | OK | none |
| 3 | Lemma `p2` (minimax regret, Chebyshev centre, Jung) | OK | none |
| 4 | Prop. `split` | OK | none (A1, A2 are stated) |
| 5 | Thm `set` (1)-(6) | OK + WORD | (2): "$f$ free parameters" should be "contained in an affine space of dimension $f$" ($\calS$ can have lower dimension). |
| 6 | Examples `rotation`, `rotation2`, `mis` | OK | All algebra re-derived. Rotation example checked in closed form. |
| 7 | Fig. 1 caption and introduction ("squared error 2.00 / 1.60 / 6.40") | WORD | These are risks (expected squared errors). For the displayed $\varrho=(1,0)$ the squared errors are $0.80/0.64/2.56$ (§3.2). |
| 8 | Prop. `stable` (a), (b) | OK | none |
| 9 | Prop. `stable` (c) | GAP (proof is numerical only) | Analytic statement and proof in §3.3. It is stronger than stated: the width is at least of order $\eta^{1/2}$ *whenever* (C2$'$) fails. Checked numerically (slope 0.50). |
| 10 | Thm `necessity` | OK + WORD | The regret clause "is the squared Chebyshev radius" holds over the rotated class. Over all observationally equivalent worlds it is a lower bound ($O(r)$, extra drivers). Fix in §3.4. |
| 11 | Thm `risk` (1)-(4) | OK | none (interval checked numerically) |
| 12 | Thm `dual` | OK | Add: weak duality needs $Y\succeq Q$ *exactly*, so numerical certificates must be repaired (§3.8). |
| 13 | Thm `minimax` (1)-(6) | OK + small GAP in (3) | One sentence on why the projection world lies on the boundary (§3.5). Closed form (6) and SDP agree to $10^{-4}$ in 6 random worlds, 2 with an active clip. |
| 14 | Cor. `integrated` | OK + small GAP | Add the saddle-point step that makes the minimiser the BLUP family of one $\Gamma^\circ$ (§3.5). |
| 15 | Thm `regret` (1)-(5) | OK | none |
| 16 | Thm `regret` (6) | WORD | "certified bracket" holds up to the SDP solver tolerance on the support points. Say so. |
| 17 | Thm `plugin` (1)-(3) | OK | none (strong-convexity step verified) |
| 18 | Thm `plugin` (4) | OK (cited) | Rests on Sturm (2000). Acceptable as a cited consequence. |
| 19 | Thm `plugin` (5) | OK + UA | Needs the hypothesis of Lemma `bin` (mean error in the span of the basis) for "the target of $\hat T$ is the moment matrix of the augmented model". |
| 20 | Prop. `cert` (split-sample) | OK + UA | Needs exact $\tau$-evenness and $Y\succeq Q_L$ (repair as in `pid.dual_certificate`). Algorithm 1 uses the raw $\hat Y$ of the minimax SDP; repair it too. |
| 21 | Prop. `shift` | OK + UA | Add $\mathbb Q_b\ll\mathbb P_b$, A4 under both laws, and $\E_{\mathbb P}[w^2\|\varrho\|^4]<\infty$ (for the CLT). |
| 22 | Prop. `union` (1)-(3) | OK + UA | "$\tr C(a')$ is the same for all candidates" needs $a'\in\operatorname{supp}P_A$. Otherwise $C(a')=V\Gs V^\top$ extrapolates and depends on the candidate. |
| 23 | Prop. `union` (4) | WORD | State it as an inclusion of the zero-padded embedding (§3.6). |
| 24 | Prop. `misfit`, eq. (misfit1) | WORD | $R_{\mathrm{sig}}(L;\Gamma)$ must be at the basis part $\Gamma_\psi=BB^\top$ of the truth, not at a generic $\Gamma\in\calS$. |
| 25 | Prop. `misfit`, eq. (misfit2) | OK | Coefficient bound and $\tau$-even norm bound verified. `B_eps` uses $\eta_{\mathrm{basis}}(\bar\varepsilon)$; write $\bar\varepsilon$. |
| 26 | Breakdown value $\varepsilon^*$ (after Prop. `misfit`) | GAP | The identified reuse risk is computed at $\tilde T$, not at $\Pi_+\Gamma_\psi$. Corrected inequality in §3.7. |
| 27 | App. C: set $\Theta$, risk formula, dual (dualN) | OK | Re-derived: $\langle Q_L,-E_{00}\otimes N\rangle+\tr LNL^\top=\tr[N(L+L^\top-I)]$. |
| 28 | App. C: "for $p=0$ ... the blind rule is minimax" | **WRONG** | The minimax rule is $I/2$ (when $N_{\mathrm{lb}}\preceq M/2$, always for $N_{\mathrm{lb}}=0$), with risk $\tr M/4$. The blind rule's worst case is $\tr(M-N_{\mathrm{lb}})$. Numerically: blind $[0,1.5]$, $I/2$ constant $0.375=\tr M/4$, SDP returns $I/2$. Replacement in §3.9. |
| 29 | PREREG G1 (ker $D$ governs identification, A1 not required) | OK | Sufficiency always holds. The converse needs strict feasibility (stated in v4.1). |
| 30 | PREREG G2(1)-(2) ($\mathcal L_{\mathrm{id}}$ affine) and genkd `lid_constraints` | OK if $a'\in\operatorname{supp}P_A$ (stated in G2) + CODE | General correct form: right-hand side $\tr(VXV^\top)$, not $-\tr Z$. The code does not check $a'\in\operatorname{supp}$. Counterexample: support $\{0,1\}$, $a'=2$. The code's $L_{\mathrm{id}}$ has non-constant risk ($dR/dt=1.63$). Fix in §3.10. |
| 31 | PREREG G2(3) ($L_{\mathrm{id}}$ best among identified-risk rules) | OK | none |
| 32 | PREREG G2(3b) (unknown noise: $\sym L=I/2$; A1 gives $\{I/2\}$ for any $d$; $\emptyset$ cases) | OK + WORD | "$\{I/2\}$" needs $\varphi(a)\ne\varphi(a')$. For $q=1$ or $\varphi(a)=\varphi(a')$, $\mathcal L_{\mathrm{id}}=\{I/2+S:S\text{ skew}\}$, although $L_{\mathrm{id}}=I/2$. Checked: A1 with $d=2,3$ gives $\{I/2\}$ (rank $d^2$). poly2 with $a\ne a'$ is empty. Binary cross-code is empty; same-code is non-empty. |
| 33 | PREREG G2(3c) intermediate step ("risk maximised at $G\in\{0,M-N_{\mathrm{lb}}\}$") | **WRONG** | False for $d\ge2$. With $L=\mathrm{diag}(0.2,0.8)$ and $A=I$, the maximum is $0.6$ at $G=\mathrm{diag}(1,0)$, while both vertices give $0$. Corrected proof in §3.11. |
| 34 | PREREG G2(3c) conclusion ("$q=1$ minimax $=I/2$ iff $N_{\mathrm{lb}}\preceq M/2$"; scalar $(1-n_{\mathrm{lb}}/m)$) | OK (with the new proof) | Both directions checked: genkd SDP $=I/2$ when $\lambda_{\min}(M/2-N_{\mathrm{lb}})\ge0$. When it fails (e.g. $-0.62$, $-0.22$), the rule is $G^\circ M^{-1}\ne I/2$ ($|L-I/2|=0.29, 0.15$). It agrees with $G^\circ M^{-1}$ to $10^{-5}$. T0(d2) tests only the "if" direction. |
| 35 | PREREG "equal noise across actions" assumption | OK | It is necessary: $(-E_{00}\otimes Z,Z)\in\ker D$ uses $c^l_{00}=[l=0]$ and $N$ entering $l=0$ only. Stated correctly. Also state it in the paper's model (1) as part of A2, since $\nu$'s covariance is silently taken action-independent there. |
| 36 | PREREG "A2 excess $2\tr(LU)$" | OK | Re-derived: $\E\|u'-Lu\|^2-\E\|(I-L)s\|^2=2\tr(LU)$. |
| 37 | PREREG G2(5)-(6) dual and minimax SDP, genkd `certificate`/`minimax` | OK | The code matches: $\lambda_0\succeq L^\top L$ via a Schur LMI, $\tr(LN_{\mathrm{lb}}L^\top)$, $\eta\|\lambda\|_{W^{-1}}$. |
| 38 | genkd `fit_moments` ($\eta_n$) | OK | $\chi^2_{\dim}\lambda_{\max}(W^{1/2}\Sigma W^{1/2})$ circumscribes the Wald ellipsoid in $\|\cdot\|_W$. Off-diagonal multiplicity 2 is handled correctly. |
| 39 | genkd `reduce_products` | OK + UA | The relations are exact *on the sample*. A small or degenerate support sample can create spurious relations. Require the sample to be the (finite) support itself, or large. |
| 40 | PREREG G5 (betting certificate) | OK as a theorem with $g\le\mathrm{hi}$ a.s. + WORD | "Valid conditional on $\|\rho\|\le B$, exceedances counted as failures" is **not** a valid guarantee. Counterexample: $P(\text{miss and no exceedance})=0.68$ at $\delta=0.05$. Rewording in §3.12. |
| 41 | `bounds.ucb_bet` (Waudby-Smith & Ramdas) | OK | $\lambda_i$ is predictable and the factors are $\ge1-c>0$. The capital is nondecreasing in $m$ (proved in §3.12), so the bisection is valid. Coverage 0.9975 on a bounded test. "Hedged capital" is really one-sided PrPl capital. Validity is unaffected; fix the name. |
| 42 | `w42_cert.g_range` / `w3_unit.g_range` (hi on a $41\times41$ grid) | CODE | $\sup_a\lambda_{\max}W(a)$ over the continuous box can exceed the grid maximum. Then $g>\mathrm{hi}$ is clipped downward, which is anti-conservative. Add a margin (§3.12) or count $g_i>\mathrm{hi}$ as exceedances. |
| 43 | `w42_cert.dual_at` (used by `w42_dm.py`) | CODE | $D^*\lambda\succeq Q$ holds only to solver tolerance, so weak duality is not exact. `pid.dual_certificate` / `feasible_Y` (GROT, synthetic) do repair it. Repair in §3.8. |

---

## 2. Overall assessment

The core chain of the re-scoped paper is sound:
1. ker $D$ determines which linear functionals are identified.
2. The rules with identified risk form an affine subspace $\mathcal L_{\mathrm{id}}$.
3. Its known-noise specialisation is $L_{\mathrm{sym}}$ under A1.
4. Conic duality gives an SDP bound.
5. A split-sample or betting certificate bounds the risk.

Under the stated assumptions every step is correct. The classical lemmas (P1, P2) are correctly proved. The new
theorems (`split`, `set`, `risk`, `dual`, `minimax`, `regret`, `plugin`(1)-(3), `necessity`) have complete and correct
proofs. I verified the numerically checkable identities independently: Pythagoras, the $d=2$ formula for $\delta^*$,
minimax SDP $=$ projection formula, primal $=$ dual, and the sharp interval.

Two places need changes before submission:
- **Unknown noise.** Replace the false sentence of Appendix C. Replace the vertex argument of G2(3c) with the
  saddle-point argument.
- **Certificate.** State the betting theorem with an almost-sure bound. Make `hi` a true bound over the continuous
  action set. Make every certificate exactly dual-feasible before it is used.

---

## 3. Details and paste-ready corrections

### 3.1 Lemma `bin`: assumptions to add

Paste into the model paragraph (after eq. (1)):

```latex
The fresh noise satisfies $\E[\nu\mid H,a,\xi]=0$ and $\mathrm{Cov}(\nu\mid H,a,\xi)=N$, the same matrix for every
context and every action (equal noise across actions).
```

In the proof of Lemma `bin` replace "and A1 give the identification" with "and, under A1, the coefficient matching
of (\ref{eq:moments}) gives the identification".

### 3.2 Figure 1 caption and introduction (wording)

For $a=-0.5$, $a'=0.5$, $\varrho=(1,0)$:
- World A gives $G(a')G(a)^{-1}\varrho=(0.6I+0.8J)\varrho=(0.6,0.8)$.
- The squared errors of reuse, the symmetric rule and the World-B prediction *for this $\varrho$* are $0.80$, $0.64$
  and $2.56$.
- The numbers $2.00$, $1.60$, $6.40$ are the risks: $2(a'-a)^2$, $2(a'-a)^2/(1+a^2)$ and $8(a'-a)^2/(1+a^2)$.

Replace "In World A the squared error is" with "In World A the risk (expected squared error) is". In the introduction
replace "has squared error $6.4$ in the other" with "has risk $6.4$ in the other". The ratio $3.2$ is the same either
way.

### 3.3 Prop. `stable`(c): analytic statement and proof

```latex
\item[(c)] If (C2$'$) fails, the relaxed set is wide at rate $\eta^{1/2}$: let $X\in\mathcal V_-\setminus\{0\}$ with
$PXP=0$, let $\lambda_+$ be the smallest positive eigenvalue of $\Gamma_0$ and $c=2\norm{X}_{\mathrm{op}}^2/\lambda_+$.
Then for $0\le\eta\le c\sqrt{\bar n}\,t_0^2$, $t_0=\lambda_+/(2\norm{X}_{\mathrm{op}})$,
\[
\sup\{\norm{\Gamma-\Gamma_0}_F:\Gamma\in\calS_\eta(\Gs)\}\ \ge\ \norm{X}_F\,\big(\eta/(c\sqrt{\bar n})\big)^{1/2}.
\]
In particular, if (C1) and (C2) hold and (C2$'$) fails, $\calS=\{\Gamma_0\}$ but the relaxed set has width at least of
order $\eta^{1/2}$; together with (b), under (C1) the linear rate holds if and only if (C2$'$) holds.
```

Proof:

```latex
Work in an orthonormal basis adapted to $\mathrm{range}\,\Gamma_0\oplus\mathrm{Ker}$, so
$\Gamma_0=\mathrm{diag}(\Lambda,0)$ with $\Lambda\succeq\lambda_+I$ and, since $PXP=0$,
$X=\left(\begin{smallmatrix}X_{RR}&X_{RK}\\X_{KR}&0\end{smallmatrix}\right)$. For $t\in(0,t_0]$ put
$\Gamma_t=\Gamma_0+tX+ct^2I$. Its $\mathrm{Ker}$ block is $ct^2I\succ0$, and its Schur complement is
$\Lambda+tX_{RR}+ct^2I-c^{-1}X_{RK}X_{KR}\succeq(\lambda_+-t\norm{X}_{\mathrm{op}}-\lambda_+/2)I\succeq0$, so
$\Gamma_t\succeq0$. Because $X$ is $\tau$-odd and $I$ is $\tau$-even, $\Pi_+\Gamma_t-\Gs=ct^2I$, of Frobenius norm
$ct^2\sqrt{\bar n}$. Choosing $t=(\eta/(c\sqrt{\bar n}))^{1/2}$ gives $\Gamma_t\in\calS_\eta(\Gs)$, and since
$X\perp I$, $\norm{\Gamma_t-\Gamma_0}_F\ge t\norm{X}_F$.
```

Numerical check: $q=d=2$; $\Gamma_0$ supported on coordinates 2 and 4; $\mathrm{Ker}=\mathrm{span}(e_1,e_3)$ is
isotropic for $X_0$; (C1) holds with $\Omega=\mathrm{diag}(1,0,1,0)$. The widths at
$\eta=10^{-2},\dots,10^{-5}$ have log-slope exactly $0.50$, and $c=2$ suffices.

### 3.4 Thm `necessity` (wording)

Observationally equivalent worlds include $G(\cdot)O(\cdot)$ with $O$ in $O(r)$ (not only $SO(r)$). They also include
worlds with extra drivers, whose kernels are $G(a')\Theta G(a)^\top$ for every contraction $\Theta$. Replace the last
clause with:

```latex
and, over the rotated worlds, the minimax regret is the squared Chebyshev radius of
$\mathrm{conv}\{G(a')\mathcal QG(a)^\top:\mathcal Q\in SO(r)\}$; over all worlds with the same factual laws it is at
least this, and no data reduce it.
```

The blind-rule part is unchanged: the prior lower bound uses a subclass, and the blind risk $\tr C(a')$ is constant
over every world.

### 3.5 Thm `minimax`(3) and Cor. `integrated`: missing sentences

(3): add to the proof:

```latex
If $D^*\notin\calD$, $D^\circ$ lies on the relative boundary of $\calD$. If $\calS$ contains a positive definite
matrix and some $w_{jk}\neq0$, the map $\Pi_-\Gamma\mapsto D_\Gamma$ is onto $\mathrm{Skew}(d)$ and $\calD$ has interior,
so every $\Gamma$ with $D_\Gamma=D^\circ$ lies on the relative boundary of $\calS$ and is singular; otherwise every
element of $\calS$ is singular. In both cases the world of $D^\circ$ is a boundary (rank-deficient) world.
```

Corollary: add:

```latex
$\max_{\calS}\E_\pi R(L(\cdot);\cdot)$ is strongly convex in the family $L(\cdot)$ (its quadratic part
$\E_\pi\tr LML^\top$ does not depend on $\Gamma$), so it has a unique minimiser $L^\circ(\cdot)$. With $\Gamma^\circ$ a
maximiser of the concave dual, $\E_\pi R(L^\circ;\Gamma^\circ)\le\mathsf v=\min_L\E_\pi R(L;\Gamma^\circ)$, so
$L^\circ$ minimises $\E_\pi R(\cdot;\Gamma^\circ)$, that is, $L^\circ(a,a')=K_{\Gamma^\circ}(a',a)M(a)^{-1}$
$\pi$-a.e.
```

### 3.6 Prop. `union`: assumption and part (4)

Add to the hypotheses "and $a'\in\operatorname{supp}P_A$" (or "the query action lies in the factual support").
Replace (4) with:

```latex
\item[(4)] For nested candidates $\psi\subset\psi^+$, both satisfying A1, the zero-padded embedding of $\calS^\psi$
into the coefficient space of $\psi^+$ is contained in $\calS^{\psi^+}$; hence $\Ks^{\psi}+\calD^\psi\subset
\Ks^{\psi^+}+\calD^{\psi^+}$ and every risk interval and minimax value is non-decreasing from $\psi$ to $\psi^+$.
```

### 3.7 Prop. `misfit`: wording, and a corrected breakdown inequality

In (misfit1) replace $R_{\mathrm{sig}}(L;\Gamma)$ by $R_{\mathrm{sig}}(L;\Gamma_\psi)$, with $\Gamma_\psi=BB^\top$ the
coefficient covariance of the basis part $G_\psi$ of the true loading. In (misfit2) write
$\eta_{\mathrm{basis}}(\bar\varepsilon)$.

The breakdown paragraph compares with "the identified reuse risk $R_{\mathrm{reuse}}$". That quantity is computed from
$\tilde T$, not from $\Pi_+\Gamma_\psi$, and they differ by up to $\eta_{\mathrm{basis}}$. Corrected text:

```latex
With $N=0$ and $L=I$, (\ref{eq:misfit1}) gives $\sqrt{\tilde R_{\mathrm{reuse}}}\ge\sqrt{R(I;\Gamma_\psi)}-2\varepsilon$,
and $R(I;\Gamma_\psi)\ge R^-_{\mathrm{reuse}}(\varepsilon):=\min_{\calS_{\eta_{\mathrm{basis}}(\varepsilon)}(\tilde T)}
R(I;\cdot)\ge R(I;\tilde T)-\norm{\Pi_+Q_I}_F\,\eta_{\mathrm{basis}}(\varepsilon)$. Transport therefore beats reuse
whenever $\sqrt{B_\varepsilon(\Lo)}<\sqrt{R^-_{\mathrm{reuse}}(\varepsilon)}-2\varepsilon$, and $\varepsilon^*$ is the
root of $\sqrt{B_\varepsilon(\Lo)}+2\varepsilon=\sqrt{R^-_{\mathrm{reuse}}(\varepsilon)}$.
```

The values $\breakNewA$ and $\breakNewB$ in supplementary Table S (g4curve) must be recomputed with
$R^-_{\mathrm{reuse}}$. The direction is a smaller $\varepsilon^*$.

### 3.8 Exact dual feasibility (Thm `dual`, Prop. `cert`, G5; `w42_cert.dual_at`, minimax $\hat Y$)

Weak duality needs $Y\succeq Q_L$ and $Y=Y^\tau$ exactly. A solver output satisfies them only to tolerance. Add to
Prop. `cert`:

```latex
Before use, $Y$ is replaced by $\Pi_+Y+s I$ with $s=\max\{0,-\lambda_{\min}(\Pi_+Y-Q_L)\}$ ($I$ is $\tau$-even),
which is exactly feasible.
```

`pid.dual_certificate` and `feasible_Y` already do this; `w42_cert.dual_at` does not. In the general (genkd)
parametrisation, use $\lambda_l\leftarrow\lambda_l+s\,\E_\pi[h_l(a)]\,I_d$. Then
$D^*_\Gamma(\lambda)\leftarrow D^*_\Gamma(\lambda)+s\,(\E_\pi[\varphi\varphi^\top]\otimes I_d)$, which is positive
definite when the features are linearly independent on the support. Take

$$s=\max\Big\{0,\ -\lambda_{\min}\big(P^{-1/2}(D^*\lambda-Q)P^{-1/2}\big),\ [\text{unknown noise}]\ -\lambda_{\min}(\lambda_0-L^\top L)\Big\},\qquad P=\E_\pi[\varphi\varphi^\top]\otimes I_d.$$

The paper's Algorithm 1 uses the minimax SDP's $\hat Y$ directly for the certificate; apply the same repair there.

### 3.9 Appendix C, unknown noise with $p=0$: replacement text (claim #28 is false)

Current text: "for $p=0$ the kernel ranges over the order interval $\{0\preceq K\preceq T_{00}\}$, with $T_{00}$ the
$(0,0)$ block of $\Gamma_T$, and the blind rule is minimax."

Counterexample: $M=\left(\begin{smallmatrix}1&.3\\.3&.5\end{smallmatrix}\right)$, $N_{\mathrm{lb}}=0$. The blind
rule's risk ranges over $[0,1.5]$. The risk of $I/2$ is constant at $0.375=\tr M/4$. The minimax SDP returns $I/2$.

Replace with:

```latex
For $p=0$ the signal covariance $G=\Gamma_{00}$ ranges over the order interval
$\mathcal G=\{0\preceq G\preceq M-N_{\mathrm{lb}}\}$, and $R(L;G)=\tr[G(I-L-L^\top)]+\tr(LML^\top)$. The minimax rule is
$L^\circ=G^\circ M^{-1}$ with $G^\circ$ the unique maximiser of the strictly concave $\tr G-\tr(GM^{-1}G)$ over
$\mathcal G$. It equals $I/2$, with the same risk $\tr M/4$ in every admissible world, if and only if
$N_{\mathrm{lb}}\preceq M/2$, in particular always when $N_{\mathrm{lb}}=0$. The blind rule has worst-case risk
$\tr(M-N_{\mathrm{lb}})$ and is minimax only if $M=N_{\mathrm{lb}}$. This is the classical indeterminacy between shared
and fresh variation: without a lower bound on the fresh noise, the minimax rule shrinks the observed residual by half.
```

The proof is §3.11.

### 3.10 PREREG G2(1)-(2) and genkd `lid_constraints`: the general constraint

For $(X,Z)\in\ker D$ and $a\in\operatorname{supp}P_A$ (always true for the executed action):

$$R(L;\Gamma+tX,N+tZ)-R(L;\Gamma,N)=t\big[\tr(VXV^\top)-2\langle L,VXU^\top\rangle+\tr(L(UXU^\top+Z)L^\top)\big]=t\big[\tr(VXV^\top)-2\langle L,VXU^\top\rangle\big],$$

because $UXU^\top+Z=\sum_l h_l(a)D_l(X,Z)=0$. Hence

```latex
\mathcal L_{\mathrm{id}}=\{L:\ 2\langle L,VXU^\top\rangle=\tr(VXV^\top)\ \text{for all }(X,Z)\in\ker D\},
```

which reduces to the registered form $2\langle L,VXU^\top\rangle=-\tr Z$ when $a'\in\operatorname{supp}P_A$ (or,
more generally, when the product relations used by $D$ also hold at $a'$). The quadratic terms cancel because of $a$
alone, so $\mathcal L_{\mathrm{id}}$ is affine for every $a'$.

Code fix in `genkd.GenKD.lid_constraints`: replace `rhs.append(-np.trace(Z))` with
`rhs.append(float(np.trace(V @ X @ V.T)))`. The two are identical for every confirmatory design: polynomial relations
hold identically, and the binary code is queried on its support. The change matters only for off-support queries.

Counterexample to the current code: $\varphi=(1,a)$ on the support $\{0,1\}$, so $a^2=a$ there; $a=0$, $a'=2$, known
noise. The code returns $\sym L=0$, and the risk of that rule changes along a ker-$D$ direction at rate $1.63$. The
correct condition gives $\sym L=-I$.

Also add to G2(3b), for precision: "$\mathcal L_{\mathrm{id}}=\{I/2\}$ when $\varphi(a)\neq\varphi(a')$. When
$\varphi(a)=\varphi(a')$ (including $q=1$), $\mathcal L_{\mathrm{id}}=\{I/2+S:S\text{ skew}\}$ and
$L_{\mathrm{id}}=I/2$." The reason: $K$ is then symmetric, so $R(I/2+S)=\tr M/4+\tr(SMS^\top)$.

### 3.11 PREREG G2(3c), unknown noise with $q=1$: corrected proof (claim #33 is false, #34 true)

The vertex claim is false. For fixed $L$ and $S_L=I-L-L^\top$,
$\max_{0\preceq G\preceq A}\tr(GS_L)=\tr\big((A^{1/2}S_LA^{1/2})_+\big)$, attained at
$G=A^{1/2}\Pi_+A^{1/2}$ where $\Pi_+$ projects onto the positive eigenspace of $A^{1/2}S_LA^{1/2}$. This is a vertex
only when $S_L$ is semidefinite. Example: $L=\mathrm{diag}(0.2,0.8)$, $A=I$ gives maximum $0.6$ at
$\mathrm{diag}(1,0)$, against $0$ at both vertices.

Statement and proof to paste:

```latex
\begin{proposition}[$q=1$, unknown noise]
Let $M\succ0$, $0\preceq N_{\mathrm{lb}}\preceq M$, $\mathcal G=\{0\preceq G\preceq M-N_{\mathrm{lb}}\}$ and
$R(L;G)=\tr G-2\tr(LG)+\tr(LML^\top)$ (exact set, $\eta=0$). The minimax rule is unique and equals $G^\circ M^{-1}$,
where $G^\circ$ is the unique maximiser of $f(G)=\tr G-\tr(GM^{-1}G)$ on $\mathcal G$. It equals $I/2$ if and only if
$N_{\mathrm{lb}}\preceq M/2$, and then its risk is $\tr M/4$ for every $G\in\mathcal G$. For $d=1$ it is
$\min\{1/2,\,1-n_{\mathrm{lb}}/m\}$.
\end{proposition}
\begin{proof}
$R$ is affine in $G$ on the compact convex $\mathcal G$ and strictly convex in $L$, so by Sion's theorem
$\min_L\max_{\mathcal G}R=\max_{\mathcal G}\min_LR=\max_{\mathcal G}f$, the inner minimiser being $GM^{-1}$.
$\max_{\mathcal G}R(\cdot;G)$ is strictly convex, so it has a unique minimiser $L^\circ$; with $G^\circ$ maximising
$f$, $R(L^\circ;G^\circ)\le\max_{\mathcal G}R(L^\circ;\cdot)=f(G^\circ)=\min_LR(L;G^\circ)$, so $L^\circ=G^\circ M^{-1}$.
$f$ is strictly concave ($\tr GM^{-1}G=\norm{M^{-1/2}G}_F^2$), and its unconstrained maximiser solves
$M^{-1}G+GM^{-1}=I$, that is $G=M/2$. Hence $G^\circ=M/2$, equivalently $L^\circ=I/2$, if and only if $M/2\in\mathcal G$,
that is $N_{\mathrm{lb}}\preceq M/2$. At $L=I/2$, $I-L-L^\top=0$ and $R=\tr M/4$. For $d=1$,
$G^\circ=\min\{m/2,m-n_{\mathrm{lb}}\}$.
\end{proof}
```

The sentence "(η > 0 loosens the condition)" should become "under the relaxation $M$ also varies, and the condition is
checked on the computed rule". T0(d2) tests only the "if" direction for matrices. Adding the converse (a draw with
$\lambda_{\min}(M/2-N_{\mathrm{lb}})<0$ gives $L\ne I/2$ and $L=G^\circ M^{-1}$) would pin the whole statement. I ran
this converse check here; it holds.

### 3.12 G5 (betting certificate): theorem, proof, and the two code/wording issues

Statement to paste (known noise; under unknown noise drop the shift and add $\lambda_0\succeq L^\top L$):

```latex
\begin{theorem}[betting certificate]
Let $(H_i,a_i,\varrho_i)_{i\le n}$ be i.i.d., with $a_i\sim\pi$ independent of $(H_i,\xi_i,\nu_i)$ (A4) and
$A=\E_\pi[h(a)h(a)^\top]\succ0$ known. Assume the model is correct (basis and equal noise across actions). Let $(L,\lambda)$
be fixed independently of these data with $D^*_\Gamma(\lambda)\succeq Q_L$ exactly. Put
$W(a)=\sum_l(A^{-1}h(a))_l\lambda_l$, $g_i=\varrho_i^\top W(a_i)\varrho_i$ and
$s=-\langle\lambda_0,N\rangle+\tr(LNL^\top)$, and assume $g_i\le\mathrm{hi}$ almost surely. Let $U_n$ be the
one-sided predictable-plug-in betting bound at level $\delta$ computed from $g_1,\dots,g_n$ with range
$[\mathrm{lo},\mathrm{hi}]$. Then $\Pr\{R(L;\Gamma_0,N)>U_n+s\}\le\delta$ for every $n$.
\end{theorem}
\begin{proof}
(i) By the known design, $\E[(A^{-1}h(a))_l\,\varrho\varrho^\top]=\sum_{l'}(A^{-1}\E[hh^\top])_{ll'}m_{l'}=m_l$, so
$\E g=\sum_l\langle\lambda_l,m_l\rangle$. (ii) Weak duality (Theorem~\ref{thm:dual} in the general form) gives
$R(L)\le\sum_l\langle\lambda_l,m_l\rangle+s$. (iii) Let $x_i=\max\{0,(g_i-\mathrm{lo})/(\mathrm{hi}-\mathrm{lo})\}\le1$,
with mean $\theta_x\ge(\E g-\mathrm{lo})/(\mathrm{hi}-\mathrm{lo})$. For $m\in[0,1)$ let
$K_t(m)=\prod_{i\le t}\{1+\lambda_i(m)(m-x_i)\}$ with $\lambda_i(m)=\min\{\tilde\lambda_i,c/(1-m)\}$, $c<1$ and
$\tilde\lambda_i\ge0$ predictable. Every factor is at least $1-c>0$, and at $m=\theta_x$ the process is a nonnegative
martingale, so by Ville's inequality $\Pr\{\max_{t\le n}K_t(\theta_x)\ge1/\delta\}\le\delta$. (iv) Each factor is
nondecreasing in $m$: it is affine with positive slope where the cap is inactive, and where
$\lambda_i=c/(1-m)$ its derivative is $c(1-x_i)/(1-m)^2\ge0$. The cap is continuous. Hence $\{m:\max_tK_t(m)\ge1/\delta\}$
is an up-set, and $U_n$ is (up to the bisection tolerance, which only increases it) its infimum mapped back to the
$g$ scale. On the complement of the Ville event, $\theta_x$ is not rejected, so
$U_n\ge\mathrm{lo}+(\mathrm{hi}-\mathrm{lo})\theta_x\ge\E g$. Combine with (ii).
\end{proof}
```

**Wording, "valid conditional on $\|\rho\|\le B$; exceedances counted as failures".** This is not a guarantee.
Counterexample: $g\in\{0,500\}$ with $P(500)=0.002$, so $\E g=1$; $\mathrm{hi}=1$; $n=200$; $\delta=0.05$. Then
$P(\text{miss})=1$ and $P(\text{miss and no exceedance})=0.68$. Clipping at $\mathrm{hi}$ lowers the mean, and a sample
without an exceedance is exactly the case in which the bound is too low. Paste instead:

```latex
In GROT and the synthetic worlds no deterministic bound exists; the certificate is valid under the assumption
$\norm{\varrho}\le B$ almost surely, with $B$ fixed on fold B. Exceedances on fold C are reported as evidence against
this assumption; they do not turn the bound into a guarantee.
```

The prereg gate C1 may keep counting exceedances as failures as a convention. The paper must not call that validity.

**Code, `hi` on a grid.** `g_range` takes $\max_g\lambda_{\max}W(a_g)$ over a $41\times41$ grid. The theorem needs
$\sup_{a\in[-1,1]^k}$. Valid fix: with grid spacing $h_g$,

$$\mathrm{hi}=B^2\max\Big\{0,\ \max_g\lambda_{\max}W(a_g)+\tfrac{h_g\sqrt k}{2}\sum_l\operatorname{Lip}(c_l)\,\|\lambda_l\|_{\mathrm{op}}\Big\},\qquad c(a)=A^{-1}h(a),$$

where $\operatorname{Lip}(c_l)$ is the bound of $\|\nabla c_l\|_2$ on the box ($c_l$ is a polynomial of degree at most 2
for linear features). Alternatively, count $g_i>\mathrm{hi}$, not only $\|\varrho_i\|>B$, as exceedances.

The same applies to the I3 range penalty, which is computed on a $21\times21$ grid with the range checked on
$41\times41$. `W_range` in `w3_unit.py` already adds a 2% margin; that margin is also heuristic.

Other remarks on the certificate code:
- `ucb_bet` is a one-sided capital, not the two-sided "hedged" capital of Waudby-Smith & Ramdas. Rename it. Validity
  is unaffected.
- Only $g\le\mathrm{hi}$ matters for validity; the lower clip at `lo` is conservative.
- In `w3_unit.py` the per-bin certificates are pooled with fold-C bin frequencies, so the certified quantity is the
  risk under the fold-C context law; the measured risk weights bins by evaluation parents. State this.

---

## 4. Numerical checks run for this review

Scripts are in the session scratchpad, not in the repository: `chk1.py` to `chk5.py` under
the session scratch directory (`${TMPDIR:-/tmp}`).

- **chk1**
  - Vertex counterexample for G2(3c): maximum $0.600$ against vertices $0, 0$.
  - $q=1$ unknown noise: genkd minimax equals $I/2$ iff $\lambda_{\min}(M/2-N_{\mathrm{lb}})\ge0$, and equals
    $G^\circ M^{-1}$ to $\le10^{-5}$ in every case.
  - Appendix C $p=0$: blind $[0,1.5]$, $I/2$ constant $0.375$, minimax $=I/2$.
- **chk2**
  - Unknown noise under A1 gives $\mathcal L_{\mathrm{id}}=\{I/2\}$ for $d=2,3$.
  - poly2 with $a\ne a'$ is empty; binary cross-code is empty; same-code is non-empty.
  - Off-support counterexample for `lid_constraints`.
- **chk3**: six random $q=3$, $d=2$ worlds.
  - $D^*=\delta^*J$ holds, which checks the formula of Theorem `minimax`(6).
  - The exact-set minimax SDP value equals $\Rplus(\Lsym)-(\delta^*-\delta^\circ)^2\tr M^{-1}$ (5 digits), and the
    rule equals $(\Ks+\delta^\circ J)M^{-1}$ to $\le10^{-4}$. Two worlds have an active clip.
  - Primal equals dual (Theorem `dual`) to 5 digits.
  - The interval of Theorem `risk`(3) matches the SDP.
- **chk4**: the Prop. `stable`(c) construction. Log-slope $0.50$ over four decades. The analytic $c=2$ works.
- **chk5**: `ucb_bet` coverage $0.9975$ on bounded Beta data at $\delta=0.05$. The tail counterexample to the
  "conditional" wording.

By hand: Lemma P1/P2 proofs, Thm `set`, Prop. `split`, Thm `risk`(1)-(4), Thm `regret`(1)-(5), Thm `necessity`
(prior on signed diagonals in $SO(r)$), Thm `plugin`(1)-(3), Prop. `stable`(a),(b), Prop. `cert`/`shift`, Prop.
`union`(1)-(3), Prop. `misfit` (coefficient and $\tau$-even norm bounds), App. C risk formula and (dualN), Examples
`rotation`/`rotation2` (all closed forms, including $2(a'-a)^2/(1+a^2)$ and $\diam_M^2=8(a'-a)^2/(1+a^2)$), and the
A2-excess identity $2\tr(LU)$.

Not checked: Thm `plugin`(4) beyond the citation of Sturm (2000), and the size of the lack-of-fit test (which the
paper explicitly does not claim).
