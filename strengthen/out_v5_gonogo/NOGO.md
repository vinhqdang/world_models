# v5 go/no-go: G2F with hybrid genomic features — NO-GO (UNWINNABLE)

Date 2026-12-17. Rule: `RULE_written_before_running.txt` (SHA-256 in `RULE_SHA256.txt`; written 17:42 UTC, before
`g2f_core_v5.py` and `g2f_prefreeze_v5.py` existed and before any yield or moisture value was read for this design; the output
JSON is from 18:32 UTC). Run: `python3 -I scripts/g2f_prefreeze_v5.py` (2 880 s on 4 single-thread workers). Output
`g2f_prefreeze_v5.json`, tables in `g2f_prefreeze_v5_summary.txt`, log `g2f_prefreeze_v5.log`. The smoke run on synthetic data
(`g2f_prefreeze_v5_smoke.json`) checked only the plumbing.

## Data

- Genotypes: `5_Genotype_Data_All_Years.vcf.zip` from the same PDDL record (DOI 10.25739/tq5e-ak26); 4 928 hybrids x 437 214
  variants. Every 20th variant was kept (21 860); after MAF >= 0.05 and missingness <= 0.2, 16 145 remain. 4 423 of the 4 683
  trait-file hybrids are genotyped, covering 96.6 % of plots. Sources and checksums are in `DATA_LICENCE.md`. The
  release-level `COMPETITION_DATA_README.docx` was read in full and has no licence or reuse terms, so nothing is stricter than
  PDDL.
- Features: z1, z2 are the first two genotype PCs (10.7 % and 9.9 % of the variance). Each PC is 87-93 % explained by the
  tester. corr(z1, silking) = 0.51.
- Primary basis B5 = (1, m, z1, z2).
  - **A1 holds.** All 10 products are independent, with a condition number of 5.4 on the hybrid support.
  - **dim ker D = 9** (6 τ-odd + 3 unknown-noise directions), as G2(3b) predicts. This was re-checked in all 525 pseudo-folds:
    r = 10 and dim ker D = 9 every time.
- Power-check data: the 173 training environments of repetition 0, fold 0 (98 320 plots, 4 281 hybrids). No real test
  environment was read.

## Result (pre-declared rule applied mechanically)

| quantity (median [min, max] over 20 resampled pseudo-studies) | MODEL (in-basis truth) | REAL (realised losses) |
|---|---|---|
| mean share PI-UN(B5) | 37.7 [26.5, 69.4] | 44.5 [31.5, 53.4] |
| mean share shrunk reuse (pre-registered SR) | 40.0 [25.8, 74.6] | 46.6 [33.2, 55.5] |
| mean share PI-UN q = 1 (= I/2) | 41.1 [31.4, 66.8] | 46.5 [38.6, 52.3] |
| mean share PI-UN (1, m) (v4.2 primary) | 41.2 [31.1, 66.7] | 46.3 [36.7, 52.8] |
| mean share FA/BLUP oracle in B5 (privileged) | 41.9 [28.7, 73.2] | 46.8 [35.3, 55.1] |
| mean gain PI-UN(B5) − SR (G_P1 needs >= 2) | −1.0 [−6.5, 4.9] | −1.8 [−5.3, 3.4] |
| mean gain oracle(B5) − SR | 1.3 [−1.4, 4.1] | 0.8 [−2.4, 3.2] |
| mean gain PI-UN(B5) − PI-UN q = 1 | −2.6 [−7.4, 2.6] | −1.6 [−7.4, 1.3] |
| folds PI-UN(B5) beats SR (G_P1 needs >= 20/25) | 11 [4, 15] | 9 [4, 15] |
| p H_G1 (vs SR), max over 5 repetitions | 0.79 [0.32, 0.92] | 0.83 [0.49, 0.92] |
| p H_G2 (vs blind) | 0.02 [0.01, 0.08] | 0.02 [0.01, 0.06] |
| p H_NI (non-inferiority to SR, margin 2) | 0.63 [0.22, 0.87] | 0.75 [0.27, 0.87] |
| fold-to-fold sd of the share, PI-UN / SR | 11.4 / 16.0 | 9.4 / 13.3 |
| folds with the guarantee met, PI-UN / placebo q = 1 | 25 / 25 in every study | 25 / 25 in every study |
| fraction passing G_R1 / G_P1 / G_P2 / G_GUAR | 0.95 / 0.00 / 1.00 / 1.00 | 1.00 / 0.00 / 1.00 / 1.00 |
| **P(G_primary_v5)** | **0.00** | **0.00** |
| P(G_alt) / P(placebo q = 1 passes G_alt) | 0.00 / 0.00 | 0.00 / 0.00 |
| P(G_FEAT_v5) / P(B5 beats (1, m)) | 0.00 / 0.00 | 0.00 / 0.00 |

The unresampled pseudo-study agrees. It gives a gain over SR of −1.4 (MODEL) and −3.0 (REAL), and PI-UN beats SR in 10 and 4
of 25 folds.

Solver: 0 failed minimax pairs. In the last pseudo-study per worker, 145 inaccurate CLARABEL solves were all accepted by the
violation check, and SCS was used 3 times.

Plug-in points (part B, informational, model-based on all 173 environments; shares with the corrected denominator):

| point | PI-UN(B5) | SR | q = 1 | PI-UN (1, m) | KN L_id(B5) | oracle B5 | oracle (1, m, z1..z10) |
|---|---|---|---|---|---|---|---|
| B5 oracle point | 46.7 | 47.3 | 47.4 | 47.9 | 50.4 | 52.2 | 48.8 |
| rich (q = 12) oracle point | 28.0 | 22.2 | 29.9 | 30.0 | 26.1 | 30.0 | 33.6 |

The B5 oracle Γ has diagonal block traces of 1.10 (common), 0.15 (m), 0.085 (z1) and 0.13 (z2). The features therefore carry
some cross-hybrid structure: more than the v4.2 (1, m) oracle found (m block 0.04). Factual second moments under unknown
noise cannot exploit it.

**Verdict: UNWINNABLE** (P = min(P_model, P_real) = 0.00 < 0.10). The pre-declared alternative G_alt (minimax guarantee and
non-inferiority) is also UNWINNABLE (0.00). By the rule it is not adoptable.

## Why (mechanism, not threshold)

1. **The ceiling is low.** Even the privileged oracle in B5 gains only 0.8-1.3 share points over calibrated shrinkage on
   average, against the 2 points G_P1 needs. The 12-feature genomic oracle gains 3.7 points over the feature-free rule
   q = 1 at its own plug-in point. Most of the transportable signal in G2F is the common environment effect.
2. **More features make the factual-only rule worse here.** Under unknown noise, the identified set grows with the basis
   (η_n = 1.15 for B5). The minimax rule becomes more conservative, so PI-UN(B5) trails PI-UN q = 1 and PI-UN (1, m) by 1.5-2.6
   points. This matches the W1 finding that richer bases widen the set.
3. **No worst-case certificate can be informative on G2F under unknown noise.** In a post hoc diagnostic
   (`posthoc_certificate_diagnostic.json`, `scripts/g2f_v5_posthoc_cert.py`; written after the verdict, not a gate), the
   minimum of tr Γ_00 over the identified set is 0 in both (1, m) and B5. "No shared disturbance at all" is therefore
   consistent with the factual data at the pre-registered η. Consequences:
   - The worst-case expected loss of PI-UN (3.38 in (1, m), 5.48 in B5) exceeds even the most favourable value of the blind
     rule's loss (1.14 and 0.43).
   - A guarantee gate is satisfied trivially: G_GUAR held in 25 of 25 folds in every pseudo-study, for PI-UN and for the
     feature-free placebo alike.
   - A "certified gain" gate fails trivially.

   Either way, a reframing around a worst-case guarantee does not yield a failable, informative real-data claim.

## Assessment of the best honest alternative for Statistics and Computing

Candidates considered, each with the reason it is or is not adoptable:

| candidate | status |
|---|---|
| B5 superiority primary (this check) | UNWINNABLE (0/20 MODEL, 0/20 REAL) |
| (1, m) superiority primary (v4.2) | UNWINNABLE (0/20), already recorded |
| Worst-case guarantee + non-inferiority to SR, margin 2 (G_alt, pre-declared in both v4.2 and v5) | UNWINNABLE in both: H_NI never rejects (p ≥ 0.22) |
| Worst-case guarantee alone (G_GUAR) | Passes by construction: 25/25 for every rule including the placebo. Not adoptable |
| "Certified transport" (worst-case bound of PI-UN below the blind rule's loss) | Fails by construction under unknown noise (item 3). Not a test |
| Fold-to-fold stability of PI-UN vs SR (sd 9.4 vs 13.3 REAL; 10.9 vs 16.7 in v4.2) | **Not adopted.** It was seen in v4.2 and again here. A gate defined now would be chosen because it is known to pass, and every G2F environment has now been used in two pre-freeze power checks |
| A different basis (more PCs, kinship features) as a new primary | Not tried, by the rule (no second primary after seeing the result). The mechanism (items 1-2) also predicts failure: the q = 12 oracle ceiling is small and the identified set widens further |
| Weather / soil / EC covariates as features | Not applicable: constant within an environment, so they cannot structure cross-hybrid transport (only context; already the v4.2 EC arms) |
| Fresh G2F environments (2022 test set, later releases) | Fresh data do not change the mechanism (items 1-3); the 2022 answer file is yield-only (d = 1), where the skew part is trivial |

**Conclusion: on G2F there is no pre-registerable real-data primary that is both failable and informative and that a
factual-only PI-UN rule can win.** This holds for basis (1, m), for genomic features, and for guarantee or non-inferiority
reframings. Within the evidence available in this repository, **no S&C-worthy confirmatory real-data design exists.**

What remains honest (decisions for the author; none adopted here):
1. **Freeze v4.2 as is (NARROW) and target a narrower venue.** This remains the most defensible option, as v4.2 section 13
   already said.
2. **Revoke the S-10 venue commitment** and send the NARROW content (exact identification and ker D theory, SDP and certificate
   computation, the failable simulation gates T0, N1_pop/N4_pop and C1) to Statistics and Computing as a computational-methods
   paper.
   - G2F would appear as a descriptive negative benchmark, with this finding stated in the abstract: factual moments do not
     carry transportable cross-hybrid structure beyond a common effect, even with genomic features.
   - This is a disclosed deviation from v4.1/v4.2. It carries the same "limited evidence of broader applicability" risk the
     Machine Learning editor named.
   - The v5 result strengthens the benchmark's honesty (a richer basis was tried and failed for a stated reason). It does not
     supply a real-data win.
3. **Find a different real dataset** in which the factual second moments vary strongly with the action features (strong
   heteroskedasticity along the basis), so that the identified set excludes "no shared disturbance". That dataset would need its
   own power check under this rule. None is in hand (MIT push: unusable; Omnipush: offline; IHDP/ACIC: d = 1).

## Disclosures

- Every G2F environment has now been used in pre-freeze looks: the void W2 run, the v4.1 and v4.2 power checks, and this v5
  check (part C realised losses on pseudo-test environments, which are fold-0 training environments and real test environments
  of other folds).
- The rule file was edited once before any code was written: an SR placebo that trivially passes non-inferiority was replaced
  by the q = 1 placebo. This is logged in the file.
- Genotype-only exploration (PC variance shares, tester association, A1 conditioning) was done before the rule. It is recorded
  in the rule file and `scripts/g2f_v5_preflight_geno.py`; no trait outcome was read.
- `g2f_core.py`, genkd, decide_v4_2 and every file in `FREEZE_MANIFEST.txt` are unchanged. The v5 code lives in new files:
  `g2f_geno_thin.py`, `g2f_core_v5.py`, `g2f_prefreeze_v5.py`, `g2f_prefreeze_v5_summary.py`, `g2f_v5_posthoc_cert.py` and
  `g2f_v5_preflight_geno.py`.
- PREREG_v5.md, decide_v5.py and FREEZE_MANIFEST_v5.txt were **not** written, because the verdict is UNWINNABLE.

## Correction (PREREG v4.3, after the round-3 review; the text above is kept unchanged as the record)

- **Scope of the conclusion (review B4).** "No S&C-worthy confirmatory real-data design exists" and "no pre-registerable
  real-data primary that is both failable and informative" over-reach. What this check supports is narrower: **no
  superiority or non-inferiority primary on G2F that a factual-only rule must win** (against calibrated shrinkage, at the
  pre-registered margins) is winnable, for basis (1, m) or the genomic basis B5. It says nothing against real-data claims
  of other kinds; PREREG v4.3 pre-registers one (the KNCOV validity test of the known-noise interval) and re-scopes the
  paper to a computational / identification paper with G2F as a negative case study.
- **EC covariates.** "Weather / soil / EC covariates as features: not applicable" should read **untested**: the EC arms
  were pre-registered in v4.2 and never run (the EC file is absent). The mechanism argument (constant within an
  environment, so they cannot structure cross-hybrid transport beyond context) makes a gain unlikely; it is not a test.
- **P(G_alt) = 0** is a statement about the margin of 2 share points, which is below the fold-to-fold standard error of
  the pooled difference (about 3 share points in the reviewer's own re-run), i.e. a power fact.
- **0/20 resolution (M-6).** P = 0/20 pseudo-studies is compatible with a true pass probability up to about 0.14
  (one-sided 95 %), so "UNWINNABLE" means P < 0.15, not P = 0.
- **Rule-before-result (S-1).** "Written 17:42 UTC, before ..." rests on file modification times only. They are consistent
  with the narrative (rule 17:42:08, hash 4 ms later, core 17:43:00, smoke 17:44:22, run start about 17:44:36, result
  18:32:36), but they are **not independently anchored**: the first commit containing the rule file (8f4fff1) also contains
  its result. From v4.3 on, every new rule file is committed and pushed alone before its script exists (first instance:
  `out_v43_prefreeze/KNCOV_RULE_v43.txt`, commit b4e3e71).
- **Resampling bias (S-2).** As in v4.2, resampled environments were copied into the training set as separate environments
  (leave-one-environment-out hybrid means include the exact copy; copies are separate clusters). Both effects favour
  PI-UN, so P is over-estimated; the unresampled pseudo-study already fails, so the verdict cannot flip. Not rerun (no
  further G2F outcome looks before the v4.3 freeze).
- **Decision taken by the author (v4.3).** Option 2 above: the S-10 venue commitment is revoked as a disclosed post hoc
  deviation and the paper goes to Statistics and Computing as a computational / identification paper.
