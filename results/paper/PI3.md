# PI3: certificate under context shift, and confirmation of the centre rule

**Criteria V1-V7, cells, sizes, arms, thresholds and the interpretation rules are those pre-specified in `internal/PREREG_v3.md` (committed at 75d7827, before any run of this round).** Units completed: P-cert round-2 GROT 20/20, G3 33/33, H3 replicates 20/20. Raw files `results/paper/raw/pi3_*`. Code: `cwk/pi_shift.py`, `experiments/paper_pi3_*.py`, tests `tests/test_pi_shift.py`.

## H2 / V1: identified reuse risk under F1 weights against the 2000-resample parent bootstrap interval of the measured reuse risk
Identified value: K_s, M of the nearest completable matrix of the fold-B moments **with F1 context weights** (fold-B contexts vs evaluation-parent contexts, per bin), parent-weighted over bins, compared with the parent bootstrap interval (2000 resamples) of the measured reuse risk of the same parents. `unw` = round-2 operationalisation (unweighted fold B) for reference.
| cell | F1 identified inside CI (seeds) | unweighted inside CI (seeds) | F1 identified | unweighted identified | measured | bootstrap 95 % CI |
|---|---|---|---|---|---|---|
| GROT_E2o | 4/5 | 4/5 | 2.969, 3.110, 3.137, 3.276, 3.154 | 2.968, 3.092, 3.087, 3.108, 3.127 | 3.229, 3.201, 3.218, 3.242, 3.242 | [3.07, 3.38], [3.05, 3.35], [3.06, 3.37], [3.09, 3.39], [3.08, 3.39] |
| GROT_E2o_off | 3/5 | 1/5 | 1.406, 1.499, 1.386, 1.485, 1.544 | 1.483, 1.390, 1.321, 1.409, 1.451 | 1.552, 1.522, 1.524, 1.526, 1.537 | [1.48, 1.62], [1.45, 1.59], [1.45, 1.59], [1.45, 1.60], [1.46, 1.61] |
| GROT_E2o_weak | 3/5 | 2/5 | 2.122, 2.114, 2.056, 2.226, 2.209 | 2.149, 2.077, 2.009, 2.112, 2.161 | 2.247, 2.212, 2.218, 2.225, 2.237 | [2.14, 2.35], [2.11, 2.32], [2.11, 2.32], [2.12, 2.33], [2.13, 2.34] |
| GROT_E1o | 3/5 | 3/5 | 3.379, 3.380, 3.516, 3.463, 3.421 | 3.370, 3.432, 3.543, 3.461, 3.462 | 3.596, 3.611, 3.608, 3.570, 3.577 | [3.43, 3.76], [3.45, 3.78], [3.44, 3.78], [3.40, 3.73], [3.41, 3.74] |
| GROT_E2o_rep | 5/5 | 5/5 | 2.849, 2.828, 2.835, 2.793, 2.872 | 2.883, 2.828, 2.791, 2.812, 2.828 | 2.924, 2.958, 2.899, 2.898, 2.942 | [2.79, 3.08], [2.82, 3.11], [2.76, 3.05], [2.76, 3.05], [2.81, 3.10] |
| GROT_E2o_off_rep | 1/5 | 2/5 | 1.294, 1.180, 1.483, 1.422, 1.301 | 1.282, 1.249, 1.401, 1.423, 1.250 | 1.393, 1.411, 1.398, 1.383, 1.398 | [1.33, 1.46], [1.34, 1.48], [1.33, 1.47], [1.32, 1.45], [1.33, 1.47] |
| GROT_E2o_weak_rep | 3/5 | 2/5 | 1.937, 1.888, 2.081, 2.009, 1.939 | 1.934, 1.905, 1.974, 2.010, 1.938 | 2.036, 2.047, 2.022, 2.015, 2.032 | [1.94, 2.14], [1.95, 2.15], [1.93, 2.13], [1.92, 2.12], [1.94, 2.14] |
| GROT_E1o_rep | 5/5 | 5/5 | 3.357, 3.412, 3.385, 3.532, 3.470 | 3.422, 3.448, 3.459, 3.519, 3.486 | 3.472, 3.489, 3.475, 3.469, 3.457 | [3.31, 3.64], [3.33, 3.65], [3.32, 3.64], [3.31, 3.64], [3.30, 3.62] |

**V1** (every GROT cell: F1-identified reuse risk inside the interval in >= 4 of 5 seeds): GROT_E2o 4/5, GROT_E2o_off 3/5, GROT_E2o_weak 3/5, GROT_E1o 3/5 -> **FAIL**

## H1: certificate under F1 / F1+F2 / F1B (round-2 G5 and G3 units) and H3 certificates
Coverage of the 95 % one-sided upper bound (z = 1.645) of the measured bin risk. A (cell, seed, bin) triple is covered **strictly** if UCB >= measured and **noise-aware** (primary) if (measured - UCB)/se_meas <= 1.645, se_meas the parent-clustered se of the measured risk on the evaluation population. `unw` = round-2 bound (reproduction), `f1` = F1+F3, `f1f2` = F1+F2+F3, `f1b` = F1B (fold B also reweighted, then F1 on fold C; the rule itself changes). pi_minimax uses the per-query (7.1) certificates averaged over the bin's queries, every other rule the dual certificate (4.3) at the bin's mean Q_L.
### Coverage of the `pi_minimax` upper bound (strict / noise-aware)
| units | unweighted (round 2) | F1+F3 | F1+F2+F3 | F1B (variant) |
|---|---|---|---|---|
| GROT round 2 (G5) | 77/124 = 0.621 / 114/124 = 0.919 | 106/124 = 0.855 / 119/124 = 0.960 | 107/124 = 0.863 / 119/124 = 0.960 | 98/124 = 0.790 / 118/124 = 0.952 |
| H3 (GROT_rep) | 71/120 = 0.592 / 109/120 = 0.908 | 95/120 = 0.792 / 112/120 = 0.933 | 95/120 = 0.792 / 112/120 = 0.933 | 95/120 = 0.792 / 112/120 = 0.933 |
| G3 units | 124/156 = 0.795 / 141/156 = 0.904 | 140/156 = 0.897 / 145/156 = 0.929 | 140/156 = 0.897 / 145/156 = 0.929 | 137/156 = 0.878 / 144/156 = 0.923 |
| all | 272/400 = 0.680 / 364/400 = 0.910 | 341/400 = 0.853 / 376/400 = 0.940 | 342/400 = 0.855 / 376/400 = 0.940 | 330/400 = 0.825 / 374/400 = 0.935 |

### Coverage of the `pi_centre` upper bound (strict / noise-aware)
| units | unweighted (round 2) | F1+F3 | F1+F2+F3 | F1B (variant) |
|---|---|---|---|---|
| GROT round 2 (G5) | 115/124 = 0.927 / 121/124 = 0.976 | 117/124 = 0.944 / 120/124 = 0.968 | 117/124 = 0.944 / 120/124 = 0.968 | 120/124 = 0.968 / 121/124 = 0.976 |
| H3 (GROT_rep) | 106/120 = 0.883 / 117/120 = 0.975 | 111/120 = 0.925 / 115/120 = 0.958 | 112/120 = 0.933 / 115/120 = 0.958 | 115/120 = 0.958 / 116/120 = 0.967 |
| G3 units | 95/123 = 0.772 / 99/123 = 0.805 | 112/123 = 0.911 / 113/123 = 0.919 | 112/123 = 0.911 / 113/123 = 0.919 | 114/123 = 0.927 / 116/123 = 0.943 |
| all | 316/367 = 0.861 / 337/367 = 0.918 | 340/367 = 0.926 / 348/367 = 0.948 | 341/367 = 0.929 / 348/367 = 0.948 | 349/367 = 0.951 / 353/367 = 0.962 |

### Other rules (not criteria): noise-aware / strict coverage of F1+F3 and F1+F2+F3 bounds, all units pooled
| rule | unweighted na / strict | F1+F3 na / strict | F1+F2+F3 na / strict |
|---|---|---|---|
| pi_lsym | 0.912 / 0.800 | 0.945 / 0.910 | 0.945 / 0.912 |
| reuse | 0.945 / 0.698 | 0.940 / 0.835 | 0.940 / 0.838 |
| blind | 0.907 / 0.730 | 0.945 / 0.873 | 0.950 / 0.880 |
| hh_lift | 0.945 / 0.920 | 0.975 / 0.963 | 0.978 / 0.963 |

### Per-cell noise-aware (strict) coverage, `pi_minimax` | `pi_centre`, F1+F3 and F1+F2+F3
| cell | units | minimax F1 | centre F1 | minimax F1+F2 | centre F1+F2 |
|---|---|---|---|---|---|
| GROT_E2o | 5 | 0.97 (0.83) | 1.00 (1.00) | 0.97 (0.86) | 1.00 (1.00) |
| GROT_E2o_off | 5 | 0.97 (0.85) | 0.97 (0.88) | 0.97 (0.85) | 0.97 (0.88) |
| GROT_E2o_weak | 5 | 0.92 (0.90) | 0.92 (0.92) | 0.92 (0.90) | 0.92 (0.92) |
| GROT_E1o | 5 | 1.00 (0.82) | 1.00 (1.00) | 1.00 (0.82) | 1.00 (1.00) |
| GROT_E2o_rep | 5 | 1.00 (0.89) | 1.00 (0.97) | 1.00 (0.89) | 1.00 (0.97) |
| GROT_E2o_off_rep | 5 | 0.91 (0.85) | 0.97 (0.94) | 0.91 (0.85) | 0.97 (0.94) |
| GROT_E2o_weak_rep | 5 | 0.89 (0.67) | 0.94 (0.89) | 0.89 (0.67) | 0.94 (0.92) |
| GROT_E1o_rep | 5 | 0.94 (0.75) | 0.88 (0.88) | 0.94 (0.75) | 0.88 (0.88) |
| E1o_P | 3 | 0.83 (0.83) | 0.83 (0.83) | 0.83 (0.83) | 0.83 (0.83) |
| E2o_P | 3 | 1.00 (0.95) | 1.00 (1.00) | 1.00 (0.95) | 1.00 (1.00) |
| E3o_P | 3 | 0.94 (0.88) | n/a | 0.94 (0.88) | n/a |
| E1o_rd2 | 3 | 0.86 (0.86) | 1.00 (1.00) | 0.86 (0.86) | 1.00 (1.00) |
| E2o_rd2 | 3 | 0.89 (0.89) | 0.89 (0.89) | 0.89 (0.89) | 0.89 (0.89) |
| E3o_rd2 | 3 | 0.94 (0.94) | n/a | 0.94 (0.94) | n/a |
| MIS_E2o | 3 | 0.83 (0.83) | 0.83 (0.83) | 0.83 (0.83) | 0.83 (0.83) |
| MIS_E2o_nooff | 3 | 1.00 (0.95) | 0.90 (0.90) | 1.00 (0.95) | 0.90 (0.90) |
| hand_affine100 | 3 | 1.00 (0.71) | 1.00 (0.86) | 1.00 (0.71) | 1.00 (0.86) |
| E1_nu80_gain_iid50 | 3 | 0.86 (0.86) | 0.86 (0.86) | 0.86 (0.86) | 0.86 (0.86) |
| cup | 3 | 0.95 (0.95) | 0.95 (0.95) | 0.95 (0.95) | 0.95 (0.95) |

## V5: certified ranking (reuse certified worse than `pi_centre`), no-offset GROT cells (round 2 and H3)
Per (cell, seed): bins aggregated query-weighted (weights n_parents/N). Reuse lower bound: -(theta^- + 1.96 se^-) with theta^- the F1-weighted Prop 6 functional of the dual certificate Y >= -Q_reuse; `pi_centre` upper bound: theta^ + 1.96 se^ with Y from (4.3) at its mean Q_L (F1+F3, no F2). Bonferroni: 2.5 % each, joint level 95 %. Standard errors of the aggregate add in quadrature over bins (disjoint fold-C data). Certified if lower(reuse) > upper(pi_centre).
| cell | certified pairs | reuse lower bound per seed | pi_centre upper bound per seed | measured reuse | measured pi_centre |
|---|---|---|---|---|---|
| GROT_E2o | 5/5 | 2.92, 2.90, 2.84, 2.91, 3.03 | 0.92, 0.95, 1.03, 0.97, 0.98 | 3.23, 3.20, 3.22, 3.24, 3.24 | 0.80, 0.80, 0.80, 0.82, 0.79 |
| GROT_E1o | 5/5 | 3.21, 3.16, 3.20, 3.08, 3.18 | 1.04, 1.11, 1.05, 1.16, 1.06 | 3.60, 3.61, 3.61, 3.57, 3.58 | 0.83, 0.87, 0.85, 0.83, 0.84 |
| GROT_E2o_rep | 5/5 | 2.78, 2.79, 2.55, 2.64, 2.63 | 0.94, 0.95, 0.97, 1.04, 1.02 | 2.92, 2.96, 2.90, 2.90, 2.94 | 0.77, 0.78, 0.76, 0.78, 0.79 |
| GROT_E1o_rep | 5/5 | 2.85, 3.21, 3.21, 3.19, 3.16 | 1.19, 0.98, 1.00, 1.15, 1.08 | 3.47, 3.49, 3.47, 3.47, 3.46 | 0.84, 0.88, 0.88, 0.89, 0.85 |

**V5**: reuse certified worse than `pi_centre` in 20/20 = 1.00 of (cell, seed) pairs (threshold 0.80, 20 pairs expected) -> **PASS**

## H3 / V6: fresh-data confirmation of the centre rule (P-acc, transport share %, means over 5 seeds)
Cells `GROT_*_rep` = `grot_cell(..., seed_offset = 1_000_000)` (collection, evaluation and development data all new). Transport share = 100 (R^2 - R^2_O)/(100 - R^2_O). (a) pi_centre - mean hh_single >= +2; (b) pi_centre - hh_binned_nug >= -1; (c) seed sd (ddof 1) of pi_centre <= 1.5; (d) pi_centre - worst hh_single >= 20 (no-offset cells) / 5 (offset cells); (a), (d) per fit seed (same mean predictor; 'worst' = min over the 20 restarts of that seed), then averaged over seeds.
| cell | pi_centre | hh_binned_nug | hh_single mean / min / max (20 restarts x 5 seeds) | pi_minimax | oracle_kernel_lm | rr_learned | pi_lsym | seed sd of pi_centre |
|---|---|---|---|---|---|---|---|---|
| GROT_E2o_rep | 52.71 | 40.81 | 42.20 / 15.70 / 65.89 | 40.20 | 65.55 | -88.69 | 52.28 | 0.18 |
| GROT_E2o_off_rep | 59.86 | 57.96 | 55.25 / 50.39 / 62.28 | 55.65 | 61.56 | 22.93 | 59.65 | 0.21 |
| GROT_E2o_weak_rep | 48.85 | 43.94 | 45.42 / 35.23 / 51.62 | 43.20 | 49.33 | -19.50 | 47.91 | 0.31 |
| GROT_E1o_rep | 52.00 | 48.89 | 38.29 / 15.38 / 65.52 | 38.84 | 65.07 | -98.90 | 51.40 | 0.28 |

| cell | (a) centre - mean hh_single (>= +2) | (b) centre - hh_binned_nug (>= -1) | (c) seed sd (<= 1.5) | (d) centre - worst hh_single | cell passes |
|---|---|---|---|---|---|
| GROT_E2o_rep | +10.51 (PASS) | +11.90 (PASS) | 0.18 (PASS) | 34.7 >= 20 (PASS) | PASS |
| GROT_E2o_off_rep | +4.61 (PASS) | +1.90 (PASS) | 0.21 (PASS) | 9.3 >= 5 (PASS) | PASS |
| GROT_E2o_weak_rep | +3.43 (PASS) | +4.91 (PASS) | 0.31 (PASS) | 13.1 >= 5 (PASS) | PASS |
| GROT_E1o_rep | +13.72 (PASS) | +3.12 (PASS) | 0.28 (PASS) | 34.1 >= 20 (PASS) | PASS |

**V6** (all of (a)-(d) on every H3 cell): -> **PASS**

## H4 / V7: synthetic context shift (G6 extension)
Worlds full_rank, rank3_boundary (q = d = 2, N = 0.05 I), n in {4000, 20000}, 500 replications; scalar context h ~ N(0,1) scales the loading, G(h) = (1 + 0.5 h) G_0; factual law N(0,1), query law N(0.75,1) (512 query contexts per replication); target = risk under the query law (R_Q = 2.1406 <Q_L, Gamma_0> + tr L N L^T). Coverage of the 95 % one-sided bound; the last column is the unweighted bound against the factual-law risk (diagnostic: what the unweighted bound does estimate).
| world | n | rule | F1 coverage | unweighted coverage (query target) | unweighted vs factual target | F1 slack median (UCB - R_Q)/R_Q | n_eff median |
|---|---|---|---|---|---|---|---|
| full_rank | 4000 | minimax | 434/500 = 0.868 | 8/500 = 0.016 | 0.922 | 0.32 | 1150 |
| full_rank | 4000 | centre | 488/500 = 0.976 | 434/500 = 0.868 | 0.990 | 1.78 | 1150 |
| full_rank | 4000 | extreme_lift | 500/500 = 1.000 | 258/500 = 0.516 | 1.000 | 0.86 | 1150 |
| full_rank | 20000 | minimax | 447/500 = 0.894 | 0/500 = 0.000 | 0.924 | 0.21 | 5704 |
| full_rank | 20000 | centre | 492/500 = 0.984 | 296/500 = 0.592 | 0.994 | 0.99 | 5704 |
| full_rank | 20000 | extreme_lift | 498/500 = 0.996 | 236/500 = 0.472 | 1.000 | 0.72 | 5704 |
| rank3_boundary | 4000 | minimax | 452/500 = 0.904 | 25/500 = 0.050 | 0.922 | 0.42 | 1141 |
| rank3_boundary | 4000 | centre | 488/500 = 0.976 | 397/500 = 0.794 | 0.986 | 1.39 | 1141 |
| rank3_boundary | 4000 | extreme_lift | 488/500 = 0.976 | 152/500 = 0.304 | 0.990 | 0.68 | 1141 |
| rank3_boundary | 20000 | minimax | 446/500 = 0.892 | 0/500 = 0.000 | 0.934 | 0.23 | 5737 |
| rank3_boundary | 20000 | centre | 474/500 = 0.948 | 67/500 = 0.134 | 0.976 | 0.55 | 5737 |
| rank3_boundary | 20000 | extreme_lift | 495/500 = 0.990 | 5/500 = 0.010 | 0.996 | 0.48 | 5737 |

**V7** (F1 coverage >= 0.93 in every (world, rule, n) cell): lowest F1 coverage 0.868; cells below 0.93: 4 of 12 (full_rank|4000|minimax 0.868, full_rank|20000|minimax 0.894, rank3_boundary|4000|minimax 0.904, rank3_boundary|20000|minimax 0.892) -> **FAIL**. Expectation (not a criterion): unweighted coverage below 0.93 in at least one cell: yes (12 of 12 cells below).

## Verdicts (pre-specified in internal/PREREG_v3.md)
| criterion | statement | key numbers | verdict |
|---|---|---|---|
| V1 | S7 under F1: F1-identified reuse risk inside the bootstrap interval in >= 4/5 seeds on every GROT cell | GROT_E2o 4/5, GROT_E2o_off 3/5, GROT_E2o_weak 3/5, GROT_E1o 3/5 | **FAIL** |
| V2 | certificate, primary: F1+F3 noise-aware coverage of pi_minimax and pi_centre bounds >= 0.90, GROT round-2 units | minimax 0.960 (119/124), centre 0.968 (120/124); strict 0.855 / 0.944 | **PASS** |
| V3 | certificate with misfit allowance: F1+F2+F3 noise-aware coverage >= 0.90 on the G3 units | minimax 0.929 (145/156), centre 0.919 (113/123); F1 only: 0.929 / 0.919 | **PASS** |
| V4 | not vacuous: median F1+F3 UCB/measured of pi_centre <= 1.30 on the GROT units | median ratio 1.327 (124 triples) | **FAIL** |
| V5 | certified ranking: reuse certified worse than pi_centre in >= 80 % of no-offset (cell, seed) pairs | 20/20 = 1.00 | **PASS** |
| V6 | centre rule on fresh data: (a) >= +2 vs mean hh_single, (b) >= -1 vs hh_binned_nug, (c) seed sd <= 1.5, (d) >= 20 / 5 vs worst hh_single, on every H3 cell | GROT_E2o_rep: abcd; GROT_E2o_off_rep: abcd; GROT_E2o_weak_rep: abcd; GROT_E1o_rep: abcd (uppercase! = failed) | **PASS** |
| V7 | synthetic: F1 coverage >= 0.93 in every H4 (world, rule, n) cell | lowest F1 coverage 0.868; 4 of 12 cells below 0.93 | **FAIL** |

**Interpretation (fixed in the pre-registration).** Reading 1 (certificate valid for its stated target; round-2 failure = context shift) holds if V1, V2 and V7 pass: **does not hold**. Reading 2 (certificate wrong on the real cells for another reason) holds if V7 passes and V2 fails: **does not hold**. Neither reading is established by the pre-specified criteria.
V6 decides the centre-rule claim: V6 PASS -> the paper may claim that the regret rule matches or beats a typical restart and the shipped HH rule, deterministically.

## Diagnostics (not criteria)
**F3.** In every unit the fold-C residuals and the evaluation-population measured risks used one fold-A predictor object; parameter hash asserted unchanged before/after use (73 units; all asserts passed, otherwise the unit would not have been written). Example hashes: GROT_E2o s0 a9abbf54e78b, GROT_E2o s1 2f33b49585f8, GROT_E2o s2 fb25979db2b0, GROT_E2o s3 55d3727c8af9. Hashes are logged per unit in `pi3cert_*.json` (`f3.hash`).
**Reproduction of round 2.** The unweighted P-cert numbers of this round (fold-A fit, measured risk, per-query pi_minimax UCB) coincide with `g5cert_*` in 20/20 G5 units.
**Weights (F1).** Fold-C n_eff/n per bin: median 0.125, 10 % quantile 0.032, minimum 0.005; median max weight 20.9 (clip 20); fold-B n_eff/n median 0.128. The se is an episode-clustered sandwich that includes the weights and does not correct for estimating them.
| cell | n_eff (fold C) median per bin | min | n_eff / n median | fraction of bins with detected misfit (r_b > 0) | eps^ median | eps^ max | r_obs median | noise median |
|---|---|---|---|---|---|---|---|---|
| GROT_E2o | 293 | 30 | 0.12 | 0.20 | 0.000 | 0.020 | 0.240 | 0.297 |
| GROT_E2o_off | 347 | 35 | 0.13 | 0.06 | 0.000 | 0.001 | 0.245 | 0.271 |
| GROT_E2o_weak | 283 | 31 | 0.11 | 0.03 | 0.000 | 0.002 | 0.236 | 0.319 |
| GROT_E1o | 682 | 16 | 0.15 | 0.12 | 0.000 | 0.005 | 0.159 | 0.211 |
| GROT_E2o_rep | 275 | 41 | 0.11 | 0.06 | 0.000 | 0.012 | 0.244 | 0.340 |
| GROT_E2o_off_rep | 283 | 40 | 0.12 | 0.12 | 0.000 | 0.025 | 0.210 | 0.306 |
| GROT_E2o_weak_rep | 269 | 37 | 0.11 | 0.06 | 0.000 | 0.014 | 0.239 | 0.315 |
| GROT_E1o_rep | 781 | 17 | 0.45 | 0.19 | 0.000 | 0.001 | 0.152 | 0.196 |
| E1o_P | 2760 | 15 | 0.65 | 0.00 | 0.000 | 0.000 | 0.176 | 0.246 |
| E2o_P | 263 | 70 | 0.10 | 0.26 | 0.000 | 0.105 | 0.478 | 0.477 |
| E3o_P | 211 | 9 | 0.13 | 0.12 | 0.000 | 0.025 | 0.638 | 0.689 |
| E1o_rd2 | 951 | 8 | 0.43 | 0.43 | 0.000 | 0.067 | 0.166 | 0.238 |
| E2o_rd2 | 208 | 87 | 0.11 | 0.16 | 0.000 | 0.160 | 0.266 | 0.443 |
| E3o_rd2 | 271 | 24 | 0.17 | 0.12 | 0.000 | 0.032 | 0.451 | 0.698 |
| MIS_E2o | 365 | 55 | 0.13 | 0.33 | 0.000 | 0.013 | 0.219 | 0.246 |
| MIS_E2o_nooff | 374 | 58 | 0.14 | 0.14 | 0.000 | 0.034 | 0.160 | 0.202 |
| hand_affine100 | 574 | 62 | 0.45 | 0.29 | 0.000 | 0.017 | 0.153 | 0.197 |
| E1_nu80_gain_iid50 | 1671 | 30 | 0.58 | 0.29 | 0.000 | 0.067 | 0.090 | 0.132 |
| cup | 361 | 48 | 0.16 | 0.32 | 0.000 | 0.017 | 0.166 | 0.197 |

**Tail of failures** (F1+F3, noise-aware, `pi_minimax` and `pi_centre`): by number of evaluation parents in the bin
| rule | parents in bin | triples | noise-aware | strict |
|---|---|---|---|---|
| pi_minimax | 1-9 | 98 | 0.908 | 0.806 |
| pi_minimax | 10-29 | 42 | 0.929 | 0.881 |
| pi_minimax | 30-99 | 122 | 0.943 | 0.869 |
| pi_minimax | 100-9999 | 138 | 0.964 | 0.862 |
| pi_centre | 1-9 | 87 | 0.931 | 0.897 |
| pi_centre | 10-29 | 39 | 0.897 | 0.897 |
| pi_centre | 30-99 | 117 | 0.957 | 0.940 |
| pi_centre | 100-9999 | 124 | 0.968 | 0.944 |

## Operationalisations (spec silent; decided before the affected result was looked at)
* **Primary bounds.** `pi_minimax`: the average over the bin's queries of the exactly feasible (7.1) certificates Y (as S9 of round 2); every other rule: the dual certificate (4.3) at the bin's mean Q_L (for `pi_centre` the dual certificate of max over S^_eta of R(L_c; .)). Y and the rule are always the fold-B (unweighted) ones, except in the F1B variant.
* **V2, V3 pooling.** Noise-aware coverage is computed over (cell, seed, bin) triples with at least one evaluation parent, separately for `pi_minimax` and `pi_centre`; the criterion requires both to be >= 0.90 (stricter than pooling the two rules); the pooled-over-both number is also reported. `pi_centre` does not exist for the d = 3 cells (E3o_*), so it is evaluated on the d = 2 units only.
* **Noise-aware rule, bins.** se_meas = sd (ddof 1) of the per-parent measured risks / sqrt(parents in bin); in a bin with one evaluation parent se_meas is undefined and the strict rule is used. Bins without parents do not exist in the data (as in round 2).
* **F1 features.** The standardised context vector h (the labeler's input: current-state context standardised by the fold-A scaler), standardised again within the bin on fold-C (or fold-B) rows; fold-C rows = every transition of the bin in fold C; query rows = the evaluation parents in that bin. Weights are rescaled to mean one after clipping.
* **F1 sandwich.** Influence function w_i (A_w^-1 phi_i)^T (t_i - phi_i^T beta) summed over episodes; estimation of the weights ignored (as stated in the spec).
* **F2 cells and fit.** Tertile cut points from the fold-C actions of the bin; cells with fewer than 10 transitions are dropped; the basis fit is the F1-weighted fold-C moment regression (so T^(cell) is the weighted cell mean of the fitted values) and the cell means of rho rho^T are F1-weighted; the unweighted version is stored (`F2_unweighted`) but not used.
* **F2 permutations.** The spec says '200 within-cell episode permutations (mean of the permuted statistic)' without saying what is permuted. A permutation of observations inside a cell leaves the cell mean unchanged, so it cannot give a noise level; the implemented reading is a random sign permutation: within each cell, the episode-level sums of the (weighted) regression residuals rho rho^T - T^(psi) are multiplied by independent random signs, the statistic is recomputed, 200 times, and its mean is the noise level. r_b = max(0, r_obs - noise).
* **F2 loading scale and inflation.** g = max over the fold-C actions of the bin of sqrt(tr(U(a) T_c U(a)^T)) with T_c the fold-B nearest completable matrix of the bin (= ||G_psi(a)||_F). Inflation = (6.2) with N = 0 applied to the square root of the signal part: (sqrt(max(UCB, 0)) + eps^ (1 + ||L||_op,rms))^2, ||L||_op,rms the root mean square over the bin's queries; the eta_basis enlargement of the set inside R-bar in (6.2) is not added (the spec's wording is 'applied to the square root of the signal part').
* **V4.** Median of UCB/measured over (cell, seed, bin) triples of the round-2 GROT units with F1+F3 `pi_centre` bounds; the median of per-unit query-weighted aggregates is given as a secondary number.
* **V5.** Per (cell, seed): bound aggregated over bins with weights n_parents/N, standard errors in quadrature; z = 1.96 on both sides (Bonferroni 2.5 % + 2.5 %); the reuse lower bound uses the dual certificate of -Q_reuse on the same F1-weighted fold C; `pi_centre` upper bound F1+F3. 'No-offset GROT cells' = GROT_E2o, GROT_E1o and their `_rep` replicates (20 pairs).
* **V1 / H2.** F1 weights for the fold-B moments are fitted per bin (fold-B contexts vs evaluation-parent contexts of the bin). The bootstrap uses 2000 resamples as the spec says (the round-2 code drew 1000 resamples although its report says 2000).
* **V6.** (a), (d) per fit seed then averaged (as S3/S4 of round 2); (b), (c) from the 5 seed shares; sd with ddof = 1; transport share reference R^2_O of the outcome-blind oracle.
* **F1B.** Defined for the rules that depend on the fold-B set (`pi_minimax`, `pi_centre`, `pi_lsym`); `reuse`, `blind` and `hh_lift` have no F1B value. In F1B the measured risk is that of the F1B rule.
* **H4.** Known N = 0.05 I; Y from the dual certificate (4.3) at Q_L for all three rules (as G6); 512 query contexts per replication; the minimax rule is the plug-in SDP (7.1), the centre rule the d = 2 closed form (K_s, M from the nearest completable matrix, delta range over S^_eta), the extreme lift as in G6; replication seed stream as G6.
* **P-cert units.** The same three-way split, seeds, fold-A fit and rules as `cwk/pi_arms.run_pcert` (reproduced bit-for-bit, see diagnostics). Arms `pi_minimax_N`, `*_p`, `*_r` of round 2 are not part of P-cert3.

## What the certificate does and does not cover
F1 aligns the target to the evaluation population's contexts (reweighting contexts only; no outcome enters). The sandwich se ignores the estimation of the weights. F2 covers only misfit that shows in factual moments (by Thm 7, undetectable misfit is not covered). The F1B rows are a variant, not a criterion.
