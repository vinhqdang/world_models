# X: post-hoc / exploratory supplementary experiments (NOT part of the pre-registered protocol)

**Status: post-hoc, exploratory, not pre-registered.** Added after the referee report (internal/REVIEW_round1.md findings B10, I12, I7). Nothing in the pre-registered arms, cells, raw files or reports R0-R6 was changed; new arms use new raw prefixes (x1_*, x2_*, x4_*) and code in cwk/posthoc.py, experiments/paper_x1.py, paper_x2.py, paper_x4.py, paper_xqueue.py. Same data, fit seeds and evaluation populations as the original runs (paired). Bootstrap: 2000 whole-parent x fit-seed resamples, seed 2026. Reproduction check: re-running hh_binned_nug and rc_eb_gmm for E1o_P seed 0 through the new runner gives per-parent losses identical to the pre-registered raw file (max abs difference 0.0).


## X1. Quadrature convergence of the R2c validation on E1o_P (finding I12)

R^2 (%) of the grid quadrature of the exact posterior mean, linearised map only (quad_lin), on the same 64 parents as R2c, against oracle_struct_bayes* = 97.56. Kernel width h = f * (2/grid) * mean row-sum|J| (f = 0.5 is R2c; smaller f = narrower kernel). Grid 11, f = 0.5 reproduces the R2c value 91.98 exactly.

| grid | points / parent | f = 0.5 | f = 0.25 | f = 0.125 |
|---|---|---|---|---|
| 11 | 1728 | 91.98 | 94.60 | 94.95 |
| 21 | 10648 | 94.59 | 95.76 | 95.82 |
| 31 | 32768 | 95.35 | 96.48 | 96.42 |
| 41 | 74088 | 95.81 | 96.77 | 96.67 |
| 61 | 238328 | 96.44 | 97.03 | 96.61 |
| 81 | 551368 | 96.80 | 97.29 | 97.09 |

Full-simulation quadrature (quad_sim) at grid 21 on the first 64 parents (of 64; 2.28 h CPU); oracle_struct_bayes* on these parents = 97.56; grid-11 quad_lin f = 0.5 on the same parents = 91.98.

| f | quad_sim (grid 21) | quad_lin (grid 21, same points) |
|---|---|---|
| 0.5 | 94.59 | 94.59 |
| 0.25 | 95.76 | 95.76 |
| 0.125 | 95.85 | 95.82 |

## X2 / X3. HH with the true rank, EB with the HH rank, EB within context bins (findings B10)

Arms (all post-hoc): `hh_binned_nug_rR` = hh_binned_nug with lift rank = true R of the cell (the rank rc_eb_gmm uses; R = max(number of drivers, 2)); `rc_eb_gmm_r4` = rc_eb_gmm with HH lift rank 4 (instead of R; everything else identical: Ks (16, 32), 2 restarts, 3000 steps); `rc_eb_gmm_b4` = rc_eb_gmm fitted separately within 4 context bins (HH binning: k-means on the first 8 principal components of the context, bin-wise lift rank R, Ks = (16,), 2 restarts; bins without evaluation parents are not fitted). Where the true R is 4 (E3o_P, SEALED, E3o_G), rank R = rank 4 and `hh_binned_nug_rR`, `rc_eb_gmm_r4` coincide with the originals (skipped). Differences are in R^2 points, positive = first arm better, paired 95% bootstrap intervals.


### E1o_P (true R = 3; primary group wrist)

| arm | seeds | R^2 % [95% CI] |
|---|---|---|
| hh_binned_nug (original, rank 4) | 5 | 88.7 [88.1, 89.3] |
| rc_eb_gmm (original, rank R) | 5 | 95.2 [94.8, 95.6] |
| hh_binned_nug_rR (post-hoc) | 5 | 88.9 [88.2, 89.5] |
| rc_eb_gmm_r4 (post-hoc) | 5 | 95.0 [94.6, 95.4] |
| rc_eb_gmm_b4 (post-hoc) | 5 | 94.7 [94.3, 95.1] |

Paired differences (R^2 points, [95% CI]):

| comparison | difference |
|---|---|
| hh_binned_nug_rR - hh_binned_nug (rank R vs 4 for HH) | +0.16 [+0.05, +0.27] |
| rc_eb_gmm_r4 - rc_eb_gmm (EB rank 4 vs R) | -0.18 [-0.32, -0.03] |
| rc_eb_gmm_b4 - rc_eb_gmm (binned vs global EB) | -0.45 [-0.69, -0.25] |
| ORIGINAL: EB(rank R) - HH(rank 4) | +6.46 [+6.01, +6.94] |
| EB(rank R) - HH(rank R)  [matched rank R] | +6.30 [+5.82, +6.80] |
| EB(rank 4) - HH(rank 4)  [matched rank 4] | +6.28 [+5.83, +6.76] |
| EB binned(4 bins) - HH binned(8 bins, rank 4) | +6.01 [+5.52, +6.50] |
| EB binned(4 bins) - HH(rank R) | +5.85 [+5.37, +6.36] |

EB tail statistics (as in paper_cf/make_artifacts.py: per-seed EB/HH mean-loss ratio, number of seeds with ratio > 1, share of the EB arm's loss carried by its 5 worst parents, mean over seeds):

| EB arm | HH reference | seeds | EB/HH loss ratio (range) | seeds > 1 | worst-5 share of EB loss (%) |
|---|---|---|---|---|---|
| rc_eb_gmm | hh_binned_nug | 5 | 0.41--0.45 | 0/5 | 5 |
| rc_eb_gmm | hh_binned_nug_rR | 5 | 0.41--0.46 | 0/5 | 5 |
| rc_eb_gmm_r4 | hh_binned_nug | 5 | 0.42--0.46 | 0/5 | 5 |
| rc_eb_gmm_r4 | hh_binned_nug_rR | 5 | 0.42--0.46 | 0/5 | 5 |
| rc_eb_gmm_b4 | hh_binned_nug | 5 | 0.44--0.50 | 0/5 | 5 |
| rc_eb_gmm_b4 | hh_binned_nug_rR | 5 | 0.45--0.50 | 0/5 | 5 |

### E2o_P (true R = 3; primary group cup_position)

| arm | seeds | R^2 % [95% CI] |
|---|---|---|
| hh_binned_nug (original, rank 4) | 5 | 90.2 [89.7, 90.7] |
| rc_eb_gmm (original, rank R) | 5 | 95.5 [95.1, 95.9] |
| hh_binned_nug_rR (post-hoc) | 5 | 90.4 [89.9, 90.9] |
| rc_eb_gmm_r4 (post-hoc) | 5 | 95.3 [94.9, 95.7] |
| rc_eb_gmm_b4 (post-hoc) | 5 | 95.1 [94.7, 95.5] |

Paired differences (R^2 points, [95% CI]):

| comparison | difference |
|---|---|
| hh_binned_nug_rR - hh_binned_nug (rank R vs 4 for HH) | +0.20 [+0.08, +0.31] |
| rc_eb_gmm_r4 - rc_eb_gmm (EB rank 4 vs R) | -0.19 [-0.34, -0.02] |
| rc_eb_gmm_b4 - rc_eb_gmm (binned vs global EB) | -0.40 [-0.61, -0.23] |
| ORIGINAL: EB(rank R) - HH(rank 4) | +5.25 [+4.83, +5.66] |
| EB(rank R) - HH(rank R)  [matched rank R] | +5.05 [+4.68, +5.43] |
| EB(rank 4) - HH(rank 4)  [matched rank 4] | +5.07 [+4.71, +5.45] |
| EB binned(4 bins) - HH binned(8 bins, rank 4) | +4.85 [+4.47, +5.24] |
| EB binned(4 bins) - HH(rank R) | +4.65 [+4.30, +5.02] |

EB tail statistics (as in paper_cf/make_artifacts.py: per-seed EB/HH mean-loss ratio, number of seeds with ratio > 1, share of the EB arm's loss carried by its 5 worst parents, mean over seeds):

| EB arm | HH reference | seeds | EB/HH loss ratio (range) | seeds > 1 | worst-5 share of EB loss (%) |
|---|---|---|---|---|---|
| rc_eb_gmm | hh_binned_nug | 5 | 0.44--0.47 | 0/5 | 8 |
| rc_eb_gmm | hh_binned_nug_rR | 5 | 0.45--0.48 | 0/5 | 8 |
| rc_eb_gmm_r4 | hh_binned_nug | 5 | 0.46--0.50 | 0/5 | 6 |
| rc_eb_gmm_r4 | hh_binned_nug_rR | 5 | 0.47--0.50 | 0/5 | 6 |
| rc_eb_gmm_b4 | hh_binned_nug | 5 | 0.49--0.52 | 0/5 | 7 |
| rc_eb_gmm_b4 | hh_binned_nug_rR | 5 | 0.50--0.53 | 0/5 | 7 |

### E3o_P (true R = 4; primary group gripper_position)

| arm | seeds | R^2 % [95% CI] |
|---|---|---|
| hh_binned_nug (original, rank 4) | 5 | 93.7 [93.1, 94.2] |
| rc_eb_gmm (original, rank R) | 5 | 98.5 [98.4, 98.7] |
| rc_eb_gmm_b4 (post-hoc) | 5 | 97.3 [96.9, 97.6] |

Paired differences (R^2 points, [95% CI]):

| comparison | difference |
|---|---|
| rc_eb_gmm_b4 - rc_eb_gmm (binned vs global EB) | -1.25 [-1.67, -0.93] |
| ORIGINAL: EB(rank R) - HH(rank 4) | +4.84 [+4.33, +5.37] |
| EB binned(4 bins) - HH binned(8 bins, rank 4) | +3.59 [+3.07, +4.16] |

EB tail statistics (as in paper_cf/make_artifacts.py: per-seed EB/HH mean-loss ratio, number of seeds with ratio > 1, share of the EB arm's loss carried by its 5 worst parents, mean over seeds):

| EB arm | HH reference | seeds | EB/HH loss ratio (range) | seeds > 1 | worst-5 share of EB loss (%) |
|---|---|---|---|---|---|
| rc_eb_gmm | hh_binned_nug | 5 | 0.21--0.25 | 0/5 | 10 |
| rc_eb_gmm_b4 | hh_binned_nug | 5 | 0.34--0.52 | 0/5 | 5 |

### SEALED (true R = 4; primary group gripper_position)

| arm | seeds | R^2 % [95% CI] |
|---|---|---|
| hh_binned_nug (original, rank 4) | 5 | 95.6 [95.3, 95.8] |
| rc_eb_gmm (original, rank R) | 5 | 98.8 [98.7, 98.9] |
| rc_eb_gmm_b4 (post-hoc) | 5 | 97.7 [97.3, 98.0] |

Paired differences (R^2 points, [95% CI]):

| comparison | difference |
|---|---|
| rc_eb_gmm_b4 - rc_eb_gmm (binned vs global EB) | -1.10 [-1.44, -0.79] |
| ORIGINAL: EB(rank R) - HH(rank 4) | +3.23 [+3.01, +3.49] |
| EB binned(4 bins) - HH binned(8 bins, rank 4) | +2.13 [+1.82, +2.47] |

EB tail statistics (as in paper_cf/make_artifacts.py: per-seed EB/HH mean-loss ratio, number of seeds with ratio > 1, share of the EB arm's loss carried by its 5 worst parents, mean over seeds):

| EB arm | HH reference | seeds | EB/HH loss ratio (range) | seeds > 1 | worst-5 share of EB loss (%) |
|---|---|---|---|---|---|
| rc_eb_gmm | hh_binned_nug | 5 | 0.26--0.28 | 0/5 | 7 |
| rc_eb_gmm_b4 | hh_binned_nug | 5 | 0.41--0.62 | 0/5 | 5 |

### E2o_rd (true R = 2; primary group cup_position)

| arm | seeds | R^2 % [95% CI] |
|---|---|---|
| hh_binned_nug (original, rank 4) | 3 | 90.7 [89.3, 92.0] |
| rc_eb_gmm (original, rank R) | 3 | 61.6 [0.7, 95.5] |
| hh_binned_nug_rR (post-hoc) | 3 | 92.0 [90.5, 93.3] |
| rc_eb_gmm_r4 (post-hoc) | 3 | 95.1 [93.8, 96.2] |
| rc_eb_gmm_b4 (post-hoc) | 3 | 44.0 [-89.9, 95.3] |

Paired differences (R^2 points, [95% CI]):

| comparison | difference |
|---|---|
| hh_binned_nug_rR - hh_binned_nug (rank R vs 4 for HH) | +1.38 [-0.04, +2.84] |
| rc_eb_gmm_r4 - rc_eb_gmm (EB rank 4 vs R) | +33.46 [+0.27, +94.04] |
| rc_eb_gmm_b4 - rc_eb_gmm (binned vs global EB) | -17.66 [-99.37, +15.40] |
| ORIGINAL: EB(rank R) - HH(rank 4) | -29.02 [-89.22, +4.77] |
| EB(rank R) - HH(rank R)  [matched rank R] | -30.40 [-90.25, +2.77] |
| EB(rank 4) - HH(rank 4)  [matched rank 4] | +4.44 [+3.02, +5.97] |
| EB binned(4 bins) - HH binned(8 bins, rank 4) | -46.68 [-179.87, +4.68] |
| EB binned(4 bins) - HH(rank R) | -48.06 [-181.86, +2.45] |

EB tail statistics (as in paper_cf/make_artifacts.py: per-seed EB/HH mean-loss ratio, number of seeds with ratio > 1, share of the EB arm's loss carried by its 5 worst parents, mean over seeds):

| EB arm | HH reference | seeds | EB/HH loss ratio (range) | seeds > 1 | worst-5 share of EB loss (%) |
|---|---|---|---|---|---|
| rc_eb_gmm | hh_binned_nug | 3 | 3.73--4.43 | 3/3 | 89 |
| rc_eb_gmm | hh_binned_nug_rR | 3 | 4.53--5.08 | 3/3 | 89 |
| rc_eb_gmm_r4 | hh_binned_nug | 3 | 0.43--0.62 | 0/3 | 19 |
| rc_eb_gmm_r4 | hh_binned_nug_rR | 3 | 0.58--0.66 | 0/3 | 19 |
| rc_eb_gmm_b4 | hh_binned_nug | 3 | 2.61--8.82 | 3/3 | 88 |
| rc_eb_gmm_b4 | hh_binned_nug_rR | 3 | 2.79--12.02 | 3/3 | 88 |

### fetch_iid50 (true R = 2; primary group gripper_position)

| arm | seeds | R^2 % [95% CI] |
|---|---|---|
| hh_binned_nug (original, rank 4) | 5 | 99.8 [99.8, 99.8] |
| rc_eb_gmm (original, rank R) | 5 | 97.7 [93.5, 99.8] |
| hh_binned_nug_rR (post-hoc) | 5 | 99.8 [99.7, 99.8] |
| rc_eb_gmm_r4 (post-hoc) | 5 | 95.4 [89.4, 98.9] |
| rc_eb_gmm_b4 (post-hoc) | 5 | 98.9 [97.5, 99.8] |

Paired differences (R^2 points, [95% CI]):

| comparison | difference |
|---|---|
| hh_binned_nug_rR - hh_binned_nug (rank R vs 4 for HH) | -0.03 [-0.11, +0.01] |
| rc_eb_gmm_r4 - rc_eb_gmm (EB rank 4 vs R) | -2.28 [-8.09, +1.88] |
| rc_eb_gmm_b4 - rc_eb_gmm (binned vs global EB) | +1.20 [-0.42, +5.01] |
| ORIGINAL: EB(rank R) - HH(rank 4) | -2.17 [-6.28, -0.08] |
| EB(rank R) - HH(rank R)  [matched rank R] | -2.14 [-6.16, -0.08] |
| EB(rank 4) - HH(rank 4)  [matched rank 4] | -4.44 [-10.34, -0.91] |
| EB binned(4 bins) - HH binned(8 bins, rank 4) | -0.97 [-2.29, -0.03] |
| EB binned(4 bins) - HH(rank R) | -0.94 [-2.23, -0.04] |

EB tail statistics (as in paper_cf/make_artifacts.py: per-seed EB/HH mean-loss ratio, number of seeds with ratio > 1, share of the EB arm's loss carried by its 5 worst parents, mean over seeds):

| EB arm | HH reference | seeds | EB/HH loss ratio (range) | seeds > 1 | worst-5 share of EB loss (%) |
|---|---|---|---|---|---|
| rc_eb_gmm | hh_binned_nug | 5 | 6.53--18.74 | 5/5 | 82 |
| rc_eb_gmm | hh_binned_nug_rR | 5 | 5.53--16.00 | 5/5 | 82 |
| rc_eb_gmm_r4 | hh_binned_nug | 5 | 8.12--46.94 | 5/5 | 77 |
| rc_eb_gmm_r4 | hh_binned_nug_rR | 5 | 6.87--43.81 | 5/5 | 77 |
| rc_eb_gmm_b4 | hh_binned_nug | 5 | 1.98--17.10 | 5/5 | 66 |
| rc_eb_gmm_b4 | hh_binned_nug_rR | 5 | 2.05--15.81 | 5/5 | 66 |

### hand_affine100 (true R = 2; primary group wrist)

| arm | seeds | R^2 % [95% CI] |
|---|---|---|
| hh_binned_nug (original, rank 4) | 5 | 96.6 [96.2, 97.0] |
| rc_eb_gmm (original, rank R) | 5 | 90.8 [78.7, 96.2] |
| hh_binned_nug_rR (post-hoc) | 5 | 96.5 [95.9, 97.0] |
| rc_eb_gmm_r4 (post-hoc) | 5 | 96.6 [96.2, 97.1] |
| rc_eb_gmm_b4 (post-hoc) | 5 | 96.1 [94.9, 97.0] |

Paired differences (R^2 points, [95% CI]):

| comparison | difference |
|---|---|
| hh_binned_nug_rR - hh_binned_nug (rank R vs 4 for HH) | -0.11 [-0.56, +0.30] |
| rc_eb_gmm_r4 - rc_eb_gmm (EB rank 4 vs R) | +5.88 [+0.54, +17.64] |
| rc_eb_gmm_b4 - rc_eb_gmm (binned vs global EB) | +5.37 [+0.41, +16.82] |
| ORIGINAL: EB(rank R) - HH(rank 4) | -5.86 [-17.82, -0.45] |
| EB(rank R) - HH(rank R)  [matched rank R] | -5.75 [-17.73, -0.24] |
| EB(rank 4) - HH(rank 4)  [matched rank 4] | +0.02 [-0.25, +0.30] |
| EB binned(4 bins) - HH binned(8 bins, rank 4) | -0.49 [-1.71, +0.35] |
| EB binned(4 bins) - HH(rank R) | -0.38 [-1.71, +0.53] |

EB tail statistics (as in paper_cf/make_artifacts.py: per-seed EB/HH mean-loss ratio, number of seeds with ratio > 1, share of the EB arm's loss carried by its 5 worst parents, mean over seeds):

| EB arm | HH reference | seeds | EB/HH loss ratio (range) | seeds > 1 | worst-5 share of EB loss (%) |
|---|---|---|---|---|---|
| rc_eb_gmm | hh_binned_nug | 5 | 1.27--6.21 | 5/5 | 60 |
| rc_eb_gmm | hh_binned_nug_rR | 5 | 1.41--6.30 | 5/5 | 60 |
| rc_eb_gmm_r4 | hh_binned_nug | 5 | 0.90--1.07 | 3/5 | 10 |
| rc_eb_gmm_r4 | hh_binned_nug_rR | 5 | 0.86--1.09 | 3/5 | 10 |
| rc_eb_gmm_b4 | hh_binned_nug | 5 | 0.97--1.41 | 3/5 | 29 |
| rc_eb_gmm_b4 | hh_binned_nug_rR | 5 | 0.86--1.39 | 4/5 | 29 |

### cup_iid50 (true R = 2; primary group gripper_position)

| arm | seeds | R^2 % [95% CI] |
|---|---|---|
| hh_binned_nug (original, rank 4) | 5 | 97.8 [97.3, 98.1] |
| rc_eb_gmm (original, rank R) | 5 | 96.7 [96.0, 97.2] |
| hh_binned_nug_rR (post-hoc) | 5 | 96.3 [95.2, 97.2] |
| rc_eb_gmm_r4 (post-hoc) | 5 | 97.3 [96.7, 97.8] |
| rc_eb_gmm_b4 (post-hoc) | 5 | 81.9 [67.9, 90.7] |

Paired differences (R^2 points, [95% CI]):

| comparison | difference |
|---|---|
| hh_binned_nug_rR - hh_binned_nug (rank R vs 4 for HH) | -1.49 [-2.34, -0.82] |
| rc_eb_gmm_r4 - rc_eb_gmm (EB rank 4 vs R) | +0.63 [+0.11, +1.11] |
| rc_eb_gmm_b4 - rc_eb_gmm (binned vs global EB) | -14.74 [-28.61, -6.21] |
| ORIGINAL: EB(rank R) - HH(rank 4) | -1.10 [-1.53, -0.71] |
| EB(rank R) - HH(rank R)  [matched rank R] | +0.39 [-0.25, +1.19] |
| EB(rank 4) - HH(rank 4)  [matched rank 4] | -0.47 [-0.90, -0.14] |
| EB binned(4 bins) - HH binned(8 bins, rank 4) | -15.85 [-29.72, -7.26] |
| EB binned(4 bins) - HH(rank R) | -14.36 [-28.06, -5.88] |

EB tail statistics (as in paper_cf/make_artifacts.py: per-seed EB/HH mean-loss ratio, number of seeds with ratio > 1, share of the EB arm's loss carried by its 5 worst parents, mean over seeds):

| EB arm | HH reference | seeds | EB/HH loss ratio (range) | seeds > 1 | worst-5 share of EB loss (%) |
|---|---|---|---|---|---|
| rc_eb_gmm | hh_binned_nug | 5 | 1.37--1.64 | 5/5 | 16 |
| rc_eb_gmm | hh_binned_nug_rR | 5 | 0.77--1.09 | 2/5 | 16 |
| rc_eb_gmm_r4 | hh_binned_nug | 5 | 1.14--1.33 | 5/5 | 19 |
| rc_eb_gmm_r4 | hh_binned_nug_rR | 5 | 0.62--0.91 | 0/5 | 19 |
| rc_eb_gmm_b4 | hh_binned_nug | 5 | 4.68--10.25 | 5/5 | 61 |
| rc_eb_gmm_b4 | hh_binned_nug_rR | 5 | 2.48--7.52 | 5/5 | 61 |

### hand_iid50 (true R = 2; primary group wrist)

| arm | seeds | R^2 % [95% CI] |
|---|---|---|
| hh_binned_nug (original, rank 4) | 5 | 99.0 [98.9, 99.1] |
| rc_eb_gmm (original, rank R) | 5 | 98.6 [98.5, 98.8] |
| hh_binned_nug_rR (post-hoc) | 5 | 98.9 [98.8, 99.0] |
| rc_eb_gmm_r4 (post-hoc) | 5 | 98.8 [98.6, 98.9] |
| rc_eb_gmm_b4 (post-hoc) | 5 | 98.9 [98.7, 99.1] |

Paired differences (R^2 points, [95% CI]):

| comparison | difference |
|---|---|
| hh_binned_nug_rR - hh_binned_nug (rank R vs 4 for HH) | -0.08 [-0.20, +0.01] |
| rc_eb_gmm_r4 - rc_eb_gmm (EB rank 4 vs R) | +0.15 [+0.11, +0.20] |
| rc_eb_gmm_b4 - rc_eb_gmm (binned vs global EB) | +0.29 [+0.15, +0.43] |
| ORIGINAL: EB(rank R) - HH(rank 4) | -0.37 [-0.49, -0.26] |
| EB(rank R) - HH(rank R)  [matched rank R] | -0.29 [-0.45, -0.12] |
| EB(rank 4) - HH(rank 4)  [matched rank 4] | -0.22 [-0.31, -0.14] |
| EB binned(4 bins) - HH binned(8 bins, rank 4) | -0.08 [-0.23, +0.04] |
| EB binned(4 bins) - HH(rank R) | +0.00 [-0.19, +0.15] |

EB tail statistics (as in paper_cf/make_artifacts.py: per-seed EB/HH mean-loss ratio, number of seeds with ratio > 1, share of the EB arm's loss carried by its 5 worst parents, mean over seeds):

| EB arm | HH reference | seeds | EB/HH loss ratio (range) | seeds > 1 | worst-5 share of EB loss (%) |
|---|---|---|---|---|---|
| rc_eb_gmm | hh_binned_nug | 5 | 1.33--1.46 | 5/5 | 9 |
| rc_eb_gmm | hh_binned_nug_rR | 5 | 1.06--1.47 | 5/5 | 9 |
| rc_eb_gmm_r4 | hh_binned_nug | 5 | 1.18--1.30 | 5/5 | 8 |
| rc_eb_gmm_r4 | hh_binned_nug_rR | 5 | 0.93--1.30 | 4/5 | 8 |
| rc_eb_gmm_b4 | hh_binned_nug | 5 | 0.94--1.33 | 2/5 | 7 |
| rc_eb_gmm_b4 | hh_binned_nug_rR | 5 | 0.84--1.33 | 2/5 | 7 |

### E1o_G (true R = 3; primary group wrist)

| arm | seeds | R^2 % [95% CI] |
|---|---|---|
| hh_binned_nug (original, rank 4) | 5 | 89.5 [89.0, 90.1] |
| rc_eb_gmm (original, rank R) | 5 | 89.6 [89.1, 90.1] |
| hh_binned_nug_rR (post-hoc) | 5 | 89.5 [89.0, 90.0] |
| rc_eb_gmm_r4 (post-hoc) | 5 | 89.6 [89.0, 90.1] |
| rc_eb_gmm_b4 (post-hoc) | 5 | 89.5 [89.0, 90.0] |

Paired differences (R^2 points, [95% CI]):

| comparison | difference |
|---|---|
| hh_binned_nug_rR - hh_binned_nug (rank R vs 4 for HH) | -0.01 [-0.03, +0.01] |
| rc_eb_gmm_r4 - rc_eb_gmm (EB rank 4 vs R) | -0.01 [-0.02, +0.00] |
| rc_eb_gmm_b4 - rc_eb_gmm (binned vs global EB) | -0.06 [-0.11, -0.00] |
| ORIGINAL: EB(rank R) - HH(rank 4) | +0.04 [-0.01, +0.10] |
| EB(rank R) - HH(rank R)  [matched rank R] | +0.05 [+0.01, +0.10] |
| EB(rank 4) - HH(rank 4)  [matched rank 4] | +0.03 [-0.03, +0.10] |
| EB binned(4 bins) - HH binned(8 bins, rank 4) | -0.01 [-0.08, +0.04] |
| EB binned(4 bins) - HH(rank R) | -0.01 [-0.07, +0.05] |

EB tail statistics (as in paper_cf/make_artifacts.py: per-seed EB/HH mean-loss ratio, number of seeds with ratio > 1, share of the EB arm's loss carried by its 5 worst parents, mean over seeds):

| EB arm | HH reference | seeds | EB/HH loss ratio (range) | seeds > 1 | worst-5 share of EB loss (%) |
|---|---|---|---|---|---|
| rc_eb_gmm | hh_binned_nug | 5 | 0.99--1.00 | 2/5 | 3 |
| rc_eb_gmm | hh_binned_nug_rR | 5 | 0.99--1.00 | 1/5 | 3 |
| rc_eb_gmm_r4 | hh_binned_nug | 5 | 0.99--1.00 | 2/5 | 3 |
| rc_eb_gmm_r4 | hh_binned_nug_rR | 5 | 0.99--1.00 | 1/5 | 3 |
| rc_eb_gmm_b4 | hh_binned_nug | 5 | 1.00--1.01 | 2/5 | 3 |
| rc_eb_gmm_b4 | hh_binned_nug_rR | 5 | 1.00--1.01 | 2/5 | 3 |

### E2o_G (true R = 3; primary group cup_position)

| arm | seeds | R^2 % [95% CI] |
|---|---|---|
| hh_binned_nug (original, rank 4) | 5 | 90.2 [89.7, 90.6] |
| rc_eb_gmm (original, rank R) | 5 | 90.2 [89.7, 90.6] |
| hh_binned_nug_rR (post-hoc) | 5 | 90.2 [89.7, 90.7] |
| rc_eb_gmm_r4 (post-hoc) | 5 | 90.2 [89.7, 90.7] |
| rc_eb_gmm_b4 (post-hoc) | 5 | 90.2 [89.7, 90.6] |

Paired differences (R^2 points, [95% CI]):

| comparison | difference |
|---|---|
| hh_binned_nug_rR - hh_binned_nug (rank R vs 4 for HH) | +0.05 [+0.01, +0.09] |
| rc_eb_gmm_r4 - rc_eb_gmm (EB rank 4 vs R) | +0.05 [+0.03, +0.06] |
| rc_eb_gmm_b4 - rc_eb_gmm (binned vs global EB) | -0.01 [-0.05, +0.02] |
| ORIGINAL: EB(rank R) - HH(rank 4) | +0.02 [-0.03, +0.07] |
| EB(rank R) - HH(rank R)  [matched rank R] | -0.03 [-0.07, +0.01] |
| EB(rank 4) - HH(rank 4)  [matched rank 4] | +0.06 [+0.02, +0.12] |
| EB binned(4 bins) - HH binned(8 bins, rank 4) | +0.01 [-0.03, +0.05] |
| EB binned(4 bins) - HH(rank R) | -0.04 [-0.08, -0.00] |

EB tail statistics (as in paper_cf/make_artifacts.py: per-seed EB/HH mean-loss ratio, number of seeds with ratio > 1, share of the EB arm's loss carried by its 5 worst parents, mean over seeds):

| EB arm | HH reference | seeds | EB/HH loss ratio (range) | seeds > 1 | worst-5 share of EB loss (%) |
|---|---|---|---|---|---|
| rc_eb_gmm | hh_binned_nug | 5 | 1.00--1.00 | 0/5 | 3 |
| rc_eb_gmm | hh_binned_nug_rR | 5 | 1.00--1.01 | 4/5 | 3 |
| rc_eb_gmm_r4 | hh_binned_nug | 5 | 0.99--1.00 | 0/5 | 3 |
| rc_eb_gmm_r4 | hh_binned_nug_rR | 5 | 0.99--1.00 | 2/5 | 3 |
| rc_eb_gmm_b4 | hh_binned_nug | 5 | 1.00--1.00 | 1/5 | 3 |
| rc_eb_gmm_b4 | hh_binned_nug_rR | 5 | 1.00--1.01 | 5/5 | 3 |

### E3o_G (true R = 4; primary group gripper_position)

| arm | seeds | R^2 % [95% CI] |
|---|---|---|
| hh_binned_nug (original, rank 4) | 5 | 93.3 [93.0, 93.7] |
| rc_eb_gmm (original, rank R) | 5 | 93.6 [93.2, 93.9] |
| rc_eb_gmm_b4 (post-hoc) | 5 | 93.3 [93.0, 93.7] |

Paired differences (R^2 points, [95% CI]):

| comparison | difference |
|---|---|
| rc_eb_gmm_b4 - rc_eb_gmm (binned vs global EB) | -0.22 [-0.28, -0.17] |
| ORIGINAL: EB(rank R) - HH(rank 4) | +0.22 [+0.15, +0.28] |
| EB binned(4 bins) - HH binned(8 bins, rank 4) | -0.00 [-0.07, +0.08] |

EB tail statistics (as in paper_cf/make_artifacts.py: per-seed EB/HH mean-loss ratio, number of seeds with ratio > 1, share of the EB arm's loss carried by its 5 worst parents, mean over seeds):

| EB arm | HH reference | seeds | EB/HH loss ratio (range) | seeds > 1 | worst-5 share of EB loss (%) |
|---|---|---|---|---|---|
| rc_eb_gmm | hh_binned_nug | 5 | 0.95--0.98 | 0/5 | 3 |
| rc_eb_gmm_b4 | hh_binned_nug | 5 | 0.98--1.01 | 3/5 | 3 |

### Summary: EB - HH, original and rank-matched (R^2 points [95% CI])

| cell | R | original EB - HH | EB(R) - HH(R) | EB(4) - HH(4) | EB binned - HH binned |
|---|---|---|---|---|---|
| E1o_P | 3 | +6.46 [+6.01, +6.94] | +6.30 [+5.82, +6.80] | +6.28 [+5.83, +6.76] | +6.01 [+5.52, +6.50] |
| E2o_P | 3 | +5.25 [+4.83, +5.66] | +5.05 [+4.68, +5.43] | +5.07 [+4.71, +5.45] | +4.85 [+4.47, +5.24] |
| E3o_P | 4 | +4.84 [+4.33, +5.37] | n/a | n/a | +3.59 [+3.07, +4.16] |
| SEALED | 4 | +3.23 [+3.01, +3.49] | n/a | n/a | +2.13 [+1.82, +2.47] |
| E2o_rd | 2 | -29.02 [-89.22, +4.77] | -30.40 [-90.25, +2.77] | +4.44 [+3.02, +5.97] | -46.68 [-179.87, +4.68] |
| fetch_iid50 | 2 | -2.17 [-6.28, -0.08] | -2.14 [-6.16, -0.08] | -4.44 [-10.34, -0.91] | -0.97 [-2.29, -0.03] |
| hand_affine100 | 2 | -5.86 [-17.82, -0.45] | -5.75 [-17.73, -0.24] | +0.02 [-0.25, +0.30] | -0.49 [-1.71, +0.35] |
| cup_iid50 | 2 | -1.10 [-1.53, -0.71] | +0.39 [-0.25, +1.19] | -0.47 [-0.90, -0.14] | -15.85 [-29.72, -7.26] |
| hand_iid50 | 2 | -0.37 [-0.49, -0.26] | -0.29 [-0.45, -0.12] | -0.22 [-0.31, -0.14] | -0.08 [-0.23, +0.04] |
| E1o_G | 3 | +0.04 [-0.01, +0.10] | +0.05 [+0.01, +0.10] | +0.03 [-0.03, +0.10] | -0.01 [-0.08, +0.04] |
| E2o_G | 3 | +0.02 [-0.03, +0.07] | -0.03 [-0.07, +0.01] | +0.06 [+0.02, +0.12] | +0.01 [-0.03, +0.05] |
| E3o_G | 4 | +0.22 [+0.15, +0.28] | n/a | n/a | -0.00 [-0.07, +0.08] |

## X4. Direct estimate of the ceiling-decomposition terms (finding I7)

`hh_binned_nug_exm` (post-hoc, privileged*) is hh_binned_nug with the SAME fitted kernel and nugget, evaluated about the EXACT conditional mean (parent mean over the draws of the opposite parity fold, as oracle_kernel*) instead of the learned mean. With one common linear rule L, mean term = R^2(hh_exm) - R^2(hh_binned_nug); kernel/remaining term = R^2(oracle_kernel*) - R^2(hh_exm). For comparison: the arm-difference reported in tab_ceiling, 'mean effect' = oracle_kernel* - oracle_kernel_lm* and 'kernel effect' = oracle_kernel_lm* - hh_binned_nug (R^2 points, [95% CI] paired).

| cell | seeds | hh_exm* R^2 | hh_binned_nug R^2 | oracle_kernel* R^2 | mean term (hh_exm - hh_nug) | kernel term (oracle_kernel - hh_exm) | tab_ceiling mean effect | tab_ceiling kernel effect |
|---|---|---|---|---|---|---|---|---|
| E1o_P | 5 | 89.1 | 88.7 | 87.0 | +0.33 [+0.21, +0.44] | -2.04 [-2.78, -1.41] | +0.49 [+0.34, +0.65] | -2.20 [-2.97, -1.55] |
| E1_nu50_gain_iid50 | 5 | 96.0 | 94.0 | 98.3 | +2.01 [+1.74, +2.36] | +2.23 [+1.88, +2.59] | +4.06 [+3.30, +4.95] | +0.18 [-0.46, +0.75] |
| E1_nu80_gain_iid50 | 5 | 95.0 | 91.3 | 98.3 | +3.64 [+3.14, +4.20] | +3.35 [+2.78, +3.98] | +13.10 [+8.62, +20.13] | -6.11 [-12.72, -2.14] |
| E2_cup_iid50 | 5 | 91.2 | 88.3 | 93.7 | +2.94 [+2.30, +3.83] | +2.50 [+2.15, +2.88] | +5.54 [+4.23, +7.29] | -0.11 [-1.63, +1.14] |
| E3_fetch_iid50 | 5 | 99.2 | 97.5 | 100.0 | +1.75 [+1.47, +2.09] | +0.77 [+0.59, +1.01] | +1.49 [+1.26, +1.78] | +1.04 [+0.81, +1.28] |
| E1_nu50_sat_iid50 | 5 | 82.2 | 79.1 | 95.2 | +3.06 [+2.60, +3.55] | +13.09 [+12.00, +14.23] | +10.81 [+8.55, +13.52] | +5.34 [+2.90, +7.34] |
| E1_nu50_deadzone_iid50 | 5 | 93.3 | 90.9 | 97.6 | +2.41 [+2.10, +2.78] | +4.31 [+3.82, +4.88] | +2.99 [+2.46, +3.71] | +3.74 [+3.07, +4.40] |
| E1_nu50_gain_iid100 | 5 | 94.8 | 93.5 | 97.2 | +1.37 [+1.15, +1.63] | +2.37 [+1.87, +2.90] | +2.64 [+2.11, +3.38] | +1.10 [+0.63, +1.61] |
| E2_cup_iid100 | 5 | 89.1 | 87.4 | 91.7 | +1.70 [+1.32, +2.16] | +2.64 [+2.16, +3.15] | +3.53 [+2.80, +4.36] | +0.82 [+0.05, +1.49] |
| E3_fetch_iid100 | 5 | 99.6 | 99.1 | 100.0 | +0.51 [+0.39, +0.67] | +0.43 [+0.31, +0.57] | +0.36 [+0.29, +0.44] | +0.58 [+0.43, +0.73] |
