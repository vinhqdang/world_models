# Kill test for Identified-Set Rollouts (E1, 32 px) - generated report

Generated from `verdict.json` by `experiments/make_report.py`; every number below is read from the stored results. Y_scale = 16.81 px.

## Outcome (section 8.5 label)

**KILL-K2 (no separation)**

## Step 0: scene gate

| quantity | value | required | status |
|---|---|---|---|
| C1 fraction under pi | 0.495 | 0.35-0.65 | PASS |
| C0 fraction under pi | 0.505 | 0.35-0.65 | PASS |
| median R3 width C0 (px; n R3 = 1500) | 11.13 (0.66 Y_scale) | >= 0.2 Y_scale | PASS |
| median R3 width C1 (px) | 0.890 | <= 1 px | PASS |
| median R2 width C0 (px) | 11.62 (0.69 Y_scale) | >= 0.2 Y_scale | PASS |

Gate overall: **PASS**; late collisions under pi: 0.0000.

## Step 1: controls

| control | numbers | required | status |
|---|---|---|---|
| PC (sim-ISR R2-U) | C1|P0: LB 0.988, C0|P0: LB 0.995, C1|P1: LB 0.986, C0|P1: LB 0.996; Delta_R2 = 8.42 px (0.50 Y_scale) | all LB >= 0.85, Delta >= 0.2 Y_scale | PASS |
| NC1 seed 0 (shuffled anchor) | Delta = -0.00 px = -0.000 Delta_R2 | < 0.5 Delta_R2 | PASS |
| NC2 seed 0 (argmin only) | C0,P0 coverage 0.810, Wilson UB 0.836 (n=758) | UB < 0.85 | PASS |
| NC1 seed 1 (shuffled anchor) | Delta = -0.07 px = -0.008 Delta_R2 | < 0.5 Delta_R2 | PASS |
| NC2 seed 1 (argmin only) | C0,P0 coverage 0.737, Wilson UB 0.768 (n=758) | UB < 0.85 | PASS |

All controls behave as specified: **PASS**.

## Step 2: model gate

| seed | delta_bar (px) | / Y_scale | required | status |
|---|---|---|---|---|
| 0 | 1.478 | 0.088 | <= 0.10 | PASS |
| 1 | 1.355 | 0.081 | <= 0.10 | PASS |

## Step 3: criteria (ISR-U, each seed separately)

| criterion | quantity | seed 0 | seed 1 | requirement | seed 0 | seed 1 |
|---|---|---|---|---|---|---|
| P1 validity | Wilson LB C1|P0 (cov, n) | 0.990 (0.997, 742) | 0.988 (0.996, 742) | >= 0.85 | PASS | PASS |
| P1 validity | Wilson LB C0|P0 (cov, n) | 0.995 (1.000, 758) | 0.995 (1.000, 758) | >= 0.85 | PASS | PASS |
| P1 validity | Wilson LB C1|P1 (cov, n) | 0.921 (0.942, 639) | 0.912 (0.934, 639) | >= 0.85 | PASS | PASS |
| P1 validity | Wilson LB C0|P1 (cov, n) | 0.985 (0.993, 855) | 0.973 (0.984, 855) | >= 0.85 | PASS | PASS |
| P1 overall | all four cells | | | | PASS | PASS |
| P2 efficiency | median X on C1, P0 (Y_scale units) | 0.502 | 0.282 | <= 0.30 | FAIL | PASS |
| P2 efficiency | median Eff on C0, P0 (n=750/750) | 1.160 | 0.873 | <= 1.5 | PASS | PASS |
| P3 separation | Delta_ISR (px) vs Delta_R2 = 8.42 | 1.38 | 2.03 | >= 0.5 Delta_R2 | FAIL | FAIL |
| P4 gap | ISR cov C0,P1 vs best -pi baseline (B5d: 0.832) + 0.10 | 0.993 | 0.984 | >= 0.932 | PASS | PASS |
| S structure | median principal angle (deg; n=741/741 of 741 eligible) | 68.2 | 86.7 | <= 20 | FAIL | FAIL |
| S structure | median null-segment recovery | 1.000 | 1.000 | >= 0.7 | PASS | PASS |
| PASS (P1-P4) | | | | | FAIL | FAIL |

### Kill conditions

| condition | evaluation | fires |
|---|---|---|
| K1 no gap | B2: LB(C1,P1)=0.83, LB(C0,P1)=0.79, W(C1)/W(C0)=0.89; B3MCD: LB(C1,P1)=0.58, LB(C0,P1)=0.49, W(C1)/W(C0)=0.99; B3het: LB(C1,P1)=0.71, LB(C0,P1)=0.80, W(C1)/W(C0)=0.89; B4a: LB(C1,P1)=0.55, LB(C0,P1)=0.54, W(C1)/W(C0)=1.00; B4b: LB(C1,P1)=0.51, LB(C0,P1)=0.57, W(C1)/W(C0)=0.81; B4d: LB(C1,P1)=0.66, LB(C0,P1)=0.64, W(C1)/W(C0)=0.99; B5b: LB(C1,P1)=0.73, LB(C0,P1)=0.79, W(C1)/W(C0)=0.81; B5d: LB(C1,P1)=0.77, LB(C0,P1)=0.81, W(C1)/W(C0)=0.87; B9: LB(C1,P1)=0.59, LB(C0,P1)=0.57, W(C1)/W(C0)=0.98 | False |
| K2 no separation | Delta_ISR/Delta_R2 = 0.16 (seed 0), 0.24 (seed 1); fires if < 0.25 | True |
| K3 no validity | min Wilson UB over four P1 cells: 0.958, 0.951; fires if < 0.80 | False |

### Anchor coverage and set sizes (ISR-U)

| seed | anchor coverage P0 / P1 / P3 | median |I(C)| P0 / P1 / P3 |
|---|---|---|
| 0 | 0.993 / 0.926 / 0.957 | 850 / 829 / 845 |
| 1 | 0.987 / 0.919 / 0.951 | 869 / 834 / 849 |

## Step 4: flattened comparison (section 8.5)

| method | seed-avg Wilson LB (C1P0, C0P0, C1P1, C0P1) | coverage-matches | rho seed0 (C0P0, C0P1, C1P0) | rho seed1 | ISR wins |
|---|---|---|---|---|---|
| B2-U | 0.947, 0.901, 0.878, 0.852 | True | 6.47, 3.50, 6.70 | 4.90, 2.79, 4.64 | False |
| B3MCD-U | 0.975, 0.975, 0.778, 0.750 | False | 4.04, 1.63, 3.16 | 3.06, 1.30, 2.19 | False |
| B3het-U | 0.955, 0.927, 0.812, 0.874 | False | 6.29, 3.61, 6.31 | 4.76, 2.88, 4.37 | False |
| B4a-U | 0.969, 0.973, 0.757, 0.770 | False | 4.11, 1.89, 3.12 | 3.11, 1.50, 2.16 | False |
| B4b-U | 0.972, 0.971, 0.771, 0.762 | False | 4.20, 1.88, 2.94 | 3.18, 1.50, 2.04 | False |
| B4d-U | 0.976, 0.972, 0.820, 0.737 | False | 3.62, 2.08, 3.28 | 2.75, 1.66, 2.27 | False |
| B5b-U | 0.956, 0.936, 0.831, 0.866 | False | 6.17, 3.66, 6.25 | 4.68, 2.92, 4.33 | False |
| B5d-U | 0.963, 0.959, 0.844, 0.842 | False | 5.36, 3.73, 5.82 | 4.06, 2.97, 4.03 | False |
| B6U-U | 0.915, 0.953, 0.854, 0.849 | False | 4.35, 2.90, 4.72 | 3.30, 2.31, 3.27 | False |
| B6O-U | 0.957, 0.959, 0.847, 0.856 | False | 3.93, 3.77, 4.07 | 2.98, 3.01, 2.82 | False |
| B7-oracle | 0.867, 0.867, 0.904, 0.915 | True | 6.40, 3.54, 6.93 | 4.85, 2.83, 4.80 | False |
| B9-U | 0.971, 0.974, 0.772, 0.804 | False | 3.86, 1.96, 2.98 | 2.93, 1.56, 2.06 | False |

Coverage-matching methods: ['B2-U', 'B7-oracle']. S passes (both seeds): False. PASS (both seeds): False.

## Coverage and width tables (all methods; from kill_test.csv)

Mean over seeds of coverage / median width (px); R2 is seed-independent.

|                   |   ('cov', 'P0', 'C0') |   ('cov', 'P0', 'C1') |   ('cov', 'P1', 'C0') |   ('cov', 'P1', 'C1') |   ('med_w', 'P0', 'C0') |   ('med_w', 'P0', 'C1') |   ('med_w', 'P1', 'C0') |   ('med_w', 'P1', 'C1') |
|:------------------|----------------------:|----------------------:|----------------------:|----------------------:|------------------------:|------------------------:|------------------------:|------------------------:|
| ('B1', 'point')   |                 0     |                 0     |                 0     |                 0     |                   0     |                   0     |                   0     |                   0     |
| ('B2', 'U')       |                 0.922 |                 0.963 |                 0.876 |                 0.903 |                   1.71  |                   1.553 |                   1.793 |                   2.283 |
| ('B2', 'pi')      |                 0.877 |                 0.92  |                 0.818 |                 0.855 |                   1.478 |                   1.321 |                   1.56  |                   2.05  |
| ('B2', 'raw')     |                 0.875 |                 0.918 |                 0.816 |                 0.852 |                   1.473 |                   1.315 |                   1.555 |                   2.045 |
| ('B3MCD', 'U')    |                 0.986 |                 0.986 |                 0.779 |                 0.81  |                   3.136 |                   3.128 |                   3.276 |                   3.358 |
| ('B3MCD', 'pi')   |                 0.846 |                 0.918 |                 0.527 |                 0.621 |                   1.676 |                   1.667 |                   1.815 |                   1.897 |
| ('B3MCD', 'raw')  |                 0.579 |                 0.65  |                 0.288 |                 0.373 |                   0.859 |                   0.851 |                   0.999 |                   1.081 |
| ('B3het', 'U')    |                 0.946 |                 0.97  |                 0.896 |                 0.843 |                   1.844 |                   1.68  |                   1.862 |                   2.081 |
| ('B3het', 'pi')   |                 0.876 |                 0.923 |                 0.828 |                 0.746 |                   1.464 |                   1.3   |                   1.482 |                   1.701 |
| ('B3het', 'raw')  |                 0.854 |                 0.896 |                 0.798 |                 0.723 |                   1.382 |                   1.217 |                   1.4   |                   1.618 |
| ('B4a', 'U')      |                 0.985 |                 0.982 |                 0.798 |                 0.79  |                   3.088 |                   3.088 |                   3.088 |                   3.088 |
| ('B4a', 'pi')     |                 0.866 |                 0.918 |                 0.569 |                 0.588 |                   1.677 |                   1.677 |                   1.677 |                   1.677 |
| ('B4b', 'U')      |                 0.983 |                 0.984 |                 0.79  |                 0.804 |                   2.999 |                   3.42  |                   2.999 |                   3.42  |
| ('B4b', 'pi')     |                 0.895 |                 0.887 |                 0.602 |                 0.553 |                   1.83  |                   1.48  |                   1.83  |                   1.48  |
| ('B4d', 'U')      |                 0.984 |                 0.987 |                 0.766 |                 0.85  |                   3.581 |                   2.923 |                   2.139 |                   3.266 |
| ('B4d', 'pi')     |                 0.866 |                 0.918 |                 0.671 |                 0.696 |                   1.644 |                   1.627 |                   2.407 |                   2.183 |
| ('B5b', 'U')      |                 0.953 |                 0.97  |                 0.889 |                 0.86  |                   1.91  |                   1.725 |                   1.982 |                   2.089 |
| ('B5b', 'pi')     |                 0.891 |                 0.892 |                 0.813 |                 0.768 |                   1.583 |                   1.287 |                   1.655 |                   1.669 |
| ('B5d', 'U')      |                 0.973 |                 0.976 |                 0.867 |                 0.872 |                   2.32  |                   1.91  |                   1.989 |                   2.24  |
| ('B5d', 'pi')     |                 0.885 |                 0.91  |                 0.832 |                 0.805 |                   1.534 |                   1.339 |                   1.681 |                   1.781 |
| ('B5raw', 'raw')  |                 0.861 |                 0.87  |                 0.763 |                 0.74  |                   1.442 |                   1.234 |                   1.515 |                   1.608 |
| ('B6O', 'U')      |                 0.973 |                 0.972 |                 0.88  |                 0.875 |                   3.365 |                   2.861 |                   2.119 |                   2.508 |
| ('B6Oraw', 'raw') |                 0.982 |                 0.989 |                 0.932 |                 0.932 |                   3.662 |                   3.286 |                   2.416 |                   2.914 |
| ('B6U', 'U')      |                 0.968 |                 0.935 |                 0.873 |                 0.881 |                   2.859 |                   2.174 |                   2.633 |                   2.899 |
| ('B6Uraw', 'raw') |                 0.985 |                 0.995 |                 0.936 |                 0.965 |                   3.351 |                   2.982 |                   3.126 |                   3.69  |
| ('B7', 'oracle')  |                 0.891 |                 0.892 |                 0.933 |                 0.926 |                   1.583 |                   1.287 |                   2.442 |                   2.628 |
| ('B9', 'U')       |                 0.985 |                 0.983 |                 0.83  |                 0.804 |                   3.297 |                   3.265 |                   3.304 |                   3.263 |
| ('B9', 'pi')      |                 0.865 |                 0.908 |                 0.602 |                 0.629 |                   1.783 |                   1.751 |                   1.789 |                   1.749 |
| ('B9', 'raw')     |                 0.369 |                 0.423 |                 0.205 |                 0.211 |                   0.552 |                   0.52  |                   0.558 |                   0.518 |
| ('ISR', 'U')      |                 1     |                 0.997 |                 0.988 |                 0.938 |                  12.081 |                  10.377 |                  10.953 |                   9.496 |
| ('NC1', 'U')      |                 1     |                 1     |                 1     |                 0.996 |                  26.986 |                  27.022 |                  25.872 |                  26.163 |
| ('NC2', 'U')      |                 0.774 |                 0.906 |                 0.416 |                 0.686 |                   2.748 |                   2.918 |                   1.3   |                   2.918 |
| ('R2', 'U')       |                 1     |                 0.996 |                 1     |                 0.995 |                  11.621 |                   3.196 |                   8.024 |                   1.12  |

## Models and timings

- `stage_a_seed0`: {"seed": 0, "wall_s": 144.64490580558777, "threads": 2}
- `baselines_seed0`: {"seed": 0, "cfg_b1": 1, "cfg_b3": 1, "cfg_b9": 1, "b1_family_s": 77.19454908370972, "total_s": 373.46633315086365}
- `stage_a_seed1`: {"seed": 1, "wall_s": 140.4059693813324, "threads": 2}
- `baselines_seed1`: {"seed": 1, "cfg_b1": 1, "cfg_b3": 1, "cfg_b9": 1, "b1_family_s": 85.1582350730896, "total_s": 419.00129675865173}

Stage-B checkpoints (D_des loss, wall-clock per training, single thread):

- b1_seed0_cfg0.pt: des_loss 0.0010391, wall 265s, hidden 128, lr 0.001
- b1_seed0_cfg1.pt: des_loss 0.00088086, wall 703s, hidden 256, lr 0.001
- b1_seed0_cfg1_m1.pt: des_loss 0.00091673, wall 1377s, hidden 256, lr 0.001
- b1_seed0_cfg1_m2.pt: des_loss 0.00086447, wall 1362s, hidden 256, lr 0.001
- b1_seed0_cfg1_m3.pt: des_loss 0.00090081, wall 1369s, hidden 256, lr 0.001
- b1_seed0_cfg1_m4.pt: des_loss 0.00083056, wall 565s, hidden 256, lr 0.001
- b1_seed0_cfg2.pt: des_loss 0.0013708, wall 329s, hidden 128, lr 0.0003
- b1_seed0_cfg3.pt: des_loss 0.0011404, wall 822s, hidden 256, lr 0.0003
- b1_seed1_cfg0.pt: des_loss 0.0010155, wall 292s, hidden 128, lr 0.001
- b1_seed1_cfg1.pt: des_loss 0.00083851, wall 674s, hidden 256, lr 0.001
- b1_seed1_cfg1_m1.pt: des_loss 0.00089056, wall 977s, hidden 256, lr 0.001
- b1_seed1_cfg1_m2.pt: des_loss 0.00087995, wall 972s, hidden 256, lr 0.001
- b1_seed1_cfg1_m3.pt: des_loss 0.00086783, wall 761s, hidden 256, lr 0.001
- b1_seed1_cfg1_m4.pt: des_loss 0.00085815, wall 758s, hidden 256, lr 0.001
- b1_seed1_cfg2.pt: des_loss 0.0015247, wall 413s, hidden 128, lr 0.0003
- b1_seed1_cfg3.pt: des_loss 0.0011435, wall 677s, hidden 256, lr 0.0003
- b3_seed0_cfg0.pt: des_loss 0.0010443, wall 658s, hidden 128, lr 0.001
- b3_seed0_cfg1.pt: des_loss 0.00095192, wall 1443s, hidden 256, lr 0.001
- b3_seed0_cfg2.pt: des_loss 0.0013351, wall 639s, hidden 128, lr 0.0003
- b3_seed0_cfg3.pt: des_loss 0.0012128, wall 1436s, hidden 256, lr 0.0003
- b3_seed1_cfg0.pt: des_loss 0.00101, wall 1005s, hidden 128, lr 0.001
- b3_seed1_cfg1.pt: des_loss 0.00085579, wall 1237s, hidden 256, lr 0.001
- b3_seed1_cfg2.pt: des_loss 0.0012907, wall 1536s, hidden 128, lr 0.0003
- b3_seed1_cfg3.pt: des_loss 0.0011205, wall 1245s, hidden 256, lr 0.0003
- b9_seed0_cfg0.pt: des_loss 68.825, wall 316s, hidden 128, lr 0.001
- b9_seed0_cfg1.pt: des_loss 62.217, wall 706s, hidden 256, lr 0.001
- b9_seed0_cfg2.pt: des_loss 104.68, wall 302s, hidden 128, lr 0.0003
- b9_seed0_cfg3.pt: des_loss 182.38, wall 687s, hidden 256, lr 0.0003
- b9_seed1_cfg0.pt: des_loss 67.98, wall 336s, hidden 128, lr 0.001
- b9_seed1_cfg1.pt: des_loss 61.413, wall 679s, hidden 256, lr 0.001
- b9_seed1_cfg2.pt: des_loss 93.588, wall 857s, hidden 128, lr 0.0003
- b9_seed1_cfg3.pt: des_loss 88.993, wall 613s, hidden 256, lr 0.0003
- isr_seed0_cfg0.pt: des_loss 0.012498, wall 294s, hidden 128, lr 0.001
- isr_seed0_cfg1.pt: des_loss 0.010959, wall 725s, hidden 256, lr 0.001
- isr_seed0_cfg2.pt: des_loss 0.43886, wall 349s, hidden 128, lr 0.0003
- isr_seed0_cfg3.pt: des_loss 0.438, wall 833s, hidden 256, lr 0.0003
- isr_seed1_cfg0.pt: des_loss 0.011647, wall 316s, hidden 128, lr 0.001
- isr_seed1_cfg1.pt: des_loss 0.010763, wall 686s, hidden 256, lr 0.001
- isr_seed1_cfg2.pt: des_loss 0.44341, wall 361s, hidden 128, lr 0.0003
- isr_seed1_cfg3.pt: des_loss 0.44213, wall 697s, hidden 256, lr 0.0003

Total single-thread training wall-clock summed over all runs (core-hours): b1: 3.42, b3: 2.56, b9: 1.25, isr: 1.18; all Stage B: 8.41.
ISR replay inference (ms per context, |S| = 1024, one thread, measured under CPU oversubscription): {"0": {"des": 484.0, "cal": 874.0, "te_P0": 865.0, "te_P1": 867.0, "te_P3": 391.0}, "1": {"des": 333.0, "cal": 386.0, "te_P0": 342.0, "te_P1": 335.0, "te_P3": 335.0}}
Oracle wall-clock (single thread): r2_cal.npz: 560 s; r2_des.npz: 109 s; r2_te_P0.npz: 303 s; r2_te_P1.npz: 271 s; r2_te_P3.npz: 260 s; r3_0_500.npz: 345 s; r3_1000_1500.npz: 326 s; r3_500_1000.npz: 340 s

Total evaluation wall time: 5 s.

## Post-hoc width diagnostics (not used by any criterion; `diagnose_widths.py`)

| seed | stratum (P0) | median W | median spread of yhat over I(C) | median max delta in I(C) | median |I(C)| (fraction of library) |
|---|---|---|---|---|---|
| 0 | C1 | 12.44 | 5.07 | 5.61 | 803 (0.78) |
| 0 | C0 | 13.82 | 7.34 | 5.61 | 1007 (0.98) |
| 1 | C1 | 8.31 | 4.89 | 2.46 | 833 (0.81) |
| 1 | C0 | 10.34 | 7.23 | 2.46 | 1011 (0.99) |

Anchor relative-score percentiles on D_cal (50/90/95/99): seed 0: 4.7/55.2/87.7/163.0; seed 1: 3.6/50.2/83.8/176.2. Anchor readout |error| percentiles on D_cal (px, 50/90/95/99): seed 0: 0.29/1.27/2.00/5.59; seed 1: 0.30/1.02/1.39/2.48.

Pooling log (cells with n < 300): none

## Operationalisations (where DESIGN.md is silent; chosen before seeing the affected result)

1. **Keypoint units and sorting.** Keypoints are the spatial-softmax soft-argmax of the 8x8 feature map in pixel units of the input (cell centres at (i+0.5)*4); the two keypoints are sorted by x (13.4). The right keypoint (index 1) gives the E1 predicted readout.
2. **Dynamics scaling.** Positions are fed to the interaction network as px/16, relative positions as px/2, velocities in px/frame; the velocity increment is multiplied by 0.3. The pair term excludes self-pairs. For E1 the action input of f is zero for t >= 1 (13.2); the per-trial action (v/2) enters q as an input channel. q sees the keypoint states z_t = (k_t, k_t - k_{t-1}) for t = 1..11.
3. **Completeness loss.** tr Cov_batch(phi) and the variance hinge use phi_F over the 16-episode batch; the agreement term is the batch mean of ||phi_A - phi_B||^2. Teacher forcing: per rollout step and per rollout, Bernoulli(p) with p decaying linearly from 1 to 0 over the first 20% of steps (13.17), applied to every Stage-B method.
4. **Model selection.** The 4 tuning configurations (lr {1e-3, 3e-4} x hidden {128, 256}) are trained for the full 8000 steps for ISR, B1, B3 and B9; the winner is the lowest loss on D_des (ISR: L_comp with fixed half-splits; B1/B3: pair loss; B9: ELBO), never coverage. B2 members 1-4 are trained at B1's selected configuration (member 0 is B1); this is a compute-motivated simplification of "4 configurations each".
5. **B-family heads** (5.1, 13.11): inputs (d, z^q_1/H) standardised with D_tr statistics; trained on the 4 (context-design ID trial, query-design ID trial) pairs of each D_tr episode, 2500 Adam steps, batch 512; 4 configurations; selection by own loss on D_des. Heads regress the pixel-functional readout of the query-design ID trial (frame 8). B3-het uses the dropout backbone's deterministic descriptor. B3-MCD/B3-het/B2/B9 conformalised variants use marginal CQR; B4 is split conformal on |y - yhat_B1| (marginal / by flag / by 6-means cluster of d fitted on D_tr contexts); B5b/B5d/B6 are Mondrian CQR. B9 uses a Gaussian likelihood with sigma = 0.3 px (beta = 1, latent dimension 4). B6-U weights are the label-free 20-NN density weights of the episode-mean descriptor, clipped at 20 x median; B6-O uses pi_U/pi unclipped. B7 uses the true density ratio pi'/pi at the D_cal-pi thetas, Mondrian by flag, test weight set to the maximum calibration weight of the flag group; pi' is pi (P0), the P1 prior or uniform (P3).
6. **Seed averaging for baselines** (P4, K1, 8.5): the mean over the two seeds of the per-seed quantity (coverage, Wilson lower bound, median width ratio, mean IS); ISR is always evaluated per seed. Baselines use the same test sets for both seeds.
7. **R2.** Grid 96 x 96 over unit coordinates (log r, mu); observed positions are blob centroids of the context frames (frames with one merged blob contribute 2*(mean(x_A,x_B) - centroid)^2); all T = 12 frames are scored (true simulator, known initial state); anchor = nearest grid node to theta_true; cells = k-means (k-means++, 10 restarts, seed 0) of the grid in unit coordinates; strata (flag, m), merge algorithm, alpha1 = alpha2 = 0.05 and the Mondrian structure are those of ISR (same code), including sigma^2, c_0 and m cut-points from D_des; the R2 set includes its own delta_b.
8. **R3.** For every P0 test context (1500): 512 x 512 grid in unit coordinates plus a 2000-point line along each coordinate axis through theta_true, tolerance 0.05 px on both pucks and all 12 frames (pruned frame-by-frame), union with theta_true; width = range of the noise-free query readout over the set. R3 is not computed for P1 and P3 (no criterion needs it).
9. **Fisher / structure.** State-level map = x positions (px) of both pucks at frames 2..11, central differences with step 1e-3 in unit coordinates, sigma_c measured on 400 isolated renders (0.030 px). A context has a 1-D null space if lambda_min/lambda_max < 1e-3 and puck A moves in >= 3 frames. Principal axis: first right singular vector of the centred unit-coordinate thetas of the library members in I(C) (needs |I(C)| >= 5; contexts with smaller sets are not counted in the angle median, their number is reported). Null-segment recovery: projection onto the null eigenvector of (theta - theta_true) in unit coordinates, bins of width 0.05, over the R3 set and over the members of I(C).
10. **Y_scale** = 1st-99th percentile range of the pixel-functional query readout on 500 fresh uniform draws (seed 1099): 16.8 px (the Monte-Carlo value quoted in the design is 17.7 px). All Y_scale-relative thresholds use 16.8 px.
11. **Strata for criteria.** C1/C0 come from the simulator (collision frame index; 13.18); the observable flag used by ISR/B4b/B5b/B6/B7 is the pixel flag (B moved >= 0.5 px by the readout functional). They differ on contexts with a weak collision (about 20% of C1 have flag 0).
12. **Cell rule (n >= 300).** Cells are evaluated per prior; cells with n < 300 fall back to P0 u P3 pooled and are logged (none expected for the kill-test sets).
13. **Interval score** IS_0.1 uses the hull of the method's set; baselines' intervals are single intervals.
14. **Decision flow** (run_eval.py): Step-0 gate -> controls -> model gate -> K1, K2, K3 -> PASS (P1-P4, both seeds) -> 8.5 table; the first failing step determines the label (gate failure and control misbehaviour are bugs, not kills; model-gate failure is inconclusive). K1 does not wait for the controls.

## Departures from DESIGN.md (all labelled)

- **D1 (Stage A).** DESIGN.md 3.1 trains E and D as a keypoint autoencoder with a reconstruction loss only. Implemented literally (spec decoder with coordinate channels, 3x3 convs, 6000 steps) the learned keypoints are an arbitrary warp of the puck positions: offset 6.1-9.8 px against blob centroids, residual sd 2.2-4.4 px (`runs/spec_decoder_keypoint_misalignment.json`), so the keypoint readout cannot be compared with the pixel readout. Pilots with a locality-constrained decoder (1x1 convs, no coordinate channels, heatmap-width curricula, intensity prior in the encoder; 2000-5000 steps) did not align the keypoints either (offsets 3-9 px; logs not kept in the repository, summarised here). **Used instead:** E (identical architecture) is trained for 6000 steps (batch 128, Adam 1e-3 cosine, same seeds) to regress the x blob centroids of a fixed pixel functional on D_tr frames (merged blob: one centroid for both keypoints; y target = 16 px). No simulator state or theta labels are used; the decoder D is not trained because no kill-test criterion uses pixel decoding. Resulting keypoint-vs-centroid alignment on D_des: `runs/stage_a_keypoint_alignment.json`. Applies identically to ISR and all learned baselines.
- **D2 (not computed, no kill-test criterion).** Pixel envelopes, delta^px, IG, the out-of-support flag, probing and decisions (3.4, 3.5), ablations A1-A9, R1 (ABC posterior) and the V-criteria belong to the full study or to no kill criterion and were not implemented.
- **D3 (compute).** The training of 4 tuning configurations for each of ISR, B1, B3 and B9 and two seeds was run in full; wall-clock times are in the section above. B2 members 1-4 reuse B1's selected configuration (operationalisation 4).

## Reading guide and caveats (added after the evaluation; none of this changes a criterion)

- The formal outcome is the 8.4 kill condition **K2** (both gate and controls passed, so K2 applies). The 8.5 table is only entered after PASS (P1-P4 on both seeds) and was not reached; the flattened comparison is nevertheless reported above for information (B2-U and B7 coverage-match; ISR would not win efficiency against them, rho >> 1.05).
- Seed 1 is close to the K2 boundary (Delta_ISR/Delta_R2 = 0.24 against 0.25; seed 0: 0.16). K2 fires if either seed is below 0.25, so it fires. No second iteration is licensed by section 8.4 because a K condition fired (the one allowed iteration is for the inconclusive band only), and none was run.
- Where the ISR width comes from (post-hoc, `diagnostics.json`): the thresholds tau_kappa (95% order statistic of the anchor relative score, 28-308 in units of sigma_k^2) are far above the scale on which the relative score discriminates members, so I(C) holds 78-81% of the library on C1 contexts and 98-99% on C0; the hull is then the spread of the members' predicted readouts (5 px on C1, 7 px on C0) plus twice the largest per-cluster delta (cluster delta between 0.65 and 5.6 px, set by the sparsest library clusters). The anchor is the nearest library member in descriptor space, so its relative score absorbs library discretisation and model misfit, not noise (Remark 3).
- Sim-ISR (R2) with the frozen 96 x 96 anchored procedure is itself not as sharp as the state-level numbers quoted in 6.1: median width 3.2 px on C1 (0.19 Y_scale) and 11.6 px on C0 under P0, because its anchor is the nearest grid node (grid spacing 0.0105 in unit coordinates, large against sigma_c = 0.03 px) and its own delta_b is calibrated on that discretisation. The positive control passes with this R2.
- The query design puts the collision between frames 0 and 1, so z^q_1 already carries B's post-collision displacement: the amortised heads (B2, B3, B5, B6) predict y within about 1.5-3 px on both strata from (d, z^q_1) alone. This is a property of the frozen scene, reported because it explains the narrow baseline widths in the tables.
- Several baselines (-pi, P1) lose coverage as the design predicts (best -pi baseline, B5d, covers 0.83 of C0 under P1, seed-averaged), so K1 does not fire and P4 passes.
- Wall-clock: data generation (1.2M frames) about 8 min on 4 cores; Stage A (distilled encoder) 2.4 min per seed; Stage B: 8.4 single-thread core-hours in total (4 tuning configurations x {ISR, B1, B3, B9} x 2 seeds + 8 B2 members; many of these ran 3-9x oversubscribed on 4 cores), against the 2.15 core-hours the design budgets for the learned models, because the 4-configuration tuning grid multiplies the per-model cost and hidden = 256 is 2-3x slower per step than 128; ISR replay inference 0.33-0.87 s per context at |S| = 1024 with hidden 256 (design benchmark 33 ms at hidden 128, no contention). Elapsed time from the first data generation to the final evaluation was about 3 h, of which about 1 h was spent on the Stage-A pilots that led to D1.

