# W3 results (40 units, 280 unit-rule bounds; strict coverage = UCB >= measured)

| variant | strict coverage all | unseen 39 units | worst rule (cov) | worst cell (cov) | median UCB/measured lsym | centre | minimax | blind | reuse | hh_lift |
|---|---|---|---|---|---|---|---|---|---|---|
| OLD_UNW | 0.768 (215/280) | 0.773 | blind 0.500 | GROT_E2o_off_rep 0.657 | 1.07 | 1.11 | 1.00 | 1.00 | 1.01 | 1.45 |
| OLD_F1 | 0.896 (251/280) | 0.894 | pi_minimax 0.750 | GROT_E2o_off_rep 0.800 | 1.12 | 1.16 | 1.01 | 1.02 | 1.03 | 1.53 |
| CLT | 0.939 (263/280) | 0.941 | pi_minimax 0.825 | GROT_E2o_off_rep 0.886 | 1.19 | 1.23 | 1.04 | 1.03 | 1.10 | 1.62 |
| BOOT | 0.943 (264/280) | 0.945 | pi_minimax 0.825 | GROT_E2o_off_rep 0.886 | 1.18 | 1.23 | 1.04 | 1.03 | 1.10 | 1.62 |
| HOEF | 1.000 (280/280) | 1.000 | pi_lsym 1.000 | GROT_E1o_rep 1.000 | 18.19 | 23.12 | 4.12 | 1.44 | 4.81 | 15.86 |
| EB | 1.000 (280/280) | 1.000 | pi_lsym 1.000 | GROT_E1o_rep 1.000 | 3.46 | 3.92 | 1.45 | 1.11 | 1.60 | 3.60 |
| BET | 1.000 (280/280) | 1.000 | pi_lsym 1.000 | GROT_E1o_rep 1.000 | 1.74 | 1.93 | 1.17 | 1.05 | 1.21 | 2.07 |
| CV_CLT | 0.936 (262/280) | 0.934 | pi_minimax 0.825 | GROT_E2o_off_rep 0.829 | 1.14 | 1.19 | 1.02 | 1.02 | 1.04 | 1.53 |
| CV_EB | 1.000 (280/280) | 1.000 | pi_lsym 1.000 | GROT_E1o_rep 1.000 | 3.27 | 3.80 | 1.40 | 1.10 | 1.52 | 3.46 |
| CV_BET | 1.000 (280/280) | 1.000 | pi_lsym 1.000 | GROT_E1o_rep 1.000 | 1.73 | 1.90 | 1.15 | 1.04 | 1.17 | 2.05 |

Per-rule strict coverage:

| variant | pi_lsym | pi_centre | pi_minimax | reuse | blind | hh_lift | zc |
|---|---|---|---|---|---|---|---|
| OLD_UNW | 0.850 | 0.950 | 0.550 | 0.575 | 0.500 | 1.000 | 0.950 |
| OLD_F1 | 0.800 | 0.975 | 0.750 | 0.850 | 0.900 | 1.000 | 1.000 |
| CLT | 0.975 | 0.975 | 0.825 | 0.875 | 0.950 | 1.000 | 0.975 |
| BOOT | 0.975 | 0.975 | 0.825 | 0.875 | 0.975 | 1.000 | 0.975 |
| HOEF | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| EB | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| BET | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| CV_CLT | 0.900 | 0.975 | 0.825 | 0.850 | 1.000 | 1.000 | 1.000 |
| CV_EB | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| CV_BET | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

Per-cell strict coverage:

| variant | GROT_E1o | GROT_E1o_rep | GROT_E2o | GROT_E2o_off | GROT_E2o_off_rep | GROT_E2o_rep | GROT_E2o_weak | GROT_E2o_weak_rep |
|---|---|---|---|---|---|---|---|---|
| OLD_UNW | 0.94 | 0.86 | 0.71 | 0.66 | 0.66 | 0.91 | 0.69 | 0.71 |
| OLD_F1 | 0.97 | 0.89 | 1.00 | 0.89 | 0.80 | 0.97 | 0.83 | 0.83 |
| CLT | 1.00 | 0.91 | 0.91 | 0.94 | 0.89 | 0.97 | 0.91 | 0.97 |
| BOOT | 1.00 | 0.91 | 0.91 | 0.94 | 0.89 | 0.97 | 0.91 | 1.00 |
| HOEF | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| EB | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| BET | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| CV_CLT | 1.00 | 0.91 | 1.00 | 0.94 | 0.83 | 1.00 | 0.91 | 0.89 |
| CV_EB | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| CV_BET | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

P4 calibration of the exchangeable estimator (identified-risk rules): z = (measured - theta)/sqrt(se^2 + se_meas^2)

- EX pi_lsym: mean -0.05, sd 0.98, n 40
- EX reuse: mean +0.34, sd 0.88, n 40
- EX blind: mean +0.16, sd 0.77, n 40
- EX-CV pi_lsym: mean -0.03, sd 1.11, n 40
- EX-CV reuse: mean +0.53, sd 0.81, n 40
- EX-CV blind: mean +0.27, sd 0.66, n 40

A1 efficiency: median se(EX-CV)/se(EX) for pi_lsym = 0.81
Range: median hi/measured for pi_lsym: EX 379, CV 383; exceedance of B (fraction of fold-C points) max 0.0000

**Verdicts**: P1 PASS, P2 FAIL, P3 PASS (CLT 0.939 vs OLD_UNW 0.768), A1 FAIL, A2 FAIL, A3 FAIL
**Decision (prereg rule)**: PARTIAL (valid but loose)
