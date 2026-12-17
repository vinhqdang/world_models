# W1 results (transport share: 100 = oracle BLUP, 0 = blind; mean over seeds [min, max])


## NL1 (3 seeds), reuse share -10.6; CV choice per seed: ['rff6', 'rff6', 'poly4']

| basis | q | pi_lsym | pi_centre | zc | hh_single | median skew width / tr M | lsym risk true vs identified (rel. diff) |
|---|---|---|---|---|---|---|---|
| lin | 2 | -0.6 [-3.1, 1.9] | -5.2 [-7.1, -1.9] | -5.1 [-8.0, -2.6] | -9.8 [-12.6, -6.9] | 0.222 | 0.908 |
| poly2 | 3 | 19.4 [17.9, 21.2] | 14.7 [13.4, 16.4] | 18.1 [16.9, 19.8] | 11.9 [10.3, 13.9] | 0.412 | 0.508 |
| poly3 | 4 | 21.4 [20.6, 22.6] | 18.6 [16.6, 19.7] | 20.4 [19.8, 21.3] | 18.4 [4.2, 35.6] | 0.926 | 0.243 |
| poly4 | 5 | 16.7 [15.2, 18.0] | 16.6 [14.8, 18.1] | 15.1 [13.8, 16.7] | 35.1 [29.9, 38.4] | 6.255 | 0.094 |
| rff6 | 7 | 19.1 [18.3, 19.6] | 19.9 [18.7, 20.7] | 19.6 [18.5, 20.4] | 51.2 [43.9, 62.7] | 6.964 | 121.316 |

## NL2 (3 seeds), reuse share 79.2; CV choice per seed: ['poly3', 'poly3', 'poly3']

| basis | q | pi_lsym | pi_centre | zc | hh_single | median skew width / tr M | lsym risk true vs identified (rel. diff) |
|---|---|---|---|---|---|---|---|
| lin | 2 | 85.2 [84.8, 85.9] | 84.6 [84.0, 85.4] | 85.0 [84.7, 85.7] | 85.5 [85.0, 86.3] | 0.136 | 0.753 |
| poly2 | 3 | 89.8 [88.8, 91.1] | 92.0 [91.2, 93.2] | 89.2 [88.3, 90.3] | 92.4 [92.0, 93.2] | 0.294 | 0.255 |
| poly3 | 4 | 89.3 [88.2, 90.2] | 88.8 [88.1, 89.7] | 88.2 [87.4, 89.2] | 84.4 [76.4, 90.4] | 2.974 | 0.369 |
| poly4 | 5 | 85.6 [82.4, 88.3] | 84.6 [80.5, 87.5] | 84.6 [80.5, 87.5] | 76.1 [67.8, 83.1] | 16.339 | 0.675 |
| rff6 | 7 | 84.4 [81.5, 87.7] | 84.1 [81.3, 87.7] | 84.1 [81.3, 87.7] | 64.4 [51.4, 80.0] | 39.044 | 76.239 |

## NL3 (3 seeds), reuse share 63.1; CV choice per seed: ['poly3', 'poly2', 'poly2']

| basis | q | pi_lsym | pi_centre | zc | hh_single | median skew width / tr M | lsym risk true vs identified (rel. diff) |
|---|---|---|---|---|---|---|---|
| lin | 2 | 92.7 [92.5, 92.9] | 90.4 [90.2, 90.7] | 91.4 [90.9, 91.6] | 89.7 [88.7, 91.0] | 0.228 | 0.212 |
| poly2 | 3 | 84.7 [82.1, 87.3] | 84.5 [81.9, 86.9] | 84.8 [82.0, 87.3] | 78.6 [72.7, 84.4] | 0.822 | 0.451 |
| poly3 | 4 | 87.0 [84.9, 89.7] | 86.7 [84.8, 89.6] | 86.7 [84.7, 89.6] | 81.2 [78.7, 83.6] | 3.695 | 0.231 |
| poly4 | 5 | 79.5 [74.4, 87.3] | 79.2 [73.4, 87.5] | 79.1 [73.3, 87.5] | 64.0 [58.9, 72.3] | 15.922 | 0.197 |
| rff6 | 7 | 67.0 [50.2, 75.8] | 67.0 [50.5, 78.1] | 67.2 [50.5, 78.2] | -526.3 [-1645.2, 41.2] | 21.210 | 131.736 |

## NL3b (3 seeds), reuse share 56.2; CV choice per seed: ['lin2', 'lin2', 'lin2']

| basis | q | pi_lsym | pi_centre | zc | hh_single | median skew width / tr M | lsym risk true vs identified (rel. diff) |
|---|---|---|---|---|---|---|---|
| lin2 | 3 | 96.8 [96.5, 97.1] | 96.8 [96.5, 97.1] | 87.7 [87.1, 88.2] | 97.1 [95.5, 98.3] | 0.426 | 0.038 |

**Verdicts**

- N1 as registered (NL3, poly2; A1 fails): rel. id. error 0.451, lsym 84.7 vs zc 84.8, hh 78.6
- N1 amended (NL3b, A1 holds): rel. id. error 0.038, lsym 96.8, zc 87.7, hh 97.1 -> FAIL
- N2 NL1: CV-selected (lin/rff6: ['rff6', 'rff6', 'rff6']) lsym 19.1, lin -0.6, reuse -10.6; hh on rff6 51.2
- N2 NL2: CV-selected (lin/rff6: ['rff6', 'rff6', 'rff6']) lsym 84.4, lin 85.2, reuse 79.2; hh on rff6 64.4
- N2 verdict: PASS
