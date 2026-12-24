# Power simulation for G1: design fixed before running

## Question
With 40 to 113 people, can the data tell a good digital twin from the "average patient" on the individual part of a treatment effect? And can they say which fraction of the attainable individual effect the twin captures?

## Data model
Person i, treatment k = 1..K, replicate r = 1..R:

    y_ikr = level_i + mean_k + b_ik + e_ikr

- level_i ~ N(0, SD 51.3); mean_k arbitrary fixed values
- b_ik ~ N(0, sb^2): stable person-by-treatment part
- e_ikr ~ N(0, 1) in units of the residual SD (level SD is scaled by 51.3/27.3)
- rho = sb^2 / (sb^2 + 1): reliability of a single-occasion individual contrast. The CGMacros pilot gave 0.19.

Twin prediction (individual part): p_ik = s * q * (q * b_ik + sqrt(1 - q^2) * sb * z_ik), z ~ N(0,1) independent.
- q = correlation between the twin's individual part and the true one. q = 0 with nonzero spread needs a separate rule: p_ik = 0.5 * sb * z_ik (for rho = 0 use 0.5 * z_ik).
- s = 1: optimally scaled. s = 2.5: overconfident twin.

## Analysis (uses only y and p)
1. Average replicates; double-centre (remove person means and treatment means) both y and p, giving I and P. The average patient is P = 0 by construction.
2. **Signal test:** T = sum(P * I). Null distribution: twins shuffled between people, 499 permutations, one-sided 5%.
3. **Gain over the average patient:** g_i = sum_k [I_ik^2 - (I_ik - P_ik)^2]. The twin is "better" if the one-sided 95% t lower bound of mean(g_i) is above 0.
4. **Fraction captured** (only R >= 2): a = cov(P, I) / (sd(P) * sb_hat), with sb_hat^2 the mean cross-product of double-centred replicates (all replicate pairs) on the same scale as cov and sd (sums over all cells, same divisor). 95% percentile interval from 400 person bootstraps, recentring in each. If sb_hat^2 <= 0 set a to sign(cov); clip a to [-1, 1]. Target: q.

## Designs
| Name | n | K | R |
|---|---|---|---|
| CGMacros-like | 41 | 4 | 2 |
| AIDE-like | 80 | 3 | 1 |
| FLAIR-like | 113 | 2 | 1 |
| Small replicate crossover | 40 | 2 | 2 |
| Larger replicate crossover | 110 | 2 | 2 |

rho in {0, 0.05, 0.1, 0.19, 0.3, 0.5, 0.7}; q in {0, 0.5, 0.8, 1}; s in {1, 2.5}. At rho = 0 only q = 0. 1,000 data sets per cell (Monte Carlo SE at most 0.016).

## Stress tests (q = 0, so every "detection" is false)
- **Shared noise:** the twin is calibrated on the outcome it is later scored on: p_i1 gets + 0.5 * e_i11.
- **Heavy tails:** e ~ t with 3 df, scaled to variance 1.

## Decision rules
- **Valid:** false detection rate of tests 2 and 3 at most 0.07 when q = 0 without shared noise.
- **Main question passes for a design** if a good, well-scaled twin (q = 0.8, s = 1) is detected by BOTH tests 2 and 3 with power at least 0.80 at rho = 0.19. Otherwise report the smallest rho on the grid that reaches 0.80.
- **Fraction captured is usable for a design** if, at rho = 0.19 and q = 0.8, at most 20% of intervals contain both 0 and 1, and coverage of q is at least 0.90.
- **G1 dies on power** if no design passes the main question at any rho <= 0.5.

rho for 12-week treatment periods (AIDE, FLAIR) is unknown, so those rows are conditional statements, not forecasts.
