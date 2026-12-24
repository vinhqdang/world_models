# Headroom test on real data (fixed before computing any result)

Question: on real data with the truth available, (H) can a rule that uses action-dependent second moments beat simple shrinkage, and
(S) does the part that factual data cannot identify matter? The paper needs both. This is a ceiling test: every rule gets its
covariances from complete paired training data, so a failure here cannot be repaired by better estimation.

## Data (three; all are reported whatever the result)
Seen before writing this: file formats, column names, counts of units. No covariance, loss or share for these questions.
- D1 maize, Genomes to Fields 2014-2021 trait file. Unit = hybrid, action = environment (Env). The submitted paper used the
  same file with the roles reversed, so the file is not untouched. Outcomes: yield, grain moisture, plant height (d = 3), hybrid-by-environment
  means, minus the environment mean. Feature phi = (1, x), x = standardised environment mean yield. Keep environments with at least 50
  hybrids and hybrids with at least 4 kept environments, all three outcomes present.
- D2 gait, Fukuchi 2018 (doi:10.6084/m9.figshare.5722711). Unit = person, action = treadmill trial 1-8, x = standardised treadmill
  speed. Outcomes (d = 4), right side: range over the cycle of hip, knee and ankle flexion angle (AngleZ), and maximum ankle power.
  Phi = (1, x). People with at least 6 usable trials.
- D3 gait, Le Goff 2025 (doi:10.17632/3dmymnb65h.1), six speeds, same outcomes and rules where the files give them; otherwise the
  deviation is recorded before any loss is computed.
Outcomes are scaled to unit SD of the training residuals. Action means are estimated on training units only.

## Fit on training units
Residual r(a). For ordered pairs a != a' of the same unit, E[r(a') r(a)^T] = V Gamma U^T, so least squares of the cross products on
phi_j(a') phi_k(a) gives all blocks of Gamma, including the skew parts; symmetrise as a whole (Gamma = Gamma^T) and project to
the PSD cone. N = average of r(a) r(a)^T - U Gamma U^T, projected to the PSD cone. Each unit has equal total weight.
Rules L(a', a), used as r(a') ~ L r(a):
- blind 0; reuse I;
- B1 scalar shrinkage, one factor; B2 matrix shrinkage, one matrix for all pairs, C (mean M)^-1 with C the symmetrised mean cross product;
- B3 univariate random regression: the model with phi, separately for each outcome;
- ZS: the full model with every block of Gamma replaced by its symmetric part, then PSD projection; K M^-1. This is what factual data and
  known noise can give at best without choosing a skew part;
- LSYM: the symmetric solution of L M + M L = 2 K_s from the same symmetric parts;
- OR: the full model with the skew part, K M^-1.

## Evaluation
Five repetitions of five-fold cross-validation over units. Loss = squared error over all ordered pairs a != a' of a test unit, averaged
within unit, then over units. Share = 100 (blind loss - loss) / blind loss. (Truth noise is in both terms, so shares are conservative.)
- Gate H: ZS minus the best of B1, B2, B3 (best by mean share) is at least 3 points and positive in at least 20 of 25 folds.
- Gate S: OR minus ZS is at least 1 point and positive in at least 20 of 25 folds.
Folds over repetitions are dependent; the count is a stability criterion, not a test.

## Decision
- Continue to a real-data paper only if H and S both hold on D1, or on both D2 and D3.
- H without S: action-dependent covariances help, but a classical zero-skew completion already gets the gain; no practical case for this paper.
- H fails: no practical case.
Secondary, reported and not used for the decision: phi = (1, x, x^2) on all data sets.

## Order of work
The code is developed on synthetic data with a planted skew part (both gates must pass) and without one (gate S must fail), reviewed,
committed, and only then run on real data.

## Clarifications made after format checks and before any real covariance, loss or share
- D1: grain moisture of 0 or less is physically impossible and is treated as missing. No other value is removed.
- D2: the public file now holds 51 people; everyone with at least 6 usable trials is kept (51).
- D3: the files hold the four planned outcomes, so there is no deviation. At least 5 of 6 speeds are required (43 of 44 people).
- D1: the environment mean is the mean over training hybrids, to avoid leakage.
- D2: four isolated drops in peak ankle power look like measurement faults. The primary run keeps them. A sensitivity run
  (`--drop-power`) removes a trial whose peak power is below 0.6 times the smaller of its two neighbouring trials.
- Power of the gates on synthetic data (independent review): false passes of gate S are at most 1.5% on every shape. At the gait sizes, a true
  gap of about 1.2 points passes gate S about 10% of the time and one of about 4.5 points about 60%. A failure on D2 or D3 is
  therefore weak evidence. D1 carries the decision: at zero skew S passed 0 of 40 runs, at a gap of 0.8 points 5 of 20.
