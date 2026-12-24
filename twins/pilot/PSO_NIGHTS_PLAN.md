# PSO3 + PSO4: does the effect of suspension differ between nights in a predictable way? (fixed before running)

Question: is there anything about a night, known at bedtime, that a twin could use to predict the ON - OFF effect better
than a simple rule based on bedtime glucose?

Seen before writing this: group effects, person-level results, coverage of bedtime fields. No effect by any night-level
variable has been computed. Prior evidence is unfavourable: Calhoun 2016 (doi:10.1177/1932296816645119, abstract) reports
no difference in efficacy by bedtime glucose, insulin on board, glucose rate of change, exercise or snack, one factor at a time,
on the same trials.

## Data
Same nights and people as `pso_pooled.py` (126 people, 5298 nights). A = 1 for ON, 0 for OFF; P(A = 1) = 0.5 by design.
- Primary outcome: % of the night below 70 mg/dL (raw percentage points). Secondary: mean glucose.
- Predictors use only records strictly before session start (SysStartDt), except the bedtime form filled in at start:
  bedtime meter glucose; last CGM value; CGM slope over the last 30 min; CGM mean and SD over the last 3 h; % below 70 over the last
  24 h; bolus insulin on board (linear decay over 4 h) / mean daily insulin; carbohydrate entered in the last 4 h; current basal
  rate / mean daily insulin; hour of start; exercise today (0 none, 1 low, 2 medium, 3 high); snack (0/1); basal change (0/1);
  trial; and, from before the first randomised night, the person's % below 70 and CGM SD.
  Mean daily insulin is taken from before the first randomised night. Missing values: median plus a missing indicator.

## Method
1. m(x): cross-fitted prediction of the outcome from the predictors, ignoring A (gradient boosting).
2. psi = (Y - m(x)) * (A - 0.5) / 0.25, whose expected value given x is the night's effect.
3. Effect models, cross-fitted: CONSTANT (mean psi); BEDTIME (ridge on a cubic spline of bedtime glucose);
   FULL (ridge on that spline + all predictors + squares of the continuous ones). Penalty chosen inside the training folds.
   Sensitivity: FULL by gradient boosting.
4. 10 folds by person, never splitting a person; 20 random fold assignments, predictions averaged.
5. Gain of model a over b per night = (psi - tau_b)^2 - (psi - tau_a)^2, averaged within person, one-sided t test over people.

## Tests and decision
- A: FULL better than CONSTANT (does the effect vary predictably?).
- B: FULL better than BEDTIME (is there anything beyond a simple rule?). **Primary gate**: p <= 0.05 on the primary outcome.
- If B fails, no twin is fitted to these data. BEDTIME against CONSTANT and mean glucose are descriptive.
- Sensitivity of B: planted effects. Keep the data, shuffle A within person, add an effect that depends on
  insulin on board and CGM slope with SD 1, 2, 3 and 5 percentage points; report how often B passes (also at SD 0).
- Code is developed and reviewed on shuffled A only; the real A is used once, after review.
