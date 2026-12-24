# Can the AIDE T1D and FLAIR public files support a digital twin?

Checked 2026-12-24 on the JAEB public releases (archives test clean). The data are not stored in this repository.

## Answer: no, not a mechanistic twin

| Needed | AIDE T1D | FLAIR |
|---|---|---|
| CGM, every 5 min | yes | yes |
| Randomised periods per person | 3 (HCL, PLGS, SAP), 82 people randomised | 2, 113 people randomised |
| Insulin over time (basal, bolus) | **absent** (only visit-form daily totals) | **absent** (daily total and % by type only) |
| Meals / carbohydrate | **absent** | **absent** |

Every table header and both data glossaries were searched for insulin, bolus, basal, carbohydrate and meal fields.
A model of glucose response to insulin and meals cannot be identified from these files.
They can still test CGM-only predictors and show whether an individual effect exists.

## Is there an individual effect to predict? (AIDE, exploratory)

`pilot/aide_reliability.py`, output in `pilot/aide_reliability.txt`. In the extension, people who used HCL again
give a second HCL period, so noise between periods can be estimated (n = 65).

| Effect HCL - SAP | rho (repeat-based) | 95% bootstrap interval |
|---|---|---|
| log time below 70 mg/dL | 0.56 | 0.31 to 0.73 |
| time below 70 mg/dL (raw) | 0.76 | 0.54 to 0.87 |
| mean glucose | 0.38 | -0.02 to 0.65 |
| time in range | 0.30 | -0.13 to 0.62 |
| glucose SD | 0.19 | -0.41 to 0.55 |

- Use the log row: raw time below 70 is noisier under SAP, which breaks the equal-noise assumption and inflates rho.
- For HCL - PLGS every repeat-based interval includes 0.
- The HCL repeat was chosen, not randomised, and came later. Several outcomes were examined, with no multiplicity
  correction. A person with more hypoglycaemia at baseline has more to lose, so part of this effect may be
  predictable from baseline alone; that must be a comparator for any twin.

## Better candidates: PSO3 and PSO4 (JAEB datasets 577 and 578)

Predictive low-glucose suspend was switched on or off **at random each night**, about 42 nights per person, with the
participant blinded (PSO3: 45 people aged 15-45, doi:10.2337/dc13-2159; PSO4: 82 children aged 4-14,
doi:10.2337/dc14-3053). This repeats both treatments about 21 times in each person, which was the missing design.
A run-in period exists for calibration, and overnight carbohydrate was recorded.

PSO3 has now been checked (next section). PSO4 is covered at the end.

Power (`power/nightly.py`, 1000 simulated data sets per cell; rho is for a single night and is unknown):

| People | rho per night | twin correlation | beats the average patient |
|---|---|---|---|
| 45 | 0.02 | 0.8 | 0.45 |
| 45 | 0.05 | 0.8 | 0.72 |
| 126 | 0.01 | 0.8 | 0.62 |
| 126 | 0.02 | 0.8 | 0.87 |
| 126 | 0.05 | 0.5 | 0.67 |

The two trials have 127 people together (126 simulated); both are needed. Limits: suspension only stops basal insulin, so the effect is confined to nights with
predicted lows; the published subgroup analysis found no effect modifiers (doi:10.1177/1932296816645119), so the
individual effect may be small.

## PSO3 opened: the data can support a twin

- 45 people, 942 valid ON nights and 970 valid OFF nights, equal to the published counts; 15-26 nights per arm per person.
- Pump file: basal rate, temporary basal, boluses, suspensions, and carbohydrate entered in the bolus calculator.
- Before randomisation: median 24 days per person (range 11-41) with CGM, basal and bolus on the same day, for calibration.
- The algorithm also ran passively on OFF nights, so its would-be suspensions are logged there.
- Weak points: 6 of 45 people have carbohydrate entries on fewer than 10 of those days; about 5 system run-in nights per person had suspension on.

## Does the PSO3 effect differ between people?

Plan fixed first (`pilot/PSO3_PLAN.md`); code `pilot/pso3_effect.py`; output `pilot/pso3_effect.txt`.

| Outcome | mean effect (SE) | p, same effect for all | rho per night (95% interval) |
|---|---|---|---|
| log % below 70 (primary) | -0.54 (0.08) | 0.21 | 0.008 (-0.015 to 0.033) |
| mean glucose, mg/dL | +6.8 (2.1) | 0.028 | 0.022 (-0.003 to 0.048) |
| log % above 180 | +0.11 (0.09) | 0.19 | 0.009 (-0.012 to 0.031) |

The primary test does not show an individual effect. Mean glucose is a secondary outcome, uncorrected for three tests.
By the plan's rule, PSO3 alone does not support the project and the case rests on PSO3 + PSO4. At rho 0.01-0.02 and a
twin correlation of 0.8, simulated power with both trials is 0.62-0.87.

## PSO3 + PSO4 pooled: decision

Plan fixed first (`pilot/PSO_POOLED_PLAN.md`); code `pilot/pso_pooled.py`; output `pilot/pso_pooled.txt`.
PSO4 also has basal, bolus and carbohydrate records (median 22 pre-randomisation days per person with CGM, basal and bolus).
It has 1878 valid nights for ages 11-14, against 1896 published; the 18-night gap is unexplained.

| Confirmatory test | people | mean effect (SE) | p, same effect for all | rho per night (95% interval) |
|---|---|---|---|---|
| H1: log % below 70, both trials | 126 | -0.38 (0.05) | 0.29 | 0.003 (-0.011 to 0.017) |
| H2: mean glucose, PSO4 alone | 81 | +6.2 (1.5) mg/dL | 0.62 | -0.003 (-0.019 to 0.014) |

**Both fail, so by the fixed rule no digital twin is built on this problem.** The PSO3 signal in mean glucose did not
replicate. The treatment works on average; a difference between people was not detected.

What this does and does not show: the pooled test had simulated power 0.88 at rho 0.02 per night but only 0.48 at 0.01,
so an individual effect is not excluded. In effect units the limits are wide (SD up to 0.29 against a mean of -0.38;
see `NOVELTY.md`). It concerns overnight suspension over 42 nights, not other treatments.

## Night-level test (PSO3 + PSO4, plan fixed in `pilot/PSO_NIGHTS_PLAN.md`)

126 people, 5298 randomised nights. Mean effect on time below 70: -4.66 percentage points (SE 0.47).

Pre-specified gate: the full bedtime model beats a bedtime-glucose rule at predicting the night's own effect.

| test | gain | one-sided p |
|---|---|---|
| **B (primary gate)**: full vs bedtime glucose | +4.29 (SE 1.90) | **0.013 PASS** |
| A: full vs constant effect | +4.82 (SE 2.28) | 0.018 |
| same, by gradient boosting | +7.04 (SE 3.61) | 0.027 |
| bedtime glucose vs constant | +0.53 (SE 0.76) | 0.243 |
| mean glucose (secondary), B | -0.49 (SE 1.54) | 0.624 |

The checks that make this readable: on shuffled labels the gate passed 1 time in 40; with an effect planted at an SD
of 2.5 percentage points it passed 53% of the time, at 4.1 points 99.5%, but at 1.7 points only 12%.

### The gate passed, but a night-level contribution is not established

An exploratory follow-up (`pilot/pso_nights_followup.py`, written after seeing the result, not pre-specified) rebuilt the
effect model from predictors that cannot vary between a person's nights: trial, and the person's hypoglycaemia and
glucose variability before randomisation.

| test | gain | one-sided p |
|---|---|---|
| full vs person-only | +0.71 (SE 2.11) | 0.369 |
| person-only vs constant | +4.11 (SE 2.73) | 0.068 |

Within-person variation is 56% of the variance of the full model's predicted effect, but the full model does not beat the
person-only one. This is a failure to detect a night-level contribution, not proof that there is none: the comparison is
post hoc and its standard error is large. The person-only model does not beat a constant effect at 0.05 either, and the
direction of its predictors was not examined.

Status: the line was closed on 2026-12-24 by author decision, because prior work covers most of the question (Calhoun 2016)
and the night-level part is not established. The pre-specified gate itself passed.

Correction to earlier work here: the raw CGM files record mmol/L for 37 of the 126 people (a `Units` column), which an
earlier draft of this code read as mg/dL. Outcomes come from `SessionGlucose`, which is mg/dL throughout, so no earlier
result in this file changes.
