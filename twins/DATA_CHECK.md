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

Not yet known: whether the public files contain pump insulin records; how much run-in data they hold.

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
