# Novelty check: "is there an individual effect to predict?" before building a digital twin

Checked 2026-12-24. Searches: `litreview/search5.py` (OpenAlex 16 queries, Europe PMC 6) plus targeted web, citation and
full-text checks. arXiv 10 queries
(72 hits, titles and abstracts).
Abstract-level reading unless marked (full text).

## Verdict: not new enough as a methods or framework paper

| Planned contribution | Status | Closest work |
|---|---|---|
| Show that an individual effect exists before personalising | **Taken** | Gewandter 2019 (10.1002/cpt.1372): repeated crossover trials, "overlooked but important step toward precision medicine"; Senn 2011 (10.1177/0962280210379174), 2016 (10.1002/sim.6739); Plöderl 2019 (10.1136/bmjopen-2019-034816), "necessary prerequisite"; 10.1007/s00592-024-02425-8 for diabetes |
| How much personalising could gain | **Taken** | Sundström 2023 (10.1001/jama.2023.3322): repeated crossover, 280 people, extra blood-pressure lowering from personalising; 10.1093/aje/kwae040: bounds from trial summary statistics |
| Test whether personalising beats one treatment for all | **Taken** | arXiv 2607.08951: hypothesis test of a personalised policy against the best single intervention; arXiv 2612.37766: 21 ICU analyses, no demonstrated benefit of personalising, detectable effect reported |
| Compare a diabetes twin with the average patient | **Taken in simulation** | arXiv 2610.30577: 30 virtual patients, 21 treatments; the average patient ranked treatments second best of six methods. No real patients |
| Valid intervals when the individual-effect variance is near 0 | **Mostly taken** | arXiv 2404.15060 and 2610.04181 (searched in full text): near-nominal coverage at the boundary, random slopes included, R package. Ratios: arXiv 2509.00255 gives finite-sample valid intervals for one variance component over the total |
| Variance of the individual effect = the most any twin can gain over the average patient (squared error) | Not found stated for twins | One-line consequence of the definition; too small alone |
| Applying the check to digital twins | Not found | A change of audience, not of method |
| Person-level analysis of night-randomised insulin suspension (PSO3 + PSO4) | **Not found** among papers citing either trial (171 and 152, title/abstract filter) | Calhoun 2016 (10.1177/1932296816645119) tested baseline subgroups only |

## What remains: an applied diabetes result

A 2025 meta-regression (10.1111/dom.70066, full text) states of repeated crossover and n-of-1 trials: "we are not aware
of even a single trial in diabetology". That is too strong: small ones exist, for dapagliflozin and albuminuria
(20 people, 10.1001/jamanetworkopen.2025.1689) and for closed loop in unstable type 1 diabetes (7 randomised,
10.1111/dom.14214). PSO3 + PSO4 (126 people, 5298 nights) is much larger than both. A third night-randomised trial exists
(30 people, 10.2337/dc16-1794); its data were not found in the JAEB list.

## Weakness of that result

The null is not tight. Upper 95% limits, turned into the SD of the true individual effect:

| Outcome | mean effect | point estimate of SD | upper limit of SD |
|---|---|---|---|
| log % below 70 | -0.38 | 0.13 | 0.29 |
| mean glucose, mg/dL | +6.4 | 4.1 | 8.0 |

So differences between people as large as the average effect itself are not excluded for mean glucose. The result reads
"not detected", not "absent".

## Limits of this check

Kuss et al. (10.1007/s00125-022-05752-z) could not be opened. Semantic Scholar was not used. "Not found" means within
these searches only.

## Possible next question (not yet checked for novelty)

Can a twin predict which *night* benefits, rather than which *person*? PSO3 + PSO4 randomise 5298 nights, so predicted
ON-minus-OFF differences can be scored in real people without repeating a night: group nights by predicted effect and compare the
randomised arms within groups. Nights differ in bedtime glucose, insulin on board and carbohydrate, so more variation is
plausible, but this is untested. The comparator would be a simple rule based on bedtime glucose.
This is a different question from the one stopped in `DATA_CHECK.md`; it needs its own novelty check and fixed plan.

## Step 1 for the night-level question: largely answered already, with a null

Calhoun 2016 (doi:10.1177/1932296816645119, full text) analysed exactly PSO3 + PSO4 (reported as 5028 randomised nights,
127 patients) and tested treatment-by-factor interactions in a repeated-measures model with random subject effects, for
the night-level factors a bedtime twin would use: bedtime glucose, bedtime snack, insulin on board at activation, CGM rate
of change before activation, daytime exercise intensity, daytime hypoglycaemia, day of week and time activated. Result:
"There was not strong evidence in any subgroup that the PLGS system was more or less effective in preventing
hypoglycemia (all interaction P values > .01)."

What they did not do, and what is left:
- Each factor was tested on its own, linearly for continuous ones. They note: "Three-way interactions were not assessed,
  so it is possible that a combination of 2 factors could influence". A combined predictor is untested.
- No power statement for the interaction tests, so this is "not detected", not "absent".
- Their outcome is whether a night had any value below 70; the twin question is about how much.

So the remaining room is narrow: a combined, cross-fitted night-level effect model against a bedtime-glucose rule. That is
the point of `pilot/PSO_NIGHTS_PLAN.md`, and the prior is unfavourable.

Note: this analysis counts 5298 valid nights against their 5028, because the valid-night flags in the two public files
differ from the >= 4 h CGM rule used in the paper.
