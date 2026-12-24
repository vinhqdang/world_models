# PSO3: does the effect of nightly suspension differ between people? (fixed before running)

Data: JAEB PSO3 public files (not stored here). Randomised phase, nights with StatsValidNight = True.
Seen before writing this: file structure, night counts, data coverage, published group results. No per-person effects.
No twin is fitted or scored here.

- Unit: night. Glucose: `SessionGlucose.txt` within the session, values > 0.
- Outcomes: (primary) log(% of night below 70 mg/dL + 0.5); (secondary) mean glucose; log(% above 180 + 0.5).
- Remove a pooled within-person linear effect of bedtime glucose, estimated on both arms together.
- Person effect d_i = mean(ON) - mean(OFF); its error variance v_i = s2_on/n_on + s2_off/n_off.
- Between-person variance tau2 = var(d_i) - mean(v_i), not truncated in intervals.
- Reliability of a person's effect = tau2 / var(d_i). rho per night = tau2 / (tau2 + 2 * mean nightly variance).
- Test of "same effect for everyone": subtract the mean effect from ON nights, shuffle ON/OFF within person
  (5000 times), compare tau2, one-sided 5%.
- Intervals: bootstrap over people (4000).
- Reading: primary p <= 0.05 supports an individual effect; otherwise PSO3 alone does not show one and the case
  rests on PSO3 + PSO4 together. Secondary outcomes are descriptive.
