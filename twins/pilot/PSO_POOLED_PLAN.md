# PSO3 + PSO4: individual effect of nightly suspension (fixed before running)

Seen before writing this: PSO3 results (`pso3_effect.txt`); PSO4 file structure, night counts, coverage and published
group results. No PSO4 effect has been computed.

Same outcomes, bedtime-glucose adjustment (slope per trial) and estimators as `PSO3_PLAN.md`, with these changes.

- PSO4 nights: randomised phase, ValidNight = True. People with fewer than 10 valid nights in either arm are left out
  (one person, also excluded in the published analysis).
- Each trial has its own mean effect. tau2 = sum of (d_i - trial mean)^2 / (N - 2) - mean(v_i).
- Two confirmatory tests, Holm-corrected at 5%:
  - H1: log % below 70 in PSO3 + PSO4 pooled (the original primary outcome).
  - H2: mean glucose in PSO4 alone. It is a replication: this outcome was picked out by PSO3, so PSO3 cannot confirm it.
- Everything else is descriptive.
- Sensitivity: null data built by resampling nights within person and arm (keeps the different ON and OFF spread).
- Power of the pooled test at rho 0.01, 0.02 and 0.03 per night is simulated, to show what a null result can rule out.

Decision: if H1 and H2 both fail, no digital twin is built on this problem. If one passes, the next step is to ask
whether simple baseline variables already explain the individual effect, before any twin is fitted.
