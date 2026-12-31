# Log of directions screened

Short record of what was tried after the main study, and why each line was stopped. Newest first.
All entries are small screens, not paper evidence. "Read" means no experiment was run.

| Date | Direction | How screened | Outcome | Files |
|---|---|---|---|---|
| 2026-12-31 | Phantom outcomes: continuous models of jumps mislead planners (theory) | one-dimensional check, reading, physics test (3 scenes, 63 runs) | dropped: harm 4.3% and 2.7% in two of three scenes (limit 5%), 32% in the third | `phantom/` |
| 2026-12-31 | Theory of how much to search on a wrong model | read | dropped: tight bounds already in arXiv 2611.09670 | - |
| 2026-12-31 | Scenes near a boundary that flip the outcome | toy video models, frozen thresholds | dropped: longer ordinary training reaches 88 to 98 percent of pairs (ceiling 98.5); matched-pair loss is 9 to 15 points worse in the flow model | `flip_kill/` |
| 2026-12-30 | Reading round with three criteria (below) | 18 papers read, relevant pages and appendices | none passes all three | this file |
| 2026-12-30 | One-event counterfactuals under contact | MuJoCo headroom test, true simulator given | dropped: headroom over the matched-input baseline 3 / 75 / 14 percent, rule asked for 30 percent in two of three | `screens/contact_counterfactual/` |
| 2026-12-30 | Detecting unrecorded external forces | read | dropped: an observer built on the nominal robot model already detects all cases (arXiv 2612.38820, Table 14) | - |
| 2026-12-30 | Action consequences from expert-only data (Meta-World push) | state model + CEM, dev goals, one seed | dropped: expert data plus 20 noisy episodes, simply mixed, gives 77 percent on shifted goals; hand calibration 84.5; expert only 45.5 | `screens/push_expert/` |
| earlier | Joint training of a latent model on market data | GPU kill test | dropped, effect about 9 percent | `fin_jepa/` |
| earlier | Gaps in latent planners (P1 to P5) | kill tests | dropped | `jepa_gaps/` |

## Notes on the push screen
The first development run was invalid (the stored previous state was used as a difference by the planner). It
was fixed, a regression test was added (`test_push.py`) and everything was rerun; only the rerun is kept.
`decide.py` was written for the final evaluation and never run, because the direction was dropped on
development goals.

## Reading round, 2026-12-30
Criteria, each needing numbers in the paper: (1) the authors tried simple fixes and still lose badly;
(2) something with the same information does much better; (3) a little extra data does not solve it.

| Paper (arXiv) | Why it does not pass |
|---|---|
| 2611.19822 Flip Test | 1 and 2 largely met (best video model 18.3 percent of pairs, measuring agent above 93 percent on real pairs); 3 untested. Led to `flip_kill/` |
| 2610.18637 Grid or Nodes | large gap (13 vs 94 percent) but the reference tracker gets oracle positions; estimated velocities already proposed in 2610.28771 |
| 2612.32755 How World Models Misjudge Actions | training fixes fail, but three training-free planner changes work; little room left |
| 2611.25415 Stuck in Place | red block case resists every fix tried; more colours in training untested and likely enough |
| 2612.07580 Detection Is Free | 100 target episodes raise success from 2 to 57 percent |
| 2611.25347 Search or Scoring? | averaging nearby demonstrations beats the model |
| 2611.38748 Nothing to Disagree About | one-step residual already reacts; authors expect varied friction data to fix it |
| 2610.05550 When Low Prediction Error Misleads | the better scorer uses the true future |
| 2611.34830 Not All World Models Can Doubt | simple change of where uncertainty is read works |
| 2612.24269 Dream Exploitation | small real-environment budget recommended by the authors |
| 2611.35226 Counterfactual Debugging | no evidence on fixes, heavy GPU use |
| Forecast-error model selection for flight | forecast error on suitable flights already selects well |
| 2601.01075 FloWM, 2612.07622 Flow-SSM, 2610.28771 MELSTM, 2612.31529 StateFlow, 2612.26477 In-JEPA, 2612.36031 GP-JEPA | read as prior work; no unsolved gap with evidence that it can be closed on our budget |
