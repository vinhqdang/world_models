# Log of directions screened

Short record of what was tried after the main study, and why each line was stopped. Newest first.
All entries are small screens, not paper evidence. "Read" means no experiment was run.

| Date | Direction | How screened | Outcome | Files |
|---|---|---|---|---|
| 2027-01-02 | Same comparison, the rival given the commands too | 300 more fresh cube scenes, 5 arms, rules frozen first | commanded + 4 slow 52.3 at the last step, commanded + 2 or 4 predictable 27.7 and 27.3, commanded only 17.3; margin 24.7 [17.7, 31.7] passes, so the gain is not only the use of commands; cube only | `show/cube/RESULT5.md` |
| 2027-01-02 | Tasks from pairs, closed loop against the predictable subspace (2610.26979) | 300 fresh cube scenes, 5 arms, rules frozen first | ours 52.7 at the last step, rival 16.3, nearest change 36.7; both margins pass; without commands no better than the rival (14.3, rule failed), so the gain may come from reading the commands | `show/cube/RESULT4.md` |
| 2027-01-02 | Novelty of "what does the foreign pool lack?" | 5 searches, 9 papers read by targeted questions; small test of centring on matched day clips | not new as problem or method (2612.46109, 2605.05567, 2512.01152, 2611.16257); only the driving-video application is left; matched centring lowers wrong refusals 43 to 29, misses the bar of 20 | `ot_select/NOVELTY.md` |
| 2027-01-02 | Partial transport when the foreign pool lacks the situation | rules written first, 200 draws, 12 settings | refusal works only after removing each source mean (night refused 78, day 10); partial transport equals "in turn, refuse beyond a distance" everywhere (-0.6 to 0.8 points) | `ot_select/RESULT.md` |
| 2027-01-02 | Student proposal: optimal transport to choose foreign traffic clips for a Vietnamese target | 170 Vietnamese clips, 288 Nexar events, frozen V-JEPA 2 and optical flow, screen only | encoder separates sources (AUC 0.965) but still finds night clips; flow lowers it; transport keeps the mix of the target (56 for 50) but so does each target taking its nearest in turn (52); manoeuvres untested, no labels | `ot_select/RESULT.md` |
| 2027-01-01 | Two-room world, second environment, closed loop | frozen LeWM two-room model, 200 fresh scenes, 11 arms, rules frozen first | own validity rule missed (goal image reached in 70, bar 75), so not a valid repeat; as measured: method 65.5 at the last step, nearest change 52.0 (13.5 [5.5, 21.5]), full latent 28.5; the choice of coordinates makes no difference here | `show/two/RESULT.md` |
| 2027-01-01 | Tasks from before and after pairs on the released cube model | frozen LeWM latent, ideal search, 5 start-dependent tasks, bar written first | bar not met: 41.8 with 10 pairs, needed 46.0 (60 percent of the real rule); 35.6 points above goal image, goal set and mean change. Strong on tasks about the cube alone (91 to 100 with 20 pairs), fails when the task refers to the arm | `show/cube/` |
| 2027-01-01 | Cube, second fresh set with coordinates chosen by rule | 200 more scenes, 7 arms, rules frozen first | ablations hold (both kinds of directions needed, full latent fails); main margin at the last step did not repeat: 39.5 against 34.5 for nearest change, 5.0 [-3, 13]; at any step 73.5 against 60.5 | `show/cube/RESULT3.md` |
| 2027-01-01 | Theory: how many pairs a start-dependent task needs | exact risks, lower bound with fewer pairs than coordinates, crossover; proofs checked and corrected; predictions from development scenes tested on fresh scenes | first test held but was too easy (a formula without n passes two of three bars). Harder test over 3 to 35 coordinates and 6 to 40 pairs holds: median log ratio 0.226, best simple guess 0.454, correlation 0.97 | `show/theory/THEORY.md` |
| 2027-01-01 | Cube reopened, narrower: object tasks from 20 pairs, closed loop | frozen LeWM, coordinates from commands and slowness in video, 200 fresh scenes, plan frozen and reviewed first | all four rules hold: 51.0 percent at the last step, true goal picture 57.0, nearest change 32.0, one goal image 2.5; novelty rests on tasks from pairs, not on the coordinates | `show/cube/RESULT2.md`; next: theory of the number of pairs, second world |
| 2027-01-01 | Learning from a failed attempt with a frozen latent model | search only | dropped: crowded (2606.32026, 2610.00722, 2612.08301, 2612.05284) | - |
| 2027-01-01 | Saying which region of the goal image matters | search, existing numbers | dropped: 2612.01651 plans with masks; a raw goal image already ignores the agent on Push-T (100 percent) | - |
| 2027-01-01 | Same, Push-T model trained with a small latent | 64 x 64 images, latent 8, 16, 32, one seed | closed: 7.1 with 10 pairs against a bar of 30 written beforehand. The models drop the agent and keep only the still block | `show/pusht/` |
| 2027-01-01 | Tasks from before and after pairs on the released Push-T model | frozen LeWM latent, ideal search, 5 start-dependent tasks, 10 to 40 pairs | stopped: 28.2 with 10 pairs against a bar of 30 written beforehand. The latent spreads 5 degrees of freedom over about 80 directions; slow linear directions help without labels but not enough | `show/pusht/` |
| 2027-01-01 | Tasks given by a few before and after image pairs, version 1 (choice among forms of relations) | 3 blobs from images, closed-loop planning, two development seeds, independent review | version 1 dropped: a properly tuned ridge with residual precision is better (94 to 96 against 87 to 90). The capability itself holds and goes on to a released model | `show/` |
| 2027-01-01 | Combining two separately learned physics changes by chaining them through an equivalent command | 2D puck, two development seeds, exact-function scan | dropped: simply adding the two predictions is off by only 3 to 10 percent even in the ideal case | `chain/` |
| 2027-01-01 | Joining two finished latent world models through a map between latent spaces | image toy world, two development seeds | dropped: handing over at a shared frame, without any map, reaches 70 to 80 percent, pooled data 66 to 80 | `merge_wm/` |
| 2026-12-31 | Joining a confounded log with very few random experiments | 30 new worlds, frozen thresholds | dropped: least squares on two random carts alone gets 0.16 and 0.25 (limit 0.5); prior work 2106.14421 | `hidden_driver/RESULT_FEW.md` |
| 2026-12-31 | World models trained on actions that follow a hidden driver (failure published in arXiv 2611.22537) | re-measured on 30 new worlds, frozen thresholds | dropped: failure confirmed (error 1.85 and 2.09), but the same network trained on 12 randomly pushed carts alone gets 0.05 and 0.20 (limit 0.5) | `hidden_driver/` |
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

## Reading round, 2026-12-31
Same three criteria.

| Paper (arXiv) | Outcome |
|---|---|
| 2610.26844 AnyGoal | shifted goals already repaired by noisy expert commands plus inverse dynamics (2612.28528) |
| 2610.37588 limits of latent world models under nonlinear mixing | repaired by the same group (2610.40637) |
| 2611.35007 content and geometry tradeoff | authors propose the repair |
| 2611.11869 action coordinates | object-relative coordinates repair it in their toy simulator |
| 2611.01666 stand-in effects | a testing method, already thorough |
| 2612.01237 ShiftWM-Bench | recovery close to the oracle |
| 2611.22537 actions never seen | re-measured, see `hidden_driver/` |
| 2611.31431 CaLA, 2612.12016 observational logs | read as prior work on hidden causes of actions |

## Second reading round, 2026-12-31
Stricter start: the authors must already have tried more data and larger or longer-trained models, and still fail;
something with the same information must do much better; a small machine must be enough. Eight searches, 14 papers
read by relevant pages. None passes all three. Only 2612.43794 was checked a second time against the paper.

| Paper (arXiv) | Why it does not pass |
|---|---|
| 2612.43794 interventions in fission and fusion | closest: median error on sustained actions barely moves with size or data (ratios 0.91 and 1.04), small models. But signs are right 98 to 100 percent, the error is 11 and 26 percent for the best models and sits in large, late changes; training on such actions was not tried and is the obvious repair; no better same-information method shown |
| 2612.03945 CALICO | more data does not help the plain model (1.07 to 0.96 over 64 times the data), but PETS nearly equals the authors' method (0.488 vs 0.468) |
| 2610.12464 30,000 hours of video | flattens with data and size; far beyond our compute, no better method known |
| 2611.00612 Roz | larger model does not help; data untested, no better method on the failing cases |
| 2611.23118 Robotic World Model audit | large failure, but the author reports a normalisation mistake and very short training |
| 2608.30692 hidden-state tracking | a repair exists (0.95 at 30 swaps vs 0.22 to 0.25 for plain recurrent nets) |
| 2610.07355 hidden objects | short extra training repairs most of it |
| 2611.38195 irreversible outcomes | training data and size untested; the remaining failures also occur without the hazard |
| 2612.07779 distractors | augmentation with action prediction reaches 88.7 percent, the authors' method 90.2 |
| 2612.29612 action coordinates | gone at 3000 episodes |
| 2612.16958 PhysDuo | training on many-object scenes repairs the baseline |
| 2608.23706 limit order book | longer training sequences shrink it; eight A100s |
| 2606.20545 persistent state, 2611.14955 posterior-prior gap | data untested; heavy or single-seed |
