# Step 1 kill test: does joint training suppress price-change information?

Status: design only. No model was trained and no GPU used. One CPU data check was run (section 2).

## 1. Verdict on the question as framed

**With future 15-minute return as the target, step 1 cannot be decisive on the public 18 months.** The frozen encoder
has almost nothing to lose. **With the price change *inside* the encoded window as the target, it can be.** That is
also the more literal reading of "suppresses information about price changes", and it has large headroom.

### Headroom on future targets (15 min ahead)

Rank IC per month, from the authors' released file `plots/core/probe_breadth_snapshot.json.gz` (ridge alpha 10, largest
fit size). These are the only five public months with released encoders; 2019-09 was trained partly on unreleased months.
"Random" is the mean of 3 untrained ViTs. The quoted SE is the file's own.

| month | return: random / LeJEPA-warp / supervised multihead (SE about 0.008) | vol change (SE about 0.005) | spread change (SE about 0.007) |
|---|---|---|---|
| 2019-09 | 0.000 / 0.006 / 0.008 | 0.055 / 0.053 / 0.083 | 0.213 / 0.162 / 0.318 |
| 2020-01 | 0.002 / 0.010 / 0.018 | 0.065 / 0.062 / 0.087 | 0.116 / 0.079 / 0.191 |
| 2020-08 | 0.007 / 0.010 / 0.020 | 0.041 / 0.047 / 0.084 | 0.224 / 0.161 / 0.296 |
| 2020-09 | 0.003 / 0.004 / 0.015 | 0.044 / 0.045 / 0.078 | 0.181 / 0.140 / 0.253 |
| 2020-12 | 0.003 / 0.004 / 0.000 | 0.048 / 0.045 / 0.082 | 0.211 / 0.160 / 0.286 |

- **Return: no usable headroom.** Over 31 months, warp minus random is 0.0021 with a paired month-to-month SD of 0.0068.
  Detecting the loss of *all* of it (80% power, 5% two-sided) needs about (2.8 x 0.0068 / 0.0021)^2 = 82 months. We have 18.
- **Vol change: none for a frozen SSL encoder** (warp minus random = -0.0016, SD 0.0042). A fall below random would be
  visible, but vol change is not a price-change measure.
- **Spread change: large enough to measure, but the wrong quantity**, and frozen LeJEPA is already 0.052 *below* random.

These three are reported as secondary numbers at most and never enter the decision.

### Headroom on within-window targets (measured here)

CPU check: 12 days (fit 8 days of 2019-11, test 4 days of 2019-12), all tickers, 147,201 windows of 15 minutes, planned input
format, untrained 2.68M-parameter encoder, mean pooling, ridge alpha 10. Script: `headroom_check.py` in this folder.

| target | correlation with next window (ranks) | IC, untrained encoder (3 inits) | IC, ridge on raw input |
|---|---|---|---|
| **window return / window price SD** | **-0.02** | **0.905-0.912** | 0.981 |
| window return, raw | -0.02 | 0.880-0.888 | 0.918 |
| last-5-min return / window price SD | 0.01 | 0.866-0.869 | 0.980 |
| **log relative spread** | **0.96** | 0.614-0.682 | 0.941 |
| **log realised volatility** | **0.79** | 0.307-0.415 | 0.799 |
| next-window return (reference) | n/a | -0.002 to 0.004 | 0.002 |

- The precondition of the claim holds in the data: returns are not persistent, spread and volatility are. A next-window
  objective therefore has a reason to drop returns.
- Room to fall is about 0.9. The day-to-day SD of a paired difference between two untrained encoders is 0.0014 for the
  primary target. Seed variation of *trained* encoders is unknown and will dominate.

**What a pass would not show:** that the lost information is worth money. It shows only that the representation drops it.

## 2. Data

Source: `fin-ai-lab/Market-1T-1Hz-2019H2-2020-daystore`, files `features.npy.zst` and `meta.json` only.
We compute all targets ourselves, so the targets files are skipped.

| use | months | trading days |
|---|---|---|
| encoder training | 2019-07 to 2019-10 | 86 |
| block 1: ridge fit | 2019-11 | 19 |
| block 1: test | 2019-12, 2020-01 | 41 |
| block 2: ridge fit | 2020-08 | 21 |
| block 2: test | 2020-09 | 21 |

- **Download: 376 files, 8.5 GB** (summed from the Hub file listing).
- Block 2 is a different market regime (after the crash) and costs only inference.
- **Leakage.** Encoder, ridge and test months are disjoint and in time order. Windows never cross a day. Inputs use only
  the window itself. No target crosses a split. Normalisation is per window; ridge scaling uses fit months only. There is
  no tuning on test months: ridge alpha is fixed at 10. The same tickers do appear in train and test, equally for all arms.
- **Universe:** the released one (its filter uses the previous month only: common stock, price > $5, at least $20M a day,
  trades in more than 20% of seconds). It averages 612 tickers a day. Take 300 per day by a fixed hash of (date, ticker).
  Drop windows with a missing or non-positive quote; drop a training sequence that contains such a window.
- **Windows:** 26 back-to-back 15-minute windows per day, 09:30-16:00.
- **Storage:** aggregate 1 Hz to 2-second rows (450 per window, 9 channels). Prices are stored as basis points from the
  window's first midpoint, because float16 raw prices would destroy the spread. About 8.1 kB per window: 5.4 GB for
  training, 6.4 GB for probing. The training part fits in T4 memory, so the 2 CPU cores are not a bottleneck.
- **View:** 128 rows (7 s average), patch 4, giving 32 tokens plus one information token.
  Training views use random time warp (8 knots, strength 0.75, as the authors). Probe views are unwarped.
- **Information token:** log(price SD / price mean), mean and log SD of the three size/volume/count groups, and time of day.
  The absolute price level is left out: it is a perfectly persistent ticker label and would be a trivial shortcut.

## 3. Model and arms

Encoder: width 192, 6 layers, 3 heads, sinusoidal positions, mean pooling, **2.68M parameters**. Projection to 64 dimensions.
Predictor (joint arms only): causal transformer, 2 layers, width 192, over a 13-window half-day; it predicts the next z.

| arm | loss | purpose |
|---|---|---|
| **R** random | none | floor; the predecessor shows it is hard to beat |
| **A** frozen | invariance between two warps + SIGReg | authors' stage 1 encoder |
| **B** joint-added | A's loss + 1.0 x next-window MSE | differs from A only by the prediction gradient |
| **C** joint-only | next-window MSE + SIGReg | "under the prediction objective", as in LeWorldModel |

- No stop-gradient on the target in B and C: the claimed mechanism is that the encoder also defines its target.
- In A a predictor cannot affect the encoder, so none is trained.
- Shared by A, B and C: initial encoder weights per seed, batch order, warps, two views per window, steps, optimiser, SIGReg weight.
- SIGReg weight 0.01, with its batch factor rescaled to 256. This is 10 times the authors' value for time warp (0.001, the
  edge of their grid) and the low end of LeWorldModel's stable range (0.01-0.2). Using one value for all arms avoids a confound.
- Training: 32 sequences x 13 windows = 416 windows (832 views) per step, 3,000 steps = 1.25M windows, 2.5M views. AdamW, learning
  rate 2e-4, weight decay 0.05, 5% warm-up, cosine, gradient clip 1. The authors use about 1M pairs. Learning rate is my judgement.
- T4 has no native bfloat16, which the authors' code uses. Use float16 with a gradient scaler; SIGReg and ridge in float32.
- **Seeds: 3 per trained arm (9 runs)**, plus 3 random inits.

Left out on purpose: joint fine-tuning from A, two previous days of context, whitened PCA targets, other SIGReg weights, a supervised
arm, trading metrics. The paper does not say whether its joint run started from scratch or from a pretrained encoder.

## 4. Probes

Ridge on the mean-pooled 192-d encoder output, fitted to within-(day, window) ranks, scored by rank IC within each (day, window)
and averaged by day.

- **P (price change, primary):** window midpoint return / window price SD.
- **S (persistent):** mean IC of log relative spread and log realised volatility (5-second midpoint returns).
- Secondary, not used for the decision: raw window return, last-5-minute return, next-window return, the same probes on the
  64-d z, effective rank (RankMe), and P at 25%, 50% and 100% of training.
- Reference ceiling: ridge on the raw view.

If P falls only in z and not in the encoder output, reading the encoder output is already a free fix. That counts as no suppression.

## 5. Decision rule (fixed now)

For joint arm J in {B, C}: `dP = 1 - IC_P(J)/IC_P(A)` and `dS = 1 - IC_S(J)/IC_S(A)`, averaged over seeds, block 1.

Uncertainty: 10,000 bootstrap draws, resampling test days (paired across arms) and seeds (paired by shared init).
Intervals are 97.5% because there are two joint arms. Three seeds make the seed part coarse, so every seed must also agree.

**Validity gates, checked first**

1. IC_P(A) at least 0.70. Otherwise there is too little to lose.
2. The joint predictor beats both "copy the last z" and "predict the mean" on held-out next-window MSE. Otherwise dynamics were not learned.
3. RankMe of every trained encoder at least 5. Otherwise it collapsed.

If a gate fails: one rerun of all trained arms with SIGReg weight 0.05. If it fails again, report "not testable at this scale" and stop.

**PASS** if B or C meets all of these:
- dP at least 0.20, interval lower bound at least 0.10, and dP above 0.10 in each seed;
- selective: dP - dS at least 0.10 with an interval above 0;
- block 2: dP at least 0.10 with the same sign of dP - dS.

**KILL** if, for both B and C, dP is below 0.10 or its interval upper bound is below 0.20; or if P and S fall together (general
loss, not suppression).

**Anything else:** add 2 seeds to A and the undecided joint arm, once, and re-apply. If still not PASS, KILL.

**Reading a PASS:** if IC_P(J) is also below R, joint training removed information present at initialisation. If it lies between
R and A, joint training only failed to gain it, and the claim must be worded that way. If only C passes, the effect needs the
invariance term removed, and keeping that term (B) is already a fix.

A PASS holds for SIGReg weight 0.01 only. Step 2 must begin with weights 0.05 and 0.1, the cheapest possible fix.

## 6. GPU order and budget

0. CPU only: unit tests in the container on synthetic data; then download and preprocessing in Colab.
1. **First GPU action: throughput benchmark, at most 5 minutes.** 100 steps of arm B (the slowest) after 20 warm-up steps. Record
   views per second v, peak memory, and time split between data and model.

| v (views/s) | action | time per run |
|---|---|---|
| at least 2,100 | as planned | at most 20 min |
| 1,050-2,100 | 1,500 steps | at most 20 min |
| below 1,050 | width 128, 1,500 steps; re-benchmark | stop if 9 runs exceed 3 h |

   Never cut seeds, arms or test days. The setting is chosen from speed alone and is the same for all arms.
2. Run seed 0 for A, B, C and check gates and code only. Then seeds 1 and 2.
3. Probes, then the decision script, whose thresholds are committed before step 1.

Expected: about 0.53 GFLOP per training view. At an assumed 1.5-3 TFLOP/s that is 2,800-5,600 views/s, 7-15 minutes a run, **1.1-2.3 h
for 9 runs plus under 30 min for probes. Hard cap 3.5 h for this main pass.** The conditional parts cost more and run only if
triggered: extra seeds are 4-6 runs, a gate rerun is 9 runs. The speed is an assumption until the benchmark.

**Interruptions:** save model, optimiser, scaler, step and random states every 500 steps (about 35 MB, written to a temporary file then
renamed). Download it at each save. A run resumes from its last file; finished runs are skipped. Probe outputs are per-day IC tables in
JSON (small). Preprocessed data is rebuilt if the machine is lost.

## 7. Reuse versus write

Repository: `/home/user/fin-ai-lab/tfwm` (MIT; keep the licence notice with copied code). Its `stable-finance` submodule is empty
in our clone and many modules import it, so installing the whole package is not worth it.

| copy or port | write new |
|---|---|
| `SIGReg` and `compute_loss` from `market_jepa/modeling/modes/lejepa.py` | download and 2-second preprocessing |
| `TransformerBackbone` from `modeling/backbones/transformer.py` (reduced depth) | GPU version of the time warp, tested against `_warped_aggregate_numpy` in `market_jepa/augmentations.py` |
| grouping of channels for normalisation | next-window predictor (`event_predictor.py` is a text-event model, not this) |
| download retry logic from `market_jepa/market1t.py` | training loop with resume, probe targets, ridge, bootstrap, decision script |

The authors' next-window model is not in this repository.

## 8. Not verified

- T4 speed, memory use, and Colab session length.
- Whether LeJEPA or joint training at this size behaves like the authors' 22M encoder. A KILL means "not reproduced at small scale
  on public data", not "the authors are wrong".
- The authors' joint setup: start point, SIGReg use, stop-gradient, how they measured suppression. The paper gives none of these.
- Whether the second paper's encoder still receives the information token. It says per-view normalisation removes spread and
  volatility, while the first paper feeds normalisation statistics back in.
- The learning rate and SIGReg weight for this model size.
- Hub rate limits are real: anonymous downloads returned HTTP 429 twice during the check and recovered after the stated wait.
  A login should help (the authors recommend it).
- The 12-day check covers one calm period and only untrained encoders.

## Amendment 1 (before any training)

Dated 2026-12-30 (UTC). Recorded before any training run on the GPU or on the preprocessed data. The only runs so far are CPU tests and one CPU two-step check.

Reason: the information token alone predicts log spread and log realised volatility with rank IC about 0.72 (coordinator's check). A P-free S score would then mostly measure information already in the input, not learned persistence.

1. **Residualised S.** For each S target (log relative spread, log realised volatility), fit a ridge on the 8-d information token (with intercept, alpha 10, same within-(day, window) rank transform) on the block's fit month only. The residual is rank(S) minus that prediction, on fit and test. The encoder is probed on the residual (ranks within (day, window)) on fit and test. Also reported: IC of the information-token-only prediction of raw S, and IC of raw S.
2. **Decision.** S in the decision rule is the residual S. dS is computed from it; P is unchanged. Validity: if the mean residual-S IC of arm A is below 0.20, selectivity cannot be assessed, so the verdict may not be PASS. This is a separate outcome with exit code 5. KILL rules that use dP alone still apply; the rules that use dS do not.
3. **Clipping.** Gradient norm is clipped to 1.0 separately for encoder + projector and for the predictor. Arms A and B clip the encoder the same way. A non-finite loss stops the run with an error before the update.
4. **Colab workflow.** Drive cannot be mounted in the CLI workflow. Runs write to local /content. Checkpoints are copied off with the `colab` CLI (`colab download`, `colab upload`).
5. **Resume.** A run can resume from its `ckpt.pt` alone, with the preprocessed data rebuilt. The checkpoint stores its settings, and a resume with different settings is refused.

Exit codes after this amendment: 0 PASS, 1 KILL, 2 gate failed, 3 undecided, 4 incomplete, 5 not assessable (never PASS).
