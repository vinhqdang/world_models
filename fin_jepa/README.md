# Step 1 kill test: does joint training suppress price-change information?

Code for PLAN.md (one folder up). Plain Python with torch and numpy; `zstandard` for reading the daystore.
Target: Google Colab T4, 2 CPU cores, 12 GB RAM, Python 3.12. Nothing here has been run on a GPU yet.

## Layout

| file | role |
|---|---|
| `config.py` | splits, sizes, warp settings (PLAN.md sections 2-3) |
| `download.py` | HF listing and download of `features.npy.zst` + `meta.json`; waits on HTTP 429 |
| `preprocess.py` | 2-second rows, prices in bps, info token, targets, per-split memmaps |
| `warp.py` | time warp (torch, GPU) with the reference numpy version ported from the repo; view normalisation |
| `model.py` | encoder (2.68 M parameters), projector (64-d), next-window predictor, SIGReg, arm losses |
| `data.py` | split store, valid 13-window starts, batch plan shared by all arms |
| `train.py` | arms A, B, C; seeds; checkpoint every 500 steps; resume; milestones |
| `bench.py` | throughput benchmark and the plan's action table |
| `probe.py` | ridge on within-(day, window) ranks, rank IC per day, RankMe, predictor gate |
| `decide.py` | bootstrap decision with the thresholds fixed in PLAN.md section 5 |
| `synth.py` | synthetic raw days for tests (no market data) |
| `tests/test_units.py`, `tests/smoke.sh` | CPU tests and the end-to-end smoke run |
| `LICENSE_TFWM.txt` | MIT licence of the ported parts (SIGReg, reference warp) |

Run every script with `python -I -B`. Keep code, raw downloads and data in different folders. Raw files
are untrusted: scripts only read them with `zstandard` and `np.load(allow_pickle=False)`.

## Setup (Colab)

```bash
pip install -q zstandard
export CODE=/content/code          # this folder
export RAW=/content/raw            # downloaded daystore (about 8.5 GB)
export DATA=/content/data          # preprocessed arrays (about 12 GB for all splits)
export RUNS=/content/runs          # local run folders (checkpoints, final weights, logs)
export RES=/content/results        # probe JSON and decision.json
mkdir -p $RAW $DATA $RUNS $RES
```

Drive cannot be mounted in this CLI workflow, so nothing is written to Drive. Runs go to local `/content`.
Copy the run folders off the VM with the `colab` CLI (`colab download`; check `colab download --help` for the
exact syntax in your installed version) after each run, and keep copies of `ckpt.pt`, `final.pt`, `log.jsonl`
and `$RES`. A dropped session loses `/content`, so copy regularly.

**Resuming on a new VM.** A checkpoint file alone is enough: put `ckpt.pt` back at `$RUNS/<ARM>_s<SEED>/ckpt.pt`
(upload with `colab upload`, same syntax caveat), rebuild the data from steps 1-2 (preprocessing is deterministic),
and rerun the same `train.py` command with the same settings. The run refuses a checkpoint written with different
settings, and a finished run (`final.pt` present) is skipped.

## Commands, in order

**0. Tests on CPU (already run; see the report).** Synthetic data only.
```bash
SCRATCH=/content/scratch python -I -B -m unittest discover -s $CODE/tests -p 'test_*.py' -v
bash $CODE/tests/smoke.sh /content/scratch
# optional: the day-count check against the real listing
python -I -B $CODE/download.py --out /content/listing --list-only
DAYSTORE_MANIFEST=/content/listing/manifest.json SCRATCH=/content/scratch python -I -B -m unittest discover -s $CODE/tests -p 'test_*.py'
```

**1. Download** (anonymous; waits on 429; about 8.5 GB, 376 files; `HF_TOKEN` is used if set).
```bash
python -I -B $CODE/download.py --out $RAW
```

**2. Preprocess** (about 8 minutes on CPU; 188 days; writes `index.json`, `preprocess_stats.json`).
```bash
python -I -B $CODE/preprocess.py --raw $RAW --out $DATA
```

**3. Throughput benchmark. First GPU action, at most 5 minutes.** 20 warm-up steps, then 100 steps of arm B.
```bash
python -I -B $CODE/bench.py --data $DATA --out $RES --steps 100 --warmup 20 --arm B --data-on-device
```
It prints `views_per_s` and the `action`. Use the table in PLAN.md section 6:
- at least 2,100 views/s: `--steps 3000` (default), width 192.
- 1,050 to 2,100: `--steps 1500`, width 192.
- below 1,050: `--width 128 --steps 1500`, benchmark again first.

Set `STEPS` and `WIDTH` to the chosen values for every command below. Never change seeds, arms or test days.

**4. Seed 0 of A, B, C, then check gates and code.** Each run is resumable from `ckpt.pt` (see Setup). A non-finite loss stops the run with an error and leaves the last good checkpoint.
```bash
for ARM in A B C; do
  python -I -B $CODE/train.py --arm $ARM --seed 0 --data $DATA --out $RUNS --steps $STEPS --width $WIDTH \
      --data-on-device --milestones
done
```
Check `log.jsonl` (losses finite, `mse` falling for B and C). Then run the probes for seed 0 (step 6) and read the gates.

**5. Seeds 1 and 2.**
```bash
for SEED in 1 2; do for ARM in A B C; do
  python -I -B $CODE/train.py --arm $ARM --seed $SEED --data $DATA --out $RUNS --steps $STEPS --width $WIDTH \
      --data-on-device --milestones
done; done
```
Time estimate: `est_minutes_per_run` in `bench.json`; the plan caps the 9 runs at 3.5 hours.

**6. Probes** (final encoders of all runs, random init per seed, optional milestones, raw reference).
```bash
for SEED in 0 1 2; do
  for ARM in A B C; do
    python -I -B $CODE/probe.py --data $DATA --ckpt $RUNS/${ARM}_s${SEED}/final.pt --arm $ARM --seed $SEED \
        --ckpt-name final --out $RES --width $WIDTH
  done
  python -I -B $CODE/probe.py --data $DATA --ckpt $RUNS/init_s${SEED}.pt --arm R --seed $SEED \
      --ckpt-name init --out $RES --width $WIDTH
done
python -I -B $CODE/probe.py --data $DATA --raw-reference --out $RES
# secondary (milestones at 25% and 50%, not used for the decision):
for SEED in 0 1 2; do for ARM in A B C; do for M in $((STEPS/4)) $((STEPS/2)); do
  python -I -B $CODE/probe.py --data $DATA --ckpt $RUNS/${ARM}_s${SEED}/milestone_${M}.pt --arm $ARM --seed $SEED \
      --ckpt-name milestone$M --out $RES --width $WIDTH
done; done; done
```
Note: `milestone_<step>` uses `round(steps*0.25)` and `round(steps*0.5)`; check the file names in `$RUNS/<ARM>_s<SEED>/`.

**7. Decision (gates first).** Exit codes: 0 PASS, 1 KILL, 2 gate failed, 3 undecided, 4 incomplete (fewer than 3 seeds of A, B or C; gates only, as after step 4), 5 not assessable (dP criteria met, but the residual-S IC of arm A is below 0.20, so selectivity cannot be assessed; this is never PASS).
```bash
python -I -B $CODE/decide.py --results $RES
```
- Exit 2 (gate failed): rerun all trained arms with `--lamb 0.05` into a new `RUNS` folder (`--out $RUNS_05`), probe them, and decide again. A second failure means "not testable at this scale".
- Exit 3 (undecided): add seeds 3 and 4 to A and to the undecided joint arm, probe them, then
  `python -I -B $CODE/decide.py --results $RES --final`.

Output: `$RES/decision.json`.

## Notes

- Targets, splits and the universe follow PLAN.md section 2. The universe is the released one (`meta.json` tickers), and each day keeps the 300 tickers with the smallest sha256(date|ticker).
- The time warp runs on 2-second rows (450 per window), not on 1 Hz rows as in the authors' code. This is a deliberate change for storage.
- S (persistent) targets are residualised on the information token (PLAN Amendment 1). The raw S ICs and the information-token-only ICs are also in each probe JSON (`ic_info_only`).
- Quote sizes are stored as log1p. Volume and count are linear and clipped at 65,000 (float16); about 0.0006% of values are clipped.
- `probe.py` reads unwarped views, using the same normalisation as training.
- A PASS holds for SIGReg weight 0.01 only.
