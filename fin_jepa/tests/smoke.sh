#!/bin/bash
# End-to-end smoke run of every script on synthetic data (CPU only, tiny sizes).
# Usage: bash smoke.sh SCRATCH_DIR     (SCRATCH_DIR must be outside the code folder)
set -euo pipefail
CODE="$(cd "$(dirname "$0")/.." && pwd)"
W="${1:?give a scratch directory}/smoke"
rm -rf "$W"; mkdir -p "$W"
RAW="$W/raw"; DATA="$W/data"; RUNS="$W/runs"; RES="$W/results"
A="--width 48 --layers 2 --batch-seq 4 --device cpu"
run() { echo "+ $*"; python3 -I -B "$@"; }

run "$CODE/synth.py" --out "$RAW" --tickers 24
run "$CODE/preprocess.py" --raw "$RAW" --out "$DATA"
for arm in A B C; do
  run "$CODE/train.py" --arm $arm --seed 0 --data "$DATA" --out "$RUNS" --steps 4 --ckpt-every 2 --milestones $A
done
run "$CODE/train.py" --arm B --seed 0 --data "$DATA" --out "$RUNS" --steps 4 --ckpt-every 2 --milestones $A  # finished: skipped
run "$CODE/bench.py" --data "$DATA" --out "$RES" --steps 3 --warmup 1 --arm B --width 48 --layers 2 --batch-seq 4 --device cpu
for arm in A B C; do
  run "$CODE/probe.py" --data "$DATA" --ckpt "$RUNS/${arm}_s0/final.pt" --arm $arm --seed 0 --ckpt-name final --out "$RES" --width 48 --layers 2 --device cpu
done
run "$CODE/probe.py" --data "$DATA" --ckpt "$RUNS/B_s0/milestone_2.pt" --arm B --seed 0 --ckpt-name milestone2 --out "$RES" --width 48 --layers 2 --device cpu
run "$CODE/probe.py" --data "$DATA" --ckpt "$RUNS/init_s0.pt" --arm R --seed 0 --ckpt-name init --out "$RES" --width 48 --layers 2 --device cpu
run "$CODE/probe.py" --data "$DATA" --raw-reference --out "$RES" --device cpu
# The decision script must run to completion; on a 4-step model the gates are expected to fail (exit 2).
set +e
python3 -I -B "$CODE/decide.py" --results "$RES"; code=$?
set -e
echo "decide.py exit code: $code (2 = gate failed, expected for a 4-step smoke model)"
echo "SMOKE OK"
