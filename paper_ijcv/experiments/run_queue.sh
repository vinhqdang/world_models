#!/bin/bash
# Job queue for the kill test (resumable: every job skips finished outputs). At most 4 single-thread processes.
# usage: bash experiments/run_queue.sh phase1|phase2|phase3
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
P=python
case "$1" in
phase1)
  {
  for s in 0 1; do for c in 1 3; do for k in isr b1 b3 b9; do echo "$P experiments/run_models.py $k $s $c"; done; done; done
  for s in 0 1; do for c in 0 2; do for k in isr b1 b3 b9; do echo "$P experiments/run_models.py $k $s $c"; done; done; done
  for n in des cal te_P0 te_P1 te_P3; do echo "$P experiments/run_oracles.py r2 $n"; done
  echo "$P experiments/run_oracles.py r3 0 500"; echo "$P experiments/run_oracles.py r3 500 1000"; echo "$P experiments/run_oracles.py r3 1000 1500"
  echo "$P experiments/run_oracles.py fisher"
  } | xargs -P4 -I{} bash -c "{} >> results/kill/runs/log_phase1.txt 2>&1" ;;
phase2)
  {
  for s in 0 1; do
    c=$($P - <<PY
import sys; sys.path.insert(0,'.')
from isr import training as T
print(T.best_cfg('b1', $s)[0])
PY
)
    for m in 1 2 3 4; do echo "$P experiments/run_models.py b1 $s $c $m"; done
  done
  for s in 0 1; do for sp in des cal:0:1500 cal:1500:3000 te_P0 te_P1 te_P3; do echo "$P experiments/run_isr.py $s $sp"; done; done
  } | xargs -P4 -I{} bash -c "{} >> results/kill/runs/log_phase2.txt 2>&1" ;;
phase3)
  { for s in 0 1; do echo "$P experiments/run_baselines.py $s"; done; } | xargs -P4 -I{} bash -c "{} >> results/kill/runs/log_phase3.txt 2>&1"
  $P experiments/run_eval.py ;;
esac
