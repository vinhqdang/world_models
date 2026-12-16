#!/bin/bash
# incremental evaluation of finished checkpoints (one process); E1 errors, then SOD v2 for E1 checkpoints
cd "$(dirname "$0")"
while true; do
  python eval2.py "grav_*.pt" >> logs2/eval_grav.log 2>&1
  python eval2.py "drag_*.pt" >> logs2/eval_drag.log 2>&1
  G2_K=16 python eval2.py "mjr_*.pt" >> logs2/eval_mjr.log 2>&1
  python sod2.py run "grav_*_T6000_c*.pt" >> logs2/sod.log 2>&1
  [ -f logs2/STOP_EVAL ] && break
  sleep 60
done
