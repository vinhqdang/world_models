#!/bin/bash
# 40 units, 4 in parallel, single-threaded
cd /home/user/world_models
for c in GROT_E2o GROT_E2o_off GROT_E2o_weak GROT_E1o GROT_E2o_rep GROT_E2o_off_rep GROT_E2o_weak_rep GROT_E1o_rep; do for s in 0 1 2 3 4; do echo "$c $s"; done; done | \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 xargs -P 4 -n 2 sh -c 'python3 strengthen/scripts/w3_unit.py "$0" "$1" 2>&1 | grep -v -i warn' >> strengthen/out/w3_run.log
