#!/bin/bash
# v2 benchmark queue: at most 4 concurrent single-thread processes (DESIGN_G2.md v2, 10.5)
cd "$(dirname "$0")"
mkdir -p logs2
run() { [ -f results2/train_$4_$1_s$2_T$3.json ] || python train2.py $1 $2 $3 $4 > logs2/$4_$1_s$2_T$3.log 2>&1; }
export -f run
cat "$1" | xargs -P ${2:-4} -L 1 bash -c 'run $0 $1 $2 $3'
