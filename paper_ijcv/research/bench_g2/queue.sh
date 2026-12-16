#!/bin/bash
# runs jobs from a list with at most 4 concurrent single-thread processes
cd "$(dirname "$0")"
run() { python run_sep.py $1 $2 $3 $4 1 > logs/$4_$1_$2_s$3.log 2>&1; }
export -f run
cat "$1" | xargs -P 4 -L 1 bash -c 'run $0 $1 $2 $3'
