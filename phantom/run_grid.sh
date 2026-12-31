#!/bin/bash
# Full grid: 63 runs, four at a time, one thread each. Longest runs first. Finished runs are skipped.
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1; mkdir -p results_phys logs_phys
one() { [ -f "results_phys/$1_$2_n$3_s$4.json" ] || python3 run_phys.py --scene $1 --stage train --kind $2 --n $3 --seed $4 --threads 1 > logs_phys/$1_$2_n$3_s$4.log 2>&1 || echo "FAILED $*"; }
export -f one
{ for s in 0 1 2; do for c in edge ridge topple; do echo $c Plong 50000 $s; done; done
  for n in 50000 10000 1000; do for s in 0 1 2; do for k in P M; do for c in edge ridge topple; do echo $c $k $n $s; done; done; done; done
} | xargs -P 4 -L 1 bash -c 'one "$@"' _
ls results_phys/*.json | wc -l
