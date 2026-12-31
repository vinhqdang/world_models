#!/bin/bash
# Runs all conditions, four at a time, most decisive first. Finished runs are skipped.
cd "$(dirname "$0")"; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1; mkdir -p logs
{
for c in B P C; do echo D $c 16000 0; done
for s in 0 1 2; do echo R B 16000 $s; done
for c in B P; do echo F $c 16000 0; done
for s in 1 2; do for c in B P; do echo D $c 16000 $s; echo F $c 16000 $s; done; echo D C 16000 $s; done
for n in 4000 1000; do for s in 0 1 2; do for c in P B; do echo D $c $n $s; done; done; done
echo D G 16000 0
} | xargs -P 4 -L 1 bash -c 'python3 run.py --model $0 --cond $1 --N $2 --seed $3 > logs/$0_$1_$2_$3.txt 2>&1'
