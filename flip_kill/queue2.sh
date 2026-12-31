#!/bin/bash
# Queue after amendments 2 and 3. At most four runs at once, finished runs are skipped.
cd "$(dirname "$0")"; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1; mkdir -p logs
{
echo F B 16000 0 6000 mse
echo D B 16000 0 6000 l1
echo F P 16000 0 6000 mse
echo D C 16000 1 6000 mse
echo D P 16000 1 6000 mse
for s in 1 2; do echo D B 16000 $s 6000 l1; for c in B P; do echo F $c 16000 $s 6000 mse; done; done
for c in B P C; do echo D $c 16000 2 6000 mse; done
echo D C 16000 0 24000 mse
for s in 0 1 2; do echo F C 16000 $s 6000 mse; done
for s in 1 2; do echo D B 16000 $s 24000 mse; done
for n in 4000 1000; do for s in 0 1 2; do for c in P B; do echo D $c $n $s 6000 mse; done; done; done
echo D G 16000 0 6000 mse
} | xargs -P 4 -L 1 bash -c 'sleep $((RANDOM % 9)); while [ $(pgrep -fc "^python3 run.py") -ge 4 ]; do sleep $((RANDOM % 9 + 3)); done; python3 run.py --model $0 --cond $1 --N $2 --seed $3 --steps $4 --loss $5 > logs/$0_$1_$2_$3_$4_$5.txt 2>&1'
