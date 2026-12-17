#!/bin/bash
# usage: run_queue.sh JOBFILE  (4 single-thread workers)
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cat "$1" | xargs -P 4 -I{} bash -c 'set -- {}; tag=$(echo "{}" | tr " ." "__"); python -W ignore {} > out/log_$tag.txt 2>&1'
