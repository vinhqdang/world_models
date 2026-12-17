#!/bin/bash
cd /home/user/world_models/strengthen/scripts
while pgrep -f w2_g2f.py >/dev/null; do sleep 15; done
for mode in stat tight; do
 for w in gauss uniform t3clip; do
  (for n in 200 1000 5000; do ETA_MODE=$mode nice -n 5 python3 w3_synth.py $w $n 1000 2>&1 | grep -v -i warn; done) &
 done; wait
done
