#!/bin/bash
# Confirmatory run order of PREREG_v4_2.md section 9. Run from the FROZEN commit only, after
#   sha256sum -c strengthen/FREEZE_MANIFEST.txt   (step 0b; this script refuses to start if it fails).
# 4 workers, single-threaded processes. Each part is analysed only after all its units have finished.
# Results are not printed: per-unit JSON goes to strengthen/out_v42/<part>/, logs to strengthen/out_v42/logs/.
set -euo pipefail
cd /home/user/world_models
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
S=strengthen/scripts
O=strengthen/out_v42
mkdir -p $O/logs
sha256sum -c strengthen/FREEZE_MANIFEST.txt --quiet || { echo "FREEZE_MANIFEST check failed: not the frozen code"; exit 1; }
git rev-parse HEAD > $O/FROZEN_COMMIT.txt
[ -f $O/DEVIATIONS.md ] || printf "# Deviations (PREREG_v4_2 section 11)\n\nFrozen commit: %s\n" "$(cat $O/FROZEN_COMMIT.txt)" > $O/DEVIATIONS.md
par() { xargs -P 4 -L 1 sh -c "$1" ; }

# 0. EC file and README (download separately; record checksums in DEVIATIONS.md if fetched). Missing EC -> EC arms "not run".
# 0c (optional, RERUN_POWER=1): rerun the v4.2 power check on the frozen commit into out_v42/power_rerun/ (reproducibility only)
if [ "${RERUN_POWER:-0}" = 1 ]; then PC_OUT=$O/power_rerun python3 -I $S/g2f_prefreeze_v42.py > $O/logs/power_rerun.log 2>&1; fi

# 1. T0 on the frozen commit (stop if it fails)
if python3 $S/test_genkd.py > $O/logs/T0.log 2>&1; then echo '{"pass": true, "log": "logs/T0.log"}' > $O/T0.json
else echo '{"pass": false, "log": "logs/T0.log"}' > $O/T0.json; echo "T0 failed: HOLD (diagnose)"; exit 1; fi
python3 $S/test_decide_v4_2.py > $O/logs/decide_tests.log 2>&1

# 2. W1: population check first, then the finite-n units
for w in NL3b NL3; do for s in 10 11 12 13 14; do echo "$w $s"; done; done | par 'python3 -I '$S'/w42_w1_pop.py $0 $1 >> '$O'/logs/w1pop.log 2>&1'
for w in NL3b NL3 NL1 NL2 NL4; do for s in 10 11 12 13 14; do echo "$w $s"; done; done | par 'python3 -I '$S'/w42_w1.py $0 $1 >> '$O'/logs/w1.log 2>&1'
python3 -I $S/w42_analyze.py w1

# 3. W3 synthetic, then GROT (fit seeds 5-9)
for w in gauss uniform t3clip misspec; do for n in 20000 5000 1000 200; do echo "$w $n"; done; done | par 'python3 -I '$S'/w42_w3synth.py $0 $1 >> '$O'/logs/w3s.log 2>&1'
for c in GROT_E2o GROT_E2o_off GROT_E2o_weak GROT_E1o GROT_E2o_rep GROT_E2o_off_rep GROT_E2o_weak_rep GROT_E1o_rep; do
  for s in 5 6 7 8 9; do echo "$c $s"; done; done | par 'python3 -I '$S'/w42_grot.py $0 $1 >> '$O'/logs/grot.log 2>&1'

# 4. dm_control: smoke (seed 99, timing only), then 25 units
python3 -I $S/w42_dm.py R-MD 0 --smoke >> $O/logs/dm_smoke.log 2>&1
for c in R-MD R-GO F-MD F-GO R-NL; do for s in 0 1 2 3 4; do echo "$c $s"; done; done | par 'python3 -I '$S'/w42_dm.py $0 $1 >> '$O'/logs/dm.log 2>&1'
python3 -I $S/w42_analyze.py sim
python3 -I $S/w42_analyze.py w3

# 5. G2F: pair 1 -> LOYO -> LOLO -> cold-start -> pair 2
seq 0 24 | par 'python3 -I '$S'/w42_g2f.py --pair 1 --split cf --idx $0 >> '$O'/logs/g2f.log 2>&1'
seq 0 7  | par 'python3 -I '$S'/w42_g2f.py --pair 1 --split loyo --idx $0 >> '$O'/logs/g2f.log 2>&1'
seq 0 44 | par 'python3 -I '$S'/w42_g2f.py --pair 1 --split lolo --idx $0 >> '$O'/logs/g2f.log 2>&1'
seq 0 24 | par 'python3 -I '$S'/w42_g2f.py --pair 1 --split cf --idx $0 --cold >> '$O'/logs/g2f.log 2>&1'
seq 0 24 | par 'python3 -I '$S'/w42_g2f.py --pair 2 --split cf --idx $0 >> '$O'/logs/g2f.log 2>&1'
python3 -I $S/w42_g2f_analyze.py

# 6. merge (validate) -> decide_v4_2 -> verdict.json
python3 -I $S/w42_merge.py
echo "done: $O/verdict.json"
