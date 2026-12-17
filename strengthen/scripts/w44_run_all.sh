#!/bin/bash
# Confirmatory run order of PREREG_v4_4.md section 9. Run from the FROZEN, PUSHED commit (or a later pushed commit that
# only adds files outside the manifest) only. Refuses to start (step 0) unless ALL of the following hold:
#   - the working tree is clean apart from the run's own output folders, and those folders (strengthen/out_v42/,
#     strengthen/out_v43/, strengthen/out_v44/) are ABSENT OR EMPTY (outputs are never reused; every runner also refuses
#     an existing output in confirmatory mode);
#   - sha256sum -c strengthen/FREEZE_MANIFEST_v4_4.txt passes;
#   - strengthen/PROOF_REVIEW.md is tracked, unmodified, and its verdict (decide_v4_4.parse_proof_review) is PROOFS-OK or
#     PROOFS-FIXED (with decide_v4_4.PROOF_FIXES_APPLIED); its SHA-256 is recorded in out_v44/PROOF_REVIEW.sha256;
#   - the upstream simulator repository is the pinned commit with a clean tree, and CWM_UPSTREAM is unset or the pinned path;
#   - the installed packages equal ENV_VERSIONS.txt and the numpy / scipy BLAS build equals ENV_BUILD.txt (a different CPU
#     model than ENV_CPU.txt is logged in DEVIATIONS.md, not refused);
#   - the EC covariate file is either hashed in the manifest or absent (if absent, EC arms are "not run");
#   - HEAD is contained in the CURRENT remote main (git ls-remote origin, not the local remote-tracking ref).
# W44_CHECK_ONLY=1 runs the refusal checks only and exits. 4 workers, single-threaded processes. A part is analysed only
# after all its units have finished. Results are not printed. The manifest is checked again at the end.
set -euo pipefail
cd /home/user/world_models
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
S=strengthen/scripts
O2=strengthen/out_v42
O3=strengthen/out_v43
O=strengthen/out_v44
M=strengthen/FREEZE_MANIFEST_v4_4.txt
P=strengthen/out_v44_prefreeze
PR=strengthen/PROOF_REVIEW.md
EC_DEFAULT=strengthen/ext/g2f/6_Training_EC_Data_2014_2021.csv
die() { echo "REFUSED: $*"; exit 1; }

# ---------------------------------------------------------------------------------------------------------- 0. refusals
dirty=$(git status --porcelain -- . ":(exclude)$O2" ":(exclude)$O3" ":(exclude)$O")
[ -z "$dirty" ] || die "working tree not clean (commit or remove): $(echo "$dirty" | head -5 | tr '\n' ' ')"
for d in $O2 $O3 $O; do
  [ -z "$(ls -A "$d" 2>/dev/null)" ] || die "$d exists and is not empty (outputs are never reused; move it away first)"
done
sha256sum -c $M --quiet || die "FREEZE_MANIFEST_v4_4 check failed: not the frozen inputs"
git ls-files --error-unmatch $PR > /dev/null 2>&1 || die "$PR is not tracked"
[ -z "$(git status --porcelain -- $PR)" ] || die "$PR has uncommitted changes"
python3 -I -c "
import sys; sys.path.insert(0, '$S'); import decide_v4_4 as D
v = D.parse_proof_review(open('$PR').read())
ok = v == 'PROOFS-OK' or (v == 'PROOFS-FIXED' and D.PROOF_FIXES_APPLIED)
sys.exit(0 if ok else 3)" || die "proof review verdict is not PROOFS-OK / PROOFS-FIXED-with-fixes (or is ambiguous)"
UP=$(sed -n 's/^CWM_UPSTREAM=//p' $P/UPSTREAM_PIN.txt)
UPC=$(sed -n 's/^commit=//p' $P/UPSTREAM_PIN.txt)
[ -z "${CWM_UPSTREAM:-}" ] || [ "${CWM_UPSTREAM}" = "$UP" ] || die "CWM_UPSTREAM=${CWM_UPSTREAM} differs from the pinned $UP"
[ "$(git -C "$UP" rev-parse HEAD)" = "$UPC" ] || die "upstream $UP is not at the pinned commit $UPC"
[ -z "$(git -C "$UP" status --porcelain --ignored=no)" ] || die "upstream $UP has local changes"
export CWM_UPSTREAM="$UP"
envnow=$( { echo "# python: $(python3 -c 'import sys;print(sys.version.split()[0])')"; python3 -m pip freeze 2>/dev/null | LC_ALL=C sort; } )
[ "$envnow" = "$(cat $P/ENV_VERSIONS.txt)" ] || die "installed packages differ from $P/ENV_VERSIONS.txt"
[ "$(python3 -I $S/w44_env_build.py 2>&1)" = "$(cat $P/ENV_BUILD.txt)" ] || die "numpy / scipy BLAS build or interpreter differs from $P/ENV_BUILD.txt"
cpunow=$( { grep -m1 "model name" /proc/cpuinfo; echo "nproc: $(nproc)"; } )
if grep -q " $EC_DEFAULT\$" $M; then export G2F_EC_CSV=$EC_DEFAULT; EC_STATE=hashed
else [ ! -e "$EC_DEFAULT" ] || die "EC file present but not in the manifest"; export G2F_EC_CSV=/nonexistent/ec_not_frozen.csv; EC_STATE=not_run; fi
REMOTE=$(git ls-remote origin refs/heads/main | cut -f1)
[ -n "$REMOTE" ] || die "cannot read origin main with git ls-remote"
git cat-file -e "$REMOTE^{commit}" 2>/dev/null || git fetch -q origin main || die "cannot fetch origin main"
git merge-base --is-ancestor HEAD "$REMOTE" || die "HEAD is not contained in the current origin/main ($REMOTE): push it first"
if [ "${W44_CHECK_ONLY:-0}" = 1 ]; then echo "all refusal checks passed (EC arms: $EC_STATE)"; exit 0; fi
mkdir -p $O/logs $O2/logs $O3
git rev-parse HEAD > $O/FROZEN_COMMIT.txt
sha256sum $PR > $O/PROOF_REVIEW.sha256
printf "# Deviations (PREREG_v4_4 section 11)\n\nCommit: %s\nEC arms: %s\n" "$(cat $O/FROZEN_COMMIT.txt)" "$EC_STATE" > $O/DEVIATIONS.md
[ "$cpunow" = "$(cat $P/ENV_CPU.txt)" ] || printf "CPU differs from ENV_CPU.txt (logged, not refused): %s\n" "$cpunow" >> $O/DEVIATIONS.md
par() { xargs -P 4 -L 1 sh -c "$1" ; }
hold() { printf '{"decision": "HOLD", "reason": "%s"}\n' "$1" > $O/verdict.json; echo "$1: HOLD (diagnose)"; exit 1; }

# 0c (optional, RERUN_POWER=1): rerun the v4.2 power check on the frozen commit (reproducibility only)
if [ "${RERUN_POWER:-0}" = 1 ]; then PC_OUT=$O/power_rerun python3 -I $S/g2f_prefreeze_v42.py > $O/logs/power_rerun.log 2>&1; fi

# 1. T0 and decision-code tests on the frozen commit (a T0 failure writes verdict.json = HOLD and stops)
if python3 $S/test_genkd.py > $O/logs/T0.log 2>&1; then echo '{"pass": true, "log": "logs/T0.log"}' > $O/T0.json
else echo '{"pass": false, "log": "logs/T0.log"}' > $O/T0.json; hold "T0 failed"; fi
python3 $S/test_decide_v4_4.py > $O/logs/decide_tests.log 2>&1 || hold "decide_v4_4 tests failed"

# 2. W1: population check (independent Monte Carlo truth) first, then the finite-n units
for w in NL3b NL3; do for s in 10 11 12 13 14; do echo "$w $s"; done; done | par 'python3 -I '$S'/w44_w1_pop.py $0 $1 >> '$O2'/logs/w1pop.log 2>&1'
for w in NL3b NL3 NL1 NL2 NL4; do for s in 10 11 12 13 14; do echo "$w $s"; done; done | par 'python3 -I '$S'/w42_w1.py $0 $1 >> '$O2'/logs/w1.log 2>&1'
python3 -I $S/w42_analyze.py w1
python3 -I $S/w44_analyze_extra.py w1pop

# 3. W3 synthetic, then GROT (fit seeds 5-9)
for w in gauss uniform t3clip misspec; do for n in 20000 5000 1000 200; do echo "$w $n"; done; done | par 'python3 -I '$S'/w42_w3synth.py $0 $1 >> '$O2'/logs/w3s.log 2>&1'
for c in GROT_E2o GROT_E2o_off GROT_E2o_weak GROT_E1o GROT_E2o_rep GROT_E2o_off_rep GROT_E2o_weak_rep GROT_E1o_rep; do
  for s in 5 6 7 8 9; do echo "$c $s"; done; done | par 'python3 -I '$S'/w42_grot.py $0 $1 >> '$O2'/logs/grot.log 2>&1'

# 4. dm_control: smoke (seed 99, timing only), then 25 units; certificate analyses
python3 -I $S/w42_dm.py R-MD 0 --smoke >> $O2/logs/dm_smoke.log 2>&1
for c in R-MD R-GO F-MD F-GO R-NL; do for s in 0 1 2 3 4; do echo "$c $s"; done; done | par 'python3 -I '$S'/w42_dm.py $0 $1 >> '$O2'/logs/dm.log 2>&1'
python3 -I $S/w42_analyze.py sim
python3 -I $S/w42_analyze.py w3
python3 -I $S/w44_analyze_extra.py w3x

# 5. G2F (descriptive case study): pair 1 -> LOYO -> LOLO -> cold-start -> pair 2; KNCOV (descriptive); TRU (pairs 1, 2)
seq 0 24 | par 'python3 -I '$S'/w42_g2f.py --pair 1 --split cf --idx $0 >> '$O2'/logs/g2f.log 2>&1'
seq 0 7  | par 'python3 -I '$S'/w42_g2f.py --pair 1 --split loyo --idx $0 >> '$O2'/logs/g2f.log 2>&1'
seq 0 44 | par 'python3 -I '$S'/w42_g2f.py --pair 1 --split lolo --idx $0 >> '$O2'/logs/g2f.log 2>&1'
seq 0 24 | par 'python3 -I '$S'/w42_g2f.py --pair 1 --split cf --idx $0 --cold >> '$O2'/logs/g2f.log 2>&1'
seq 0 24 | par 'python3 -I '$S'/w42_g2f.py --pair 2 --split cf --idx $0 >> '$O2'/logs/g2f.log 2>&1'
python3 -I $S/w42_g2f_analyze.py
for p in 1 2; do seq 0 24 | sed "s/^/$p /"; done | par 'python3 -I '$S'/w43_kncov.py --pair $0 --idx $1 >> '$O'/logs/kncov.log 2>&1'
python3 -I $S/w44_analyze_extra.py kncov
for p in 1 2; do seq 0 24 | sed "s/^/$p /"; done | par 'python3 -I '$S'/w44_tru.py --pair $0 --idx $1 >> '$O'/logs/tru.log 2>&1'
python3 -I $S/w44_analyze_extra.py tru

# 6. SC: synthetic SDP scalability study (158 units)
python3 -I $S/w44_scale.py --list | awk '{print $1}' | par 'python3 -I '$S'/w44_scale.py --unit $0 >> '$O'/logs/scale.log 2>&1'
python3 -I $S/w44_analyze_extra.py scale

# 7. inputs unchanged during the run; merge (validate) -> decide_v4_4 -> verdict.json
sha256sum -c $M --quiet || die "an input changed during the run (FREEZE_MANIFEST_v4_4 check failed at the end)"
sha256sum -c $O/PROOF_REVIEW.sha256 --quiet || die "PROOF_REVIEW.md changed during the run"
[ "$EC_STATE" = hashed ] || [ ! -e "$EC_DEFAULT" ] || echo "EC file appeared during the run; EC arms stayed 'not run'" >> $O/DEVIATIONS.md
python3 -I $S/w44_merge.py
echo "done: $O/verdict.json"
