#!/bin/bash
# Rebuild the local-only inputs and the pinned Python environment of PREREG_v4_4 in a fresh container.
# Run from the repository root. Idempotent. Does not touch tracked files.
set -euo pipefail
P=strengthen/out_v44_prefreeze
SP=${TMPDIR:-/tmp}

# 1. interpreter: python3 must be /usr/bin/python3.11 (ENV_BUILD.txt pins its hash)
if [ "$(python3 -c 'import sys;print(sys.version.split()[0])')" != "3.11.18" ]; then
  ln -sf /usr/bin/python3.11 /usr/local/bin/python3; hash -r
fi

# 2. packages: install exactly ENV_VERSIONS.txt
sed 1d $P/ENV_VERSIONS.txt > $SP/freeze_want.txt
python3 -m pip freeze 2>/dev/null | LC_ALL=C sort > $SP/freeze_now.txt
comm -13 $SP/freeze_now.txt $SP/freeze_want.txt | grep -v '^torch==' > $SP/req.txt || true
[ -s $SP/req.txt ] && python3 -m pip install --break-system-packages -q --no-deps -r $SP/req.txt
grep -q '^torch==' $SP/freeze_want.txt && ! python3 -m pip freeze 2>/dev/null | grep -qx "$(grep '^torch==' $SP/freeze_want.txt)" && \
  python3 -m pip install --break-system-packages -q --no-deps "$(grep '^torch==' $SP/freeze_want.txt)" \
    --index-url https://download.pytorch.org/whl/cpu
python3 -m pip freeze 2>/dev/null | LC_ALL=C sort | diff - $SP/freeze_want.txt
diff <(python3 -I strengthen/scripts/w44_env_build.py 2>&1) $P/ENV_BUILD.txt

# 2b. system EGL for MuJoCo headless (MUJOCO_GL=egl); dm_control fails to import without libEGL
ldconfig -p | grep -q 'libEGL.so.1 ' || { apt-get update -q >/dev/null; apt-get install -y -q libegl1 libegl-mesa0 libgl1-mesa-dri >/dev/null; }
MUJOCO_GL=egl python3 -I -c 'from dm_control import suite' 

# 3. upstream simulator at the pinned commit
UP=$(sed -n 's/^CWM_UPSTREAM=//p' $P/UPSTREAM_PIN.txt); UPC=$(sed -n 's/^commit=//p' $P/UPSTREAM_PIN.txt)
[ -d "$UP/.git" ] || git clone -q https://github.com/galilai-group/counterfactual-WM "$UP"
git -C "$UP" checkout -q "$UPC"

# 4. G2F trait file (CyVerse DOI 10.25739/tq5e-ak26, PDDL)
mkdir -p strengthen/ext/g2f
[ -s strengthen/ext/g2f/trait.csv ] || curl -sSL --fail -o strengthen/ext/g2f/trait.csv \
  "https://data.cyverse.org/dav-anon/iplant/projects/commons_repo/curated/GenomesToFields_GenotypeByEnvironment_PredictionCompetition_2023/Training_data/1_Training_Trait_Data_2014_2021.csv"

# 5. GROT arrays (fixed seeds)
mkdir -p results/cwk/data
export CWM_UPSTREAM="$UP" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
printf "%s\n" GROT_E1o GROT_E1o_rep GROT_E2o GROT_E2o_off GROT_E2o_off_rep GROT_E2o_rep GROT_E2o_weak GROT_E2o_weak_rep | \
  xargs -P 4 -I{} python3 -c "import sys; sys.path[:0]=['experiments','.']; import paper_common as P; P.ensure_data('{}')"

# 6. verify every manifest entry
sha256sum -c --quiet strengthen/FREEZE_MANIFEST_v4_4.txt && echo "restore_env: manifest OK"
