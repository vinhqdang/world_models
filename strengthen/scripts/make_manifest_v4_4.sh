#!/bin/bash
# Writes strengthen/FREEZE_MANIFEST_v4_4.txt: SHA-256 of every input of the v4.4 confirmatory run: the spec and its
# predecessors and reviews, the proof review, every rule file, every recorded pre-freeze output (v4.2, v5, v4.3, v4.4), every
# runner, module and test, the data (trait.csv, the 24 GROT arrays, CALIBRATION.json, the EC file if present), the
# environment records (ENV_VERSIONS.txt, ENV_BUILD.txt, ENV_CPU.txt) and the upstream pin. Paths relative to the repo root.
# Check: cd /home/user/world_models && sha256sum -c strengthen/FREEZE_MANIFEST_v4_4.txt
# Tracked vs local-only: strengthen/FREEZE_LOCAL_ONLY_v4_4.txt; staging and the clean-clone check: freeze_v4_4.sh.
set -euo pipefail
cd /home/user/world_models
F=strengthen/FREEZE_MANIFEST_v4_4.txt
EC=strengthen/ext/g2f/6_Training_EC_Data_2014_2021.csv
files=(
  strengthen/PREREG_v4_4.md strengthen/PREREG_v4_3.md strengthen/PREREG_v4_2.md
  strengthen/REVIEW_prereg_v4_2.md strengthen/REVIEW_prereg_v4_3.md strengthen/REVIEW_prereg_v4_4.md strengthen/PROOF_REVIEW.md
  strengthen/FREEZE_LOCAL_ONLY_v4_4.txt
  strengthen/out_v42_prefreeze/*
  strengthen/out_v42_perm/g2f/*.json
  strengthen/out_v5_gonogo/*
  strengthen/out_v43_prefreeze/KNCOV_RULE_v43.txt strengthen/out_v43_prefreeze/ENV_VERSIONS.txt
  strengthen/out_v43_prefreeze/UPSTREAM_PIN.txt strengthen/out_v43_prefreeze/kncov_synth.log
  strengthen/out_v43_prefreeze/kncov_synth/*.json
  strengthen/out_v44_prefreeze/TRU_RULE_v44.txt
  strengthen/out_v44_prefreeze/ENV_VERSIONS.txt strengthen/out_v44_prefreeze/ENV_BUILD.txt strengthen/out_v44_prefreeze/ENV_CPU.txt
  strengthen/out_v44_prefreeze/UPSTREAM_PIN.txt
  strengthen/out_v44_prefreeze/tru_synth.log strengthen/out_v44_prefreeze/tru_synth/*.json
  strengthen/out_v44_prefreeze/w1pop_pilot.log strengthen/out_v44_prefreeze/w1pop_pilot/*.json
  strengthen/out_v44_prefreeze/scale_timing.log strengthen/out_v44_prefreeze/scale_timing/*.json
  strengthen/scripts/genkd.py strengthen/scripts/test_genkd.py
  strengthen/scripts/decide_v4_2.py strengthen/scripts/test_decide_v4_2.py
  strengthen/scripts/decide_v4_3.py strengthen/scripts/test_decide_v4_3.py
  strengthen/scripts/decide_v4_4.py strengthen/scripts/test_decide_v4_4.py
  strengthen/scripts/g2f_core.py strengthen/scripts/g2f_prefreeze_v42.py
  strengthen/scripts/g2f_core_v5.py strengthen/scripts/g2f_geno_thin.py strengthen/scripts/g2f_prefreeze_v5.py
  strengthen/scripts/g2f_prefreeze_v5_summary.py strengthen/scripts/g2f_v5_posthoc_cert.py strengthen/scripts/g2f_v5_preflight_geno.py
  strengthen/scripts/w42_worlds.py strengthen/scripts/w42_w1.py strengthen/scripts/w42_w1_pop.py
  strengthen/scripts/w42_w3synth.py strengthen/scripts/w42_grot.py strengthen/scripts/w42_dm.py strengthen/scripts/w42_cert.py
  strengthen/scripts/w42_g2f.py strengthen/scripts/w42_g2f_analyze.py strengthen/scripts/w42_analyze.py
  strengthen/scripts/w42_merge.py strengthen/scripts/w42_perm_dryrun.py strengthen/scripts/w42_run_all.sh
  strengthen/scripts/w43_kncov.py strengthen/scripts/w43_kncov_synth.py strengthen/scripts/w43_analyze_extra.py
  strengthen/scripts/w43_merge.py strengthen/scripts/w43_run_all.sh
  strengthen/scripts/w44_w1_pop.py strengthen/scripts/w44_tru.py strengthen/scripts/w44_tru_synth.py
  strengthen/scripts/w44_scale.py strengthen/scripts/w44_analyze_extra.py strengthen/scripts/w44_merge.py
  strengthen/scripts/w44_env_build.py strengthen/scripts/w44_run_all.sh
  strengthen/scripts/make_manifest.sh strengthen/scripts/make_manifest_v4_3.sh strengthen/scripts/make_manifest_v4_4.sh
  strengthen/scripts/freeze_v4_4.sh
  strengthen/scripts/bounds.py strengthen/scripts/w3_unit.py
  cwk/*.py
  experiments/paper_common.py
  strengthen/ext/g2f/trait.csv
  results/cwk/CALIBRATION.json
  results/cwk/data/GROT_*.npz
)
[ -e "$EC" ] && files+=("$EC")
n_grot=$(ls results/cwk/data/GROT_*.npz | wc -l)
[ "$n_grot" = 24 ] || { echo "expected 24 GROT arrays, found $n_grot"; exit 1; }
for f in "${files[@]}"; do [ -e "$f" ] || { echo "missing: $f"; exit 1; }; done
{
  echo "# FREEZE_MANIFEST for PREREG_v4_4 (generated $(date -u +%FT%TZ) by strengthen/scripts/make_manifest_v4_4.sh)."
  echo "# Check: cd /home/user/world_models && sha256sum -c strengthen/FREEZE_MANIFEST_v4_4.txt"
  sha256sum "${files[@]}"
} > $F.tmp
mv $F.tmp $F
echo "written $F ($(grep -vc '^#' $F) files)"
