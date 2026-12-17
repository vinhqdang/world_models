#!/bin/bash
# Writes strengthen/FREEZE_MANIFEST_v4_3.txt: SHA-256 of every input of the v4.3 confirmatory run (review round 3, B-1):
# the spec and its predecessors, every rule file, the recorded pre-freeze outputs (power checks, logs, synthetic KNCOV check),
# every runner and module, the data (trait.csv, the 24 GROT arrays, CALIBRATION.json, the EC file if present), the package
# versions (ENV_VERSIONS.txt) and the upstream pin (UPSTREAM_PIN.txt). Paths are relative to /home/user/world_models.
# Check: cd /home/user/world_models && sha256sum -c strengthen/FREEZE_MANIFEST_v4_3.txt
set -euo pipefail
cd /home/user/world_models
F=strengthen/FREEZE_MANIFEST_v4_3.txt
EC=strengthen/ext/g2f/6_Training_EC_Data_2014_2021.csv
{
  echo "# FREEZE_MANIFEST for PREREG_v4_3 (generated $(date -u +%FT%TZ) by strengthen/scripts/make_manifest_v4_3.sh)."
  echo "# Check: cd /home/user/world_models && sha256sum -c strengthen/FREEZE_MANIFEST_v4_3.txt"
} > $F.head
files=(
  strengthen/PREREG_v4_3.md strengthen/PREREG_v4_2.md strengthen/REVIEW_prereg_v4_2.md
  strengthen/out_v42_prefreeze/*
  strengthen/out_v42_perm/g2f/*.json
  strengthen/out_v5_gonogo/*
  strengthen/out_v43_prefreeze/KNCOV_RULE_v43.txt strengthen/out_v43_prefreeze/ENV_VERSIONS.txt
  strengthen/out_v43_prefreeze/UPSTREAM_PIN.txt strengthen/out_v43_prefreeze/kncov_synth.log
  strengthen/out_v43_prefreeze/kncov_synth/*.json
  strengthen/scripts/genkd.py strengthen/scripts/test_genkd.py
  strengthen/scripts/decide_v4_2.py strengthen/scripts/test_decide_v4_2.py
  strengthen/scripts/decide_v4_3.py strengthen/scripts/test_decide_v4_3.py
  strengthen/scripts/g2f_core.py strengthen/scripts/g2f_prefreeze_v42.py
  strengthen/scripts/g2f_core_v5.py strengthen/scripts/g2f_geno_thin.py strengthen/scripts/g2f_prefreeze_v5.py
  strengthen/scripts/g2f_prefreeze_v5_summary.py strengthen/scripts/g2f_v5_posthoc_cert.py strengthen/scripts/g2f_v5_preflight_geno.py
  strengthen/scripts/w42_worlds.py strengthen/scripts/w42_w1.py strengthen/scripts/w42_w1_pop.py
  strengthen/scripts/w42_w3synth.py strengthen/scripts/w42_grot.py strengthen/scripts/w42_dm.py strengthen/scripts/w42_cert.py
  strengthen/scripts/w42_g2f.py strengthen/scripts/w42_g2f_analyze.py strengthen/scripts/w42_analyze.py
  strengthen/scripts/w42_merge.py strengthen/scripts/w42_perm_dryrun.py strengthen/scripts/w42_run_all.sh
  strengthen/scripts/w43_kncov.py strengthen/scripts/w43_kncov_synth.py strengthen/scripts/w43_analyze_extra.py
  strengthen/scripts/w43_merge.py strengthen/scripts/w43_run_all.sh
  strengthen/scripts/make_manifest.sh strengthen/scripts/make_manifest_v4_3.sh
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
sha256sum "${files[@]}" > $F.body
cat $F.head $F.body > $F
rm $F.head $F.body
echo "written $F ($(grep -vc '^#' $F) files)"
