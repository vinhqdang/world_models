#!/bin/bash
# Writes strengthen/FREEZE_MANIFEST.txt: SHA-256 of the spec, every runner and every module the confirmatory study imports.
# Paths are relative to /home/user/world_models so that `sha256sum -c` works from there (w42_run_all.sh step 0b).
set -euo pipefail
cd /home/user/world_models
F=strengthen/FREEZE_MANIFEST.txt
{
  echo "# FREEZE_MANIFEST for PREREG_v4_2 (generated $(date -u +%FT%TZ) by strengthen/scripts/make_manifest.sh)."
  echo "# Check: cd /home/user/world_models && sha256sum -c strengthen/FREEZE_MANIFEST.txt"
} > $F.head
sha256sum \
  strengthen/PREREG_v4_2.md \
  strengthen/out_v42_prefreeze/POWER_RULE_v42_written_before_running.txt \
  strengthen/scripts/genkd.py strengthen/scripts/test_genkd.py \
  strengthen/scripts/decide_v4_2.py strengthen/scripts/test_decide_v4_2.py \
  strengthen/scripts/g2f_core.py strengthen/scripts/g2f_prefreeze_v42.py \
  strengthen/scripts/w42_worlds.py strengthen/scripts/w42_w1.py strengthen/scripts/w42_w1_pop.py \
  strengthen/scripts/w42_w3synth.py strengthen/scripts/w42_grot.py strengthen/scripts/w42_dm.py strengthen/scripts/w42_cert.py \
  strengthen/scripts/w42_g2f.py strengthen/scripts/w42_g2f_analyze.py strengthen/scripts/w42_analyze.py \
  strengthen/scripts/w42_merge.py strengthen/scripts/w42_perm_dryrun.py strengthen/scripts/w42_run_all.sh \
  strengthen/scripts/make_manifest.sh \
  strengthen/scripts/bounds.py strengthen/scripts/w3_unit.py \
  cwk/*.py \
  experiments/paper_common.py \
  strengthen/ext/g2f/trait.csv > $F.body
cat $F.head $F.body > $F
rm $F.head $F.body
echo "written $F ($(grep -vc '^#' $F) files)"
