#!/bin/bash
# Freeze helper for PREREG_v4_4 (section 13; review round 4, N-2). Does NOT commit or push.
#
#   bash strengthen/scripts/freeze_v4_4.sh            check only (default): reports what would be staged and verifies
#   bash strengthen/scripts/freeze_v4_4.sh --stage    git add -f exactly the manifest's non-local files, the manifest and
#                                                     the LOCAL_ONLY list, then verifies
#
# Verification ("a clean clone verifies", without cloning and without a temporary commit):
#   1. sha256sum -c of FREEZE_MANIFEST_v4_4.txt passes on the working tree;
#   2. every manifest path is EITHER listed in FREEZE_LOCAL_ONLY_v4_4.txt (glob patterns allowed) and then present, untracked
#      and gitignored, OR it is tracked/staged and the blob in the git INDEX has exactly the manifest's SHA-256 (so a commit
#      of the index, cloned, reproduces the manifest for every non-local file);
#   3. every LOCAL_ONLY entry has a reason and instructions, and matches at least one manifest path.
# In check mode, step 2 reports untracked non-local files as "TO STAGE" (and fails) instead of staging them.
set -euo pipefail
cd /home/user/world_models
M=strengthen/FREEZE_MANIFEST_v4_4.txt
L=strengthen/FREEZE_LOCAL_ONLY_v4_4.txt
MODE=${1:-check}
fail=0
sha256sum -c $M --quiet || { echo "FAIL: manifest does not verify on the working tree"; exit 1; }
mapfile -t pats < <(grep -v '^#' $L | grep -v '^\s*$' | cut -d'|' -f1 | sed 's/[[:space:]]*$//')
while IFS='|' read -r p reason how; do
  case "$p" in \#*|"") continue;; esac
  [ -n "${reason// }" ] && [ -n "${how// }" ] || { echo "FAIL: LOCAL_ONLY entry without reason or instructions: $p"; fail=1; }
done < $L
is_local() { local f=$1; for p in "${pats[@]}"; do [[ "$f" == $p ]] && return 0; done; return 1; }
n_track=0; n_local=0; n_stage=0
declare -A used
while read -r h f; do
  [[ "$h" == \#* ]] && continue
  if is_local "$f"; then
    for p in "${pats[@]}"; do [[ "$f" == $p ]] && used["$p"]=1; done
    if git ls-files --error-unmatch "$f" > /dev/null 2>&1; then echo "FAIL: LOCAL_ONLY path is tracked: $f"; fail=1; fi
    git check-ignore -q "$f" || { echo "FAIL: LOCAL_ONLY path is not gitignored: $f"; fail=1; }
    n_local=$((n_local + 1)); continue
  fi
  if ! git ls-files --error-unmatch "$f" > /dev/null 2>&1; then
    if [ "$MODE" = --stage ]; then git add -f -- "$f"; n_stage=$((n_stage + 1))
    else echo "TO STAGE: $f"; n_stage=$((n_stage + 1)); fail=1; continue; fi
  elif [ "$MODE" = --stage ] && [ -n "$(git status --porcelain -- "$f")" ]; then
    git add -f -- "$f"; n_stage=$((n_stage + 1))
  fi
  ih=$(git show ":$f" | sha256sum | cut -d' ' -f1)
  [ "$ih" = "$h" ] || { echo "FAIL: index content of $f differs from the manifest (stage it: --stage)"; fail=1; }
  n_track=$((n_track + 1))
done < $M
for p in "${pats[@]}"; do [ -n "${used[$p]:-}" ] || { echo "FAIL: LOCAL_ONLY entry matches no manifest path: $p"; fail=1; }; done
if [ "$MODE" = --stage ]; then git add -f -- $M $L; fi
for f in $M $L; do
  if ! git ls-files --error-unmatch "$f" > /dev/null 2>&1 || [ "$(git show ":$f" | sha256sum | cut -d' ' -f1)" != "$(sha256sum < "$f" | cut -d' ' -f1)" ]; then
    echo "NOTE: $f is not staged with its current content (--stage does it)"
  fi
done
echo "manifest paths: tracked/staged with matching index content $n_track, local-only $n_local, $([ "$MODE" = --stage ] && echo staged || echo 'to stage') $n_stage"
[ $fail = 0 ] && echo "freeze check: OK" || { echo "freeze check: FAILED"; exit 1; }
