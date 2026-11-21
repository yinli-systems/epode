#!/bin/bash
# Copies the five checked release folders from the eval pod's local disk to the shared volume for the upload on pod M,
# with an md5 list (MD5SUMS, paths relative to the destination) that hf_release.py verifies file by file.
# Text files are scanned for secrets first (token patterns, private keys); any hit stops the copy.
# usage: stage_ws.sh   (on the RTX PRO 6000 pod, after PARITY3_DONE)
set -euo pipefail
S=/opt/rel; D=/workspace/epode_hf/release_1121
grep -q PARITY3_DONE $S/score.log
if grep -rIlE 'hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|glpat-[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9]{32,}|BEGIN [A-Z ]*PRIVATE KEY|AKIA[0-9A-Z]{16}' \
     $S/note $S/verse $S/verse_pt24000 $S/canto $S/canto_e06 --include='*.py' --include='*.json' --include='*.md'; then
  echo SECRET_SCAN_HIT; exit 1
fi
echo SECRET_SCAN_CLEAN
mkdir -p $D
for d in note verse verse_pt24000 canto canto_e06; do
  [ -e $D/$d ] && { echo "exists: $D/$d (new name needed)"; exit 1; }
  cp -r $S/$d $D/$d
done
cd $S && find note verse verse_pt24000 canto canto_e06 -type f | sort | xargs md5sum > /tmp/MD5SUMS.src
cd $D && find note verse verse_pt24000 canto canto_e06 -type f | sort | xargs md5sum > MD5SUMS
cmp /tmp/MD5SUMS.src $D/MD5SUMS && echo "STAGE_OK $(wc -l < $D/MD5SUMS) files, $(du -sh $D | cut -f1)"
