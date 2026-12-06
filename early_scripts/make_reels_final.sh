#!/bin/bash
# reels_final/<domain> -> reels_f/<domain> where a filtered copy exists, otherwise reels/<domain>. Source reels stay untouched.
set -eu
R=/opt/keyframe-v12-20261106; cd "$R"
rm -rf reels_final; mkdir reels_final
for d in reels/*/; do n=$(basename "$d"); case $n in _*) continue;; esac
  if [ -d "reels_f/$n" ]; then ln -s "$R/reels_f/$n" "reels_final/$n"; else ln -s "$R/reels/$n" "reels_final/$n"; fi
done
ls -l reels_final | awk 'NR>1{print $9, $11}'
