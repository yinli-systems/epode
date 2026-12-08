#!/bin/bash
# Full-corpus decontamination scan of every token Saga 7B trained on (2026-11-23, approved), against 428,160 test items of
# 60 benchmark sets (/opt/evals17/decon_all23 = decon + decon18 + decon_extra23). Positive control first passed:
# 300 / 300 planted test items caught, 0 / 300 clean filler documents flagged (decon_ctl23.py).
#   1  /opt/data17/reels65      worker 1's pretraining shard (also the decay data)
#   2  /opt/data17/reels65_w0   worker 0's pretraining shard
#   3  every other domain read by CPT (stable2 / stable3), Mid-1 (mid39), Mid-Math (mid40) and Mid-2 (mid41), deduplicated
#      by resolved path (symlink farm /opt/evals17/scan23_other)
# CPU only, nice 19, 40 workers: the arm-B ablation trains on the GPU of the same pod.
R=/opt/keyframe-v12-20261106; cd $R; D=/opt/evals17/decon_all23; O=/opt/evals17/scan23; mkdir -p $O
PY=/opt/omni-tide-20261102/.venv/bin/python; L=$O/run.log
say() { echo "$(date -u +%T) DECON23 $*" | tee -a $L; }
X=/opt/evals17/scan23_other; rm -rf $X; mkdir -p $X
for cfg in stable2cfg/reels_v11 stable3cfg/reels_v12 mid41cfg/reels_mid41; do
  for d in runs7b/$cfg/*; do r=$(readlink -f $d); case "$r" in /opt/data17/reels65/*|/opt/data17/reels65_w0/*) continue;; esac
    n=$(basename $d); [ -e $X/$n ] && [ "$(readlink -f $X/$n)" != "$r" ] && n=${n}__$(echo $r | md5sum | cut -c1-6); [ -e $X/$n ] || ln -s $r $X/$n; done
done
for cfg in mid39cfg mid40cfg; do for d in $(find runs7b/$cfg -maxdepth 3 -type l -o -maxdepth 3 -type d -name "*" | grep -v "^runs7b/$cfg$"); do
  ls $d/*.u16 >/dev/null 2>&1 || continue; r=$(readlink -f $d); case "$r" in /opt/data17/reels65/*|/opt/data17/reels65_w0/*) continue;; esac
  n=$(basename $d); [ -e $X/$n ] && [ "$(readlink -f $X/$n)" != "$r" ] && n=${n}__$(echo $r | md5sum | cut -c1-6); [ -e $X/$n ] || ln -s $r $X/$n; done; done
say "other domains: $(ls $X | wc -l), $(du -shL $X 2>/dev/null | cut -f1)"
for part in reels65:/opt/data17/reels65 reels65_w0:/opt/data17/reels65_w0 other:$X; do
  name=${part%%:*}; dir=${part#*:}
  nice -n 19 $PY decon_scan18.py --decon $D --reels $dir --out $O/scan_$name.json --workers 40 > $O/scan_$name.log 2>&1
  say "$name rc=$? $(grep -a SCAN18_DONE $O/scan_$name.log | cut -c1-200)"
done
say DECON23_DONE
