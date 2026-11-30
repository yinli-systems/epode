#!/bin/bash
# filter loop v2 (score-first): pruned web sources are filtered from norm_top/ (top 40% by e5, .pdone), all other sources from norm/.
# per-shard filter_docs instances, claim = <input>.shipped, cores $CORES, nice 19, <= $MAXI instances.
source /opt/fd1t/code/env.sh; CORES=${CORES:-148-157,162-171}; MAXI=${MAXI:-20}; PR=",$(cat code/pruned_sources.txt),"
while [ ! -f logs/nf_stop ]; do
  for f in norm_top/*/*/part-*.jsonl.zst norm/*/*/part-*.jsonl.zst; do
    [ -f "$f" ] || continue; top=$(echo $f | cut -d/ -f1); g=$(echo $f | cut -d/ -f2); s=$(echo $f | cut -d/ -f3); b=$(basename $f)
    if [ $top = norm ] && [[ $PR == *",$s,"* ]]; then continue; fi
    [ $top = norm_top ] && [ ! -f $f.pdone ] && continue
    [ -f $f.shipped ] && continue; [ -f clean/$g/$s/$b.fdone ] && continue; [ $top = norm_top ] && [ -f norm/$g/$s/$b.shipped ] && continue
    while [ $(pgrep -f "filter_docs.py --in stage/" | wc -l) -ge $((2*MAXI)) ]; do sleep 15; done
    touch $f.shipped; mkdir -p stage/$g/$s/$b; ln -sf /opt/fd1t/$f stage/$g/$s/$b/$b
    nohup nice -n 19 taskset -c $CORES $PY $C/pipeline/filter_docs.py --in stage/$g/$s/$b --out clean/$g/$s --audit audit/$g/$s/filter_shards/$b --procs 1 > logs/nf_${b}.log 2>&1 < /dev/null &
  done
  sleep 60
done
