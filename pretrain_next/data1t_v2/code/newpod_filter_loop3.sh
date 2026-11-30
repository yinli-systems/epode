#!/bin/bash
# filter loop v3 (cooperative with antigravity's turbo_clean_decon_loop): claim = atomic `mkdir <norm shard>.tlock` (its convention);
# skip if .tlock exists, .fdone exists, or .shipped (shipped to Epode). The tlock is removed when the filter finishes (success or not),
# exactly like the other loop does. Cores $CORES (never 104-127/216-239), nice 19, <= $MAXI instances. Decon/sig are NOT run here.
source /opt/fd1t/code/env.sh; CORES=${CORES:-138-157,162-171}; MAXI=${MAXI:-28}
while [ ! -f logs/nf_stop ]; do
  for f in norm/*/*/part-*.jsonl.zst; do
    [ -f "$f" ] || continue; g=$(echo $f | cut -d/ -f2); s=$(echo $f | cut -d/ -f3); b=$(basename $f)
    [ -f clean/$g/$s/$b.fdone ] && continue; [ -f $f.shipped ] && continue
    while [ $(pgrep -f "filter_docs.py --in stage3/" | wc -l) -ge $((2*MAXI)) ]; do sleep 15; done
    mkdir $f.tlock 2>/dev/null || continue
    mkdir -p stage3/$g/$s/$b; ln -sf /opt/fd1t/$f stage3/$g/$s/$b/$b
    nohup bash -c "nice -n 19 taskset -c $CORES $PY $C/pipeline/filter_docs.py --in stage3/$g/$s/$b --out clean/$g/$s --audit audit/$g/$s/filter_shards/$b --procs 1 > logs/nf_${b}.log 2>&1; rmdir $f.tlock; rm -rf stage3/$g/$s/$b" > /dev/null 2>&1 < /dev/null &
  done
  sleep 60
done
