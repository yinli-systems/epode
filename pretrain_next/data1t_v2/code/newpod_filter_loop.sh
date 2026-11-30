#!/bin/bash
# new pod: per-shard filter_docs instances (v1.2-fast) on norm shards not yet shipped to Epode; claims a shard by touching <shard>.shipped
# (so ship_to_epode skips it). Cores $CORES, nice 19, <= $MAXI instances.
source /opt/fd1t/code/env.sh; CORES=${CORES:-160-167}; MAXI=${MAXI:-7}
while [ ! -f logs/nf_stop ]; do
  for f in norm/*/*/part-*.jsonl.zst; do
    [ -f "$f" ] || continue; g=$(echo $f | cut -d/ -f2); s=$(echo $f | cut -d/ -f3); b=$(basename $f)
    [ -f $f.shipped ] && continue; [ -f clean/$g/$s/$b.fdone ] && continue
    while [ $(pgrep -f "filter_docs.py --in stage/" | wc -l) -ge $((2*MAXI)) ]; do sleep 15; done
    touch $f.shipped; mkdir -p stage/$g/$s/$b; ln -sf /opt/fd1t/$f stage/$g/$s/$b/$b
    nohup nice -n 19 taskset -c $CORES $PY $C/pipeline/filter_docs.py --in stage/$g/$s/$b --out clean/$g/$s --audit audit/$g/$s/filter_shards/$b --procs 1 > logs/nf_${b}.log 2>&1 < /dev/null &
  done
  sleep 60
done
