#!/bin/bash
# filter loop v4 ( 2026-11-30): accepted sources only, value-priority round-robin (code/next_shards.py), .tlock claim,
# optional v1.3-fast switches via FD_FAST_REP / FD_FAST_LID (exported by the caller). Cores $CORES, nice 19, <= $MAXI instances.
cd /opt/fd1t; source /opt/fd1t/code/env.sh; CORES=${CORES:-128-199}; MAXI=${MAXI:-32}
while [ ! -f logs/nf4_stop ]; do
  for f in $($PY code/next_shards.py $((2*MAXI))); do
    [ -f logs/nf4_stop ] && break
    g=$(echo $f | cut -d/ -f2); s=$(echo $f | cut -d/ -f3); b=$(basename $f)
    [ -f clean/$g/$s/$b.fdone ] && continue
    while [ $(pgrep -f "filter_docs.py --in stage4/" | wc -l) -ge $((2*MAXI)) ]; do sleep 10; done
    mkdir $f.tlock 2>/dev/null || continue
    mkdir -p stage4/$g/$s/$b; ln -sf /opt/fd1t/$f stage4/$g/$s/$b/$b
    nohup bash -c "nice -n 19 taskset -c $CORES $PY $C/pipeline/filter_docs.py --in stage4/$g/$s/$b --out clean/$g/$s --audit audit/$g/$s/filter_shards/$b --procs 1 > logs/nf_${b}.log 2>&1; rmdir $f.tlock; rm -rf stage4/$g/$s/$b" > /dev/null 2>&1 < /dev/null &
  done
  sleep 30
done
