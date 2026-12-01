#!/bin/bash
# filter loop v5 (speedup agent 2026-12-01) = newpod_filter_loop4.sh with
#  (1) critical-path order: code/speedup/next_shards_crit.py (FD_FIRST_GROUPS, default en_web, before zh/code/math);
#  (2) correct concurrency: instances = staging dirs stage4/<g>/<s>/<shard> (v4 counted pgrep matches = 3 per instance, so MAXI 14 ran ~9);
#  (3) cores 128-167 (40 CPUs, not overlapping dedup 168-185 / post 200-213 / reels 214-235), MAXI 24 <= cores.
# The filter command line and env (FD_FAST_REP=1 FD_FAST_LID=1) are exactly those of v4 -> identical clean output. .tlock claims as v4.
# 14:25 v5b: MAXI re-read from logs/nf5_maxi (cpu_governor.py) every pass; the governor also re-pins running filters to 128..128+K-1.
# Stop: touch logs/nf5_stop (running filter instances finish on their own).
cd /opt/fd1t; source /opt/fd1t/code/env.sh; export FD_FAST_REP=${FD_FAST_REP:-1} FD_FAST_LID=${FD_FAST_LID:-1} FD_EARLY_TRUNC=${FD_EARLY_TRUNC:-1} FD_LID_THP=${FD_LID_THP:-1}   # v5c 15:40: P3 (7/7) + LID THP (20/20 identical)
CORES=${CORES:-128-167}; MAXI=${MAXI:-24}; export FD_FIRST_GROUPS=${FD_FIRST_GROUPS:-en_web}
ninst() { ls -d stage4/*/*/part-* 2>/dev/null | wc -l; }
while [ ! -f logs/nf5_stop ]; do
  [ -s logs/nf5_maxi ] && MAXI=$(cat logs/nf5_maxi)      # set by code/speedup/cpu_governor.py (GPU-aware CPU budget)
  for f in $($PY code/speedup/next_shards_crit.py $((2*MAXI))); do
    [ -f logs/nf5_stop ] && break
    g=$(echo $f | cut -d/ -f2); s=$(echo $f | cut -d/ -f3); b=$(basename $f)
    [ -f clean/$g/$s/$b.fdone ] && continue
    while [ -s logs/nf5_maxi ] && MAXI=$(cat logs/nf5_maxi); [ $(ninst) -ge $MAXI ]; do sleep 10; [ -f logs/nf5_stop ] && break 2; done
    mkdir $f.tlock 2>/dev/null || continue
    mkdir -p stage4/$g/$s/$b; ln -sf /opt/fd1t/$f stage4/$g/$s/$b/$b
    nohup bash -c "nice -n 19 taskset -c $CORES $PY $C/pipeline/filter_docs.py --in stage4/$g/$s/$b --out clean/$g/$s --audit audit/$g/$s/filter_shards/$b --procs 1 > logs/nf_${b}.log 2>&1; rmdir $f.tlock; rm -rf stage4/$g/$s/$b" > /dev/null 2>&1 < /dev/null &
    echo "$(date -u +%T) start $f" >> logs/nf5.log
  done
  sleep 30
done
echo "$(date -u +%T) nf5 stopped" >> logs/nf5.log
