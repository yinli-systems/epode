#!/bin/bash
# copy_step4000.sh.
# Copies the flagship's step-4000 pair shards (rank0 48.1 GB, rank1 44.8 GB) from /workspace (read only, one stream, health probe first)
# to local /opt for the pair->single conversion. Nothing is written to /workspace.
set -u; S=/workspace/flagship_1t_ckpt/flagship_1t_run; D=/opt/rbias_20261204/pair_step4000; L=/opt/rbias_20261204/copy.log
mkdir -p $D; say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
for r in 0 1; do
  t0=$(date +%s%N); timeout 10 head -c 1M /workspace/AGENTS.md >/dev/null; ms=$(( ($(date +%s%N)-t0)/1000000 ))
  [ $ms -gt 5000 ] && { say "probe slow $ms ms, abort"; exit 1; }
  f=step_0004000.pt.rank$r.pt; t1=$(date +%s); cp $S/$f $D/$f.part && mv $D/$f.part $D/$f
  say "$f rc=$? $(stat -c %s $D/$f 2>/dev/null) bytes $(( $(date +%s)-t1 )) s (probe $ms ms)"
done
say COPY_DONE
