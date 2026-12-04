#!/bin/bash
# fetch_saga_x24q.sh:
# copy Saga's final base soup x24q (fp16 eval export, 14.1 GB) from /workspace (read only, probe first) to /opt and check its md5.
set -u; S=/workspace/kf_eval41; D=/opt/flag_eval/ckpt; L=/opt/flag_eval/results/saga_x24q_fetch.log
t0=$(date +%s%N); timeout 10 head -c 1M /workspace/AGENTS.md >/dev/null; ms=$(( ($(date +%s%N)-t0)/1000000 ))
[ $ms -gt 5000 ] && { echo "$(date -u +%T) probe slow $ms ms, abort" >> $L; exit 1; }
cp $S/x24q.f16.pt $D/saga_x24q.f16.pt.part && mv $D/saga_x24q.f16.pt.part $D/saga_x24q.f16.pt
want=$(cut -d' ' -f1 $S/x24q.f16.pt.md5); got=$(md5sum $D/saga_x24q.f16.pt | cut -d' ' -f1)
echo "$(date -u +%T) copied (probe $ms ms) md5 want $want got $got $([ "$want" = "$got" ] && echo MD5_OK || echo MD5_BAD)" >> $L
