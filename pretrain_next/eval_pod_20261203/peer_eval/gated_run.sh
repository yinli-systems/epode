#!/bin/bash
# gated_run.sh NEED_GB NAME LOGFILE CMD... (peer-eval pod; 2026-12-05 20:30 Dubai): start CMD only through the shared start gate used
# by run_hf_queue3.sh (/opt/peer_eval/hf_start.lock): under the lock wait until the GPU has NEED_GB free, start CMD, keep the lock until
# CMD's log shows a new LOADED line (or 10 min), plus 60 s, then release. Registers a run_share marker (18) while CMD runs so the vLLM
# scheduler counts it. 16:01Z and 16:22Z: launches that bypassed the gate ran the GPU out of memory.
need=$1; name=$2; log=$3; shift 3
cd /opt/peer_eval
free_gb(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | awk '{print int($1/1024)}'; }
# 12-05 22:20: lock file from GATE_LOCK (default the shared one); CMD runs with fd 9 closed so a killed gated_run cannot leave the
# lock held by its child (emo_switch5 did exactly that).
exec 9>${GATE_LOCK:-/opt/peer_eval/hf_start.lock}; flock 9
while [ $(free_gb) -lt $need ]; do sleep 30; done
echo 18 > run_share/$name; echo "$(date -u +%T) start $name (gated, free $(free_gb) GB)" >> logs/run_hf_queue3.log
n0=$(grep -a -c "^LOADED" $log 2>/dev/null); n0=${n0:-0}
"$@" 9>&- >> $log 2>&1 & pid=$!
for i in $(seq 1 120); do [ $(grep -a -c "^LOADED" $log) -gt $n0 ] && break; kill -0 $pid 2>/dev/null || break; sleep 5; done
sleep 60; flock -u 9; exec 9>&-
wait $pid; rc=$?
echo "$(date -u +%T) end $name (gated) rc=$rc groups $(ls results/$name/*.json 2>/dev/null | grep -v bpb.json | wc -l)/23" >> logs/run_hf_queue3.log
rm -f run_share/$name
