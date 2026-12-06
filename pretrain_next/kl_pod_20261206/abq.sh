#!/bin/bash
# abq.sh (pod kl; main 12-07 00:50 Dubai): lossless-knob A/B queue, each 5 steps from 16000 with phase timing (same rows as the gate).
cd /opt/kl
run(){ TAG=_ab_$1 PSTOP=16005 OVERRIDES="KF_TIMING_AT=16002 $2" bash run_kl.sh prof > ab_$1.out 2>&1; echo "$(date -u +%T) $1 done: $(grep -c step_audit run_prof_ab_$1/log.jsonl 2>/dev/null) steps; $(grep -E 'OutOfMemory|Traceback' run_prof_ab_$1.log | head -1 | cut -c1-120)" >> abq.log; }
run ce32k "EXTREME_CE_CHUNK_M16=32768"
run fa2cta "FA_DISABLE_2CTA=0"
run norecomp "KF_FP8_BWD_RECOMPUTE=0"
run off12 "EXTREME_OFFLOAD_3D_MASTERS=12"
echo "$(date -u +%T) ABQ_DONE" >> abq.log
