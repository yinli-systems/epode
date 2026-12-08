#!/bin/bash
# DECISION (c): 30-step full-C throughput on the owner + tilemap stack (same recipe as epic15a19 own30_C_m12_tm), vocab changed only.
# Runs/logs go to tokenizer/decision (run_owner_generic.sh copy with RUNS/LOGS repointed). One lock hold per call, <=25 min.
# usage: decision_tp.sh CFGNAME [CFGNAME ...]   (decision/configs/<CFGNAME>.json)
T=/opt/pretrain_next/tokenizer; DD=$T/decision; W=/opt/pretrain_next/epic15a19_20261129
sed -e "s#^RUNS=\$E/runs; LOGS=\$E/logs#RUNS=$DD/runs; LOGS=$DD/logs#" $W/code_owner/run_owner_generic.sh > $DD/run_owner_tok.sh
grep -q "RUNS=$DD/runs" $DD/run_owner_tok.sh || { echo "sed failed"; exit 1; }
SCHED=12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,8,8
flock -o /opt/pretrain_next/.gpu_lock bash -c '
  DD='$DD'; SCHED='$SCHED'; W='$W'
  echo "$(date -u +%FT%TZ) got-lock [tokenizer decision tp] $*"
  for c in "$@"; do
    [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && { echo "foreign GPU, stop"; exit 3; }
    N=tp30_$c; rm -rf $DD/runs/$N
    nvidia-smi --query-gpu=timestamp,index,power.draw,memory.used --format=csv,noheader -lms 2000 > $DD/logs/$N.power.csv 2>&1 3>&- 9>&- & SP=$!; trap "kill $SP 2>/dev/null" EXIT
    timeout --kill-after=30s 660 bash $DD/run_owner_tok.sh $N $DD/configs/$c.json 8 32 30 KF_MICRO_SCHEDULE=$SCHED EPIC15A19_C_TILEMAP=$W/results/tilemap_c/SELECTED_MAP_C.json
    echo "$N rc=$? $(date -u +%FT%TZ)"; kill $SP
  done
  echo "$(date -u +%FT%TZ) release [tokenizer decision tp]"' _ "$@"
