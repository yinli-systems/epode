#!/bin/bash
# deepopt GPU job wrapper: takes /opt/pretrain_next/.gpu_lock, refuses a foreign GPU process, logs power/clocks/throttle at 500 ms,
# runs code_owner/run_owner_generic.sh with a hard timeout, releases the lock on exit.
# Priority rule (main, 15:05 / 15:55 UTC): flagship (epic15a19) and tokenizer-comparison jobs go first; we treat every other
# flock waiter on the GPU lock (anything that is not a deepopt job) as higher priority: after getting the lock we look for one
# (ps -eww: full command lines) and, if there is one, release at once and retry later (DP_YIELD=0 disables this).
# usage: gpu_job.sh NAME STOP TIMEOUT_S [VAR=VAL ...]   (C config, nominal micro 8 x accum 32 = 1,048,576 tokens/step)
set -u
D=/opt/pretrain_next/epic15a19_20261129/deepopt
N=$1 ST=$2 TO=$3; shift 3
CFG=${DP_CFG:-/opt/pretrain_next/epic15a19_20261129/configs/full_C_d3072_L26_e80x768k2.json}
export DP_YIELD=${DP_YIELD:-1}
while true; do
  flock /opt/pretrain_next/.gpu_lock bash -c '
    D=$1; N=$2; ST=$3; TO=$4; CFG=$5; shift 5
    if [ "$DP_YIELD" = 1 ]; then
      w=$(ps -C flock -ww -o pid=,args= | grep -a "/opt/pretrain_next/.gpu_lock" | grep -a -v "deepopt" | wc -l)
      if [ "$w" -gt 0 ]; then echo "$(date -u +%FT%TZ) other job waiting for the GPU lock ($w), yield $N"; exit 99; fi
    fi
    if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then echo "$(date -u +%FT%TZ) foreign GPU process (another job still on the GPU), release and retry $N"; exit 98; fi
    echo "$(date -u +%FT%TZ) got-lock [epic15a19 deepopt] $N"
    nvidia-smi --query-gpu=timestamp,index,power.draw,clocks.sm,clocks.mem,memory.used,utilization.gpu,temperature.gpu,clocks_event_reasons.sw_power_cap --format=csv,noheader -lms 500 > $D/logs/$N.power.csv 2>&1 & SP=$!
    timeout --kill-after=30s $TO bash $D/code_owner/run_owner_generic.sh $N $CFG 8 32 $ST "$@"; rc=$?
    kill $SP; echo "$(date -u +%FT%TZ) $N rc=$rc release-lock"; exit 0' _ $D $N $ST $TO $CFG "$@"
  rc=$?
  if [ $rc -eq 99 ] || [ $rc -eq 98 ]; then sleep 45; continue; fi
  exit $rc
done
