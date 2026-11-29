#!/bin/bash
# deepopt: run a short GPU command (unit test / micro-benchmark) under /opt/pretrain_next/.gpu_lock with the same flagship-first
# yield rule as gpu_job.sh. usage: gpu_run.sh NAME TIMEOUT_S CMD...   (stdout/stderr -> deepopt/logs/NAME.log)
set -u
D=/opt/pretrain_next/epic15a19_20261129/deepopt
N=$1 TO=$2; shift 2
export DP_YIELD=${DP_YIELD:-1}
while true; do
  flock /opt/pretrain_next/.gpu_lock bash -c '
    D=$1; N=$2; TO=$3; shift 3
    if [ "$DP_YIELD" = 1 ]; then
      w=$(ps -C flock -ww -o pid=,args= | grep -a "/opt/pretrain_next/.gpu_lock" | grep -a -v "deepopt" | wc -l)
      if [ "$w" -gt 0 ]; then echo "$(date -u +%FT%TZ) other job waiting for the GPU lock ($w), yield $N"; exit 99; fi
    fi
    if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then echo "$(date -u +%FT%TZ) foreign GPU process (another job still on the GPU), release and retry $N"; exit 98; fi
    echo "$(date -u +%FT%TZ) got-lock [epic15a19 deepopt unit] $N"
    timeout --kill-after=20s $TO "$@" > $D/logs/$N.log 2>&1; rc=$?
    echo "$(date -u +%FT%TZ) $N rc=$rc release-lock"; exit 0' _ $D $N $TO "$@"
  rc=$?
  if [ $rc -eq 99 ] || [ $rc -eq 98 ]; then sleep 30; continue; fi
  exit $rc
done
