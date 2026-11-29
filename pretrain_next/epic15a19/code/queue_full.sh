#!/bin/bash
# epic15a19 full-size job under the GPU lock (one segment per lock). Power sampled every 2 s.
# usage: queue_full.sh NAME CFG MICRO ACCUM STOP TIMEOUT [VAR=VAL ...]   (VARs passed to run_full.sh)
W=/opt/pretrain_next/epic15a19_20261129
NAME=$1; shift
while true; do
  flock /opt/pretrain_next/.gpu_lock bash -c '
    W=/opt/pretrain_next/epic15a19_20261129; NAME=$1; CFG=$2; MI=$3; AC=$4; ST=$5; TO=$6; shift 6
    if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then echo "$(date -u +%FT%TZ) foreign GPU process, releasing"; exit 3; fi
    echo "$(date -u +%FT%TZ) got-lock [epic15a19 full] $NAME stop=$ST $*"
    nvidia-smi --query-gpu=timestamp,index,power.draw,memory.used,utilization.gpu,clocks.sm --format=csv,noheader -lms 2000 >> $W/logs/$NAME.power.csv 2>&1 & SP=$!
    timeout --kill-after=30s $TO bash $W/code/run_full.sh $NAME $CFG $MI $AC $ST "$@"; rc=$?
    kill $SP; echo "$(date -u +%FT%TZ) release $NAME rc=$rc"' _ "$NAME" "$@"
  [ $? -eq 3 ] && { sleep 120; continue; }
  break
done
