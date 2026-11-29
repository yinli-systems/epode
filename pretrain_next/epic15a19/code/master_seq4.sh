#!/bin/bash
# epic15a19 master sequence 4 (after seq3, PID arg): stable owner-stack throughput, i.e. the winner C on the owner/QuACK stack
# with the faster micro schedule for 120 steps (measured windows 10..120), only if it can finish before the 15:15 UTC cutoff.
# Then valsuite for the LR-sweep endpoints if there is still time. No new experiment is started after 15:15 UTC.
W=/opt/pretrain_next/epic15a19_20261129; SPID=$1; SCHED=${2:-}; CFGC=$W/configs/full_C_d3072_L26_e80x768k2.json
echo "SEQ4_BEGIN $(date -u +%FT%TZ) waiting for seq3 pid $SPID sched=$SCHED"
while kill -0 $SPID 2>/dev/null; do sleep 20; done
left(){ echo $(( $(date -u -d 'today 15:15' +%s) - $(date -u +%s) )); }
if [ $(left) -gt 1100 ]; then
  EXTRA=(); [ -n "$SCHED" ] && EXTRA=(KF_MICRO_SCHEDULE=$SCHED)
  flock /opt/pretrain_next/.gpu_lock bash -c '
    W=/opt/pretrain_next/epic15a19_20261129; CFG=$1; shift
    [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && { echo "foreign GPU, skip own120"; exit 3; }
    echo "$(date -u +%FT%TZ) got-lock [epic15a19 owner] own120_C"
    nvidia-smi --query-gpu=timestamp,index,power.draw,memory.used,utilization.gpu,clocks.sm --format=csv,noheader -lms 2000 > $W/logs/own120_C.power.csv 2>&1 & SP=$!
    timeout --kill-after=30s 1000 bash $W/code_owner/run_owner_generic.sh own120_C $CFG 8 32 120 "$@"; echo "own120_C rc=$? $(date -u +%FT%TZ)"
    kill $SP' _ $CFGC "${EXTRA[@]}"
else echo "skip own120_C: only $(left) s before cutoff"; fi
if [ $(left) -gt 900 ] && [ -n "${VALSUITE_RUNS:-}" ]; then bash $W/code/score_valsuite.sh $VALSUITE_RUNS; else echo "skip valsuite px2 ($(left) s left)"; fi
echo "SEQ4_END $(date -u +%FT%TZ)"
