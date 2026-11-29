#!/bin/bash
# [run_queue.sh + a 20 s pause after each job] Run train_arm.sh jobs one after another, each under the shared Epode GPU lock (so the layer_redundancy line can interleave).
# usage: run_queue.sh QUEUE_FILE      lines: NAME ARM_FILE LR STEPS SEED [VAR=value ...]   ('#' = comment)
# a job whose runs/NAME already exists is skipped; writes logs/train_NAME.log and appends to logs/queue_<file>.out
source /opt/pretrain_next/expert_transplant/code/env.sh queue "$@" > /dev/null
Q=$1; OUTQ=$W/logs/queue_$(basename $Q .txt).out
while read -r NAME ARM LR STEPS SEED REST; do
  [ -z "$NAME" ] || [ "${NAME:0:1}" = "#" ] && continue
  [ -e $W/runs/$NAME ] && { echo "$(date -u +%T) skip $NAME" >> $OUTQ; continue; }
  echo "$(date -u +%T) start $NAME" >> $OUTQ
  flock /opt/pretrain_next/.epode_gpu_lock env $REST bash $W/code/train_arm.sh $NAME $W/data/$ARM $LR $STEPS $SEED > $W/logs/train_$NAME.log 2>&1
  echo "$(date -u +%T) end $NAME exit $?" >> $OUTQ
  sleep 20                                   # give the other line a chance at the lock (flock is not FIFO)
done < $Q
echo "$(date -u +%T) QUEUE_DONE" >> $OUTQ
