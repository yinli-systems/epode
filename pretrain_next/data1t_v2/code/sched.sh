#!/bin/bash
# sched.sh: run the remaining source queue with at most MAXJ concurrent run_source jobs (each <=16 procs => <=96 python workers incl. others).
# Restart-safe: finished files/shards are skipped by ingest/filter. Queue file: code/queue.txt (SRC GROUP PROCS per line); done list logs/sched.done
cd /opt/fd1t; MAXJ=${MAXJ:-5}; touch logs/sched.done
while read S G P; do
  [ -z "$S" ] && continue; grep -qx "$S" logs/sched.done && continue
  while [ $(pgrep -f "bash /opt/fd1t/code/run_source|bash code/run_source" | wc -l) -ge $MAXJ ]; do sleep 60; done
  echo "$(date -u +%T) start $S"; nohup setsid bash code/run_source3.sh $S $G $P > logs/src_$S.log 2>&1 < /dev/null &
  echo $S >> logs/sched.done; sleep 20
done < code/queue.txt
echo "$(date -u +%T) SCHED_QUEUE_EMPTY"
