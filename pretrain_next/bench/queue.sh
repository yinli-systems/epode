#!/bin/bash
# Run bench lines one after another on one GPU. usage: queue.sh GPU FILE   (FILE: one "NAME TR CFG MICRO ACCUM DOM STOP [VAR=VAL ...]" per line)
G=$1; F=$2; B=/opt/pretrain_next/bench
while read -r NAME TR CFG MICRO ACC DOM STOP EXTRA; do
  [ -z "$NAME" ] && continue; case "$NAME" in \#*) continue;; esac
  bash $B/run_bench.sh $NAME $G $TR $CFG $MICRO $ACC $DOM $STOP $EXTRA
  echo "QUEUE_DONE $NAME" >> $B/logs/queue_gpu$G.log
done < $F
echo QUEUE_ALL_DONE >> $B/logs/queue_gpu$G.log
