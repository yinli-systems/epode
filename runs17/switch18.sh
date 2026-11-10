#!/bin/bash
# One-time switch of a pod that trains alone (KF_SOLO) to sync v6 under the 7-day supervisor (runs17/run18.sh):
# waits for the checkpoint of step S, stops the trainer right after it, starts run18.sh, which resumes from that
# checkpoint and listens for the peer. Nothing is deleted. If the new trainer does not get 20 steps past S within
# 40 minutes, says so (SWITCH_FAIL) and leaves run18.sh to keep trying.
# usage: switch18.sh <worker> <step>       log: logs/switch18.log
R=/opt/keyframe-v12-20261106; cd $R; W=$1; S=$2; CK=runs7b/main/step_$(printf %07d $S).pt; mkdir -p logs
say() { echo "$(date -u +%T) $*" | tee -a logs/switch18.log; }
tpid() { ps -eo pid,comm,args | awk '$2 ~ /^python/ && /out runs7b\/main/ {print $1; exit}'; }
last() { grep '"loss"' runs7b/main/log.jsonl | tail -1 | python3 -c "import sys,json; print(json.loads(sys.stdin.read())['step'])" 2>/dev/null || echo 0; }
until [ -s $CK ]; do sleep 5; done
say "SWITCH_READY checkpoint $CK ($(stat -c %s $CK) bytes), trainer at step $(last)"
p=$(tpid); [ -n "$p" ] && kill $p
for i in $(seq 60); do [ -z "$(tpid)" ] && break; sleep 2; done
[ -n "$(tpid)" ] && { kill -9 $(tpid); sleep 5; }
pkill -f "[k]eep7b.py --run runs7b/main"                    # the launcher starts it again with the sync v6 arguments
NEWER=$(ls runs7b/main/step_*.pt | awk -F'step_|\\.pt' -v s=$S '$2+0 > s')
[ -n "$NEWER" ] && { say "SWITCH_FAIL a checkpoint newer than $S exists: $NEWER"; exit 1; }
for i in $(seq 36); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 5; done
say "SWITCH_STOPPED gpu apps: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ' ')"
nohup setsid bash runs17/run18.sh $W > logs/run18.out 2>&1 < /dev/null &
say "SWITCH_LAUNCHED run18.sh $W"
for i in $(seq 240); do
  sleep 10
  [ "$(last)" -ge $((S + 20)) ] && { say "SWITCH_OK step $(last): $(grep '"loss"' runs7b/main/log.jsonl | tail -1 | cut -c1-150)"; exit 0; }
done
say "SWITCH_FAIL no progress past step $((S + 20)) in 40 min: $(tail -n 3 logs/run18.log | tr '\n' ' ' | cut -c1-300)"; exit 2
