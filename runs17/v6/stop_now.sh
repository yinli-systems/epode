#!/bin/bash
# Stop this pod's supervisor and trainer now (supervisor first, so it does not restart the trainer), and the eval watchers.
cd /opt/keyframe-v12-20261106
for P in $(ps -eo pid,args | grep -E "avg8_watch|fulleval7b.py" | grep -v grep | awk '{print $1}'); do kill $P; done
S=$(ps -eo pid,args | grep -E "runs17/run18" | grep -v grep | awk '{print $1}'); T=$(ps -eo pid,args | grep "train_text13.py" | grep -v grep | awk '{print $1}')
echo "$(date -u +%T) supervisor: $S trainer: $T"; [ -n "$S" ] && kill $S; sleep 2; [ -n "$T" ] && kill $T
for i in $(seq 90); do ps -eo args | grep "train_text13.py" | grep -v grep | grep -q . || break; sleep 2; done
echo "$(date -u +%FT%T) stopped by hand (approved by the user): restart from the averaged model with outer momentum 0.5" >> logs/run18.log
echo "$(date -u +%T) STOPPED; left: $(ps -eo args | grep -E 'train_text13.py|runs17/run18' | grep -v grep | wc -l); GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
