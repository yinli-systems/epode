#!/bin/bash
# Stop this pod's supervisor, a pending attach helper and the trainer (in that order, so nothing starts the trainer
# again). The avg8 watcher is left running: it waits for checkpoints. Used for the restart with the lower LR.
cd /opt/keyframe-v12-20261106
for pat in "runs17/run18" "runs17/attach18.sh" "train_text13.py"; do
  for p in $(ps -eo pid,args | grep -F "$pat" | grep -v grep | grep -v stop_v7 | awk '{print $1}'); do kill $p 2>/dev/null; done; sleep 2
done
for i in $(seq 90); do ps -eo args | grep "train_text13.py" | grep -v grep | grep -q . || break; sleep 2; done
echo "$(date -u +%FT%T) stopped by hand (start again with a lower LR)" >> logs/run18.log
echo "$(date -u +%T) STOPPED; left: $(ps -eo args | grep -E 'train_text13.py|runs17/run18|runs17/attach18' | grep -v grep | wc -l); GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader); main: $(ls runs7b/main/step_*.pt 2>/dev/null | xargs -n1 basename | tr '\n' ' ')"
