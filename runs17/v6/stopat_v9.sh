#!/bin/bash
# Stop this pod's supervisor, a pending attach helper and the trainer once step_<STEP>.pt is saved and the trainer is past
# it (so no step is lost). The avg8 watcher keeps running. usage: stopat_v9.sh <step>   log: /opt/t18/stopat_v9.log
STEP=$1; R=/opt/keyframe-v12-20261106; cd $R; F=runs7b/main/step_$(printf %07d $STEP).pt
until [ -s $F ] && python3 -c "
import json, sys
rows = [json.loads(l) for l in open('runs7b/main/log.jsonl').read().splitlines()[-20:]]
sys.exit(0 if any('loss' in r and r['step'] > $STEP for r in rows) else 1)"; do sleep 10; done
sleep 15
for pat in "runs17/run18" "runs17/attach18.sh" "train_text13.py"; do
  for p in $(ps -eo pid,args | grep -F "$pat" | grep -v grep | grep -v stopat_v9 | awk '{print $1}'); do kill $p 2>/dev/null; done; sleep 2
done
for i in $(seq 90); do ps -eo args | grep "train_text13.py" | grep -v grep | grep -q . || break; sleep 2; done
echo "$(date -u +%FT%T) stopped by hand after step $STEP: planned pause: score the two-worker mean, then data mix v6 (auto-switch allowed by the user)" >> logs/run18.log
echo "$(date -u +%T) STOPPED after $STEP; left: $(ps -eo args | grep -E 'train_text13.py|runs17/run18|runs17/attach18' | grep -v grep | wc -l); $(ls -la $F | awk '{print $5}') bytes in $F"
