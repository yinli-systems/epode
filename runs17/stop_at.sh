#!/bin/bash
# Stop this pod's supervisor and trainer once step_<STEP>.pt is saved and the trainer is past it; stop evaluation jobs too.
STEP=$1; R=/opt/keyframe-v12-20261106; cd $R; F=runs7b/main/step_$(printf %07d $STEP).pt
until [ -s $F ] && python3 -c "
import json, sys
rows = [json.loads(l) for l in open('runs7b/main/log.jsonl').read().splitlines()[-20:]]
sys.exit(0 if any('loss' in r and r['step'] > $STEP for r in rows) else 1)"; do sleep 15; done
sleep 20
for P in $(ps -eo pid,args | grep -E "avg8_watch|arc_inv.sh|fulleval7b.py" | grep -v grep | awk '{print $1}'); do kill $P; done
S=$(ps -eo pid,args | grep -E "runs17/run18" | grep -v grep | awk '{print $1}'); T=$(ps -eo pid,args | grep "train_text13.py" | grep -v grep | awk '{print $1}')
echo "$(date -u +%T) supervisor: $S trainer: $T"; [ -n "$S" ] && kill $S; sleep 2; [ -n "$T" ] && kill $T
for i in $(seq 60); do ps -eo args | grep "train_text13.py" | grep -v grep | grep -q . || break; sleep 2; done
echo "$(date -u +%FT%T) stopped by hand after step $STEP: switch to data mix v4 (approved by the user)" >> logs/run18.log
echo "$(date -u +%T) STOPPED; left: $(ps -eo args | grep -E 'train_text13.py|runs17/run18' | grep -v grep | wc -l); $(ls -la $F | awk '{print $5}') bytes in $F"
