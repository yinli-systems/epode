#!/bin/bash
# Start one worker of the 7B run from the averaged checkpoint with outer momentum 0.5 (2026-11-13). usage: start_v6.sh <worker 0|1>
# Refuses to start if a trainer or supervisor is alive, if the new reels are missing, or if evals still hold the GPU.
W=$1; R=/opt/keyframe-v12-20261106; cd $R
ps -eo args | grep -E "train_text13\.py|runs17/run18" | grep -v grep | grep -q . && { echo "REFUSED: trainer or supervisor already running"; exit 1; }
. ./mix7b65_v4.env; for d in $(echo "$KF_MIX,$KF_DECAY_MIX" | tr ',' '\n' | cut -d= -f1 | sort -u); do ls /opt/data17/reels65/$d/*.u16 > /dev/null 2>&1 || { echo "REFUSED: domain $d missing"; exit 1; }; done
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "$USED" -lt 2000 ] || { echo "REFUSED: GPU still holds $USED MiB"; exit 1; }
python3 - <<'PY' || exit 1
import json, time, glob, sys
for f in sorted(glob.glob('/opt/outer18/hb_w*.json')):
    age = time.time() - json.load(open(f))['time']; print(f, 'age', round(age), 's')
PY
echo "$(date -u +%FT%T) start by hand: run18_v6.sh $W (from the averaged model of steps 15500+16000+16500; outer momentum 0.5, gain 1.4; sync 50/12, mix v4, LR schedule unchanged)" >> logs/run18.log
ulimit -n 524288; setsid nohup bash runs17/run18_v6.sh $W > /dev/null 2>&1 < /dev/null &
sleep 3; ps -eo pid,args | grep -E "runs17/run18_v6" | grep -v grep | cut -c1-80; echo STARTED worker $W
