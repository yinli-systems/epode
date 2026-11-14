#!/bin/bash
# Start one worker on mix v9 (run18_v12.sh, written by stage_mix9.sh). Refuses while any other process holds the GPU:
# the trainer exits at start with gpu_busy otherwise (2026-11-14). usage: start_v12.sh <worker 0|1>
W=$1; R=/opt/keyframe-v12-20261106; cd $R
ps -eo args | grep -E "train_text13\.py|runs17/run18|runs17/attach18" | grep -v grep | grep -q . && { echo "REFUSED: trainer, supervisor or attach helper running"; exit 1; }
[ -s runs17/run18_v12.sh ] && [ -s mix7b65_v9.env ] && [ -e /opt/t18/stage_v9/STAGED_OK ] || { echo "REFUSED: stage_mix9.sh has not run here"; exit 1; }
. ./mix7b65_v9.env; for d in $(echo "$KF_MIX,$KF_DECAY_MIX" | tr ',' '\n' | cut -d= -f1 | sort -u); do ls /opt/data17/reels65/$d/*.u16 > /dev/null 2>&1 || { echo "REFUSED: domain $d missing"; exit 1; }; done
ps -eo args | grep -q "[f]ulleval7b.py\|[e]val18.py" && { echo "REFUSED: an eval runs on this pod"; exit 1; }
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "$USED" -lt 2000 ] || { echo "REFUSED: GPU still holds $USED MiB"; exit 1; }
echo "$(date -u +%FT%T) start by hand: run18_v12.sh $W (mix v9; matrix LR 1.0e-3 at 26000 linear to 6e-4 at 57200; 71500 steps)" >> logs/run18.log
ulimit -n 524288; setsid nohup bash runs17/run18_v12.sh $W > /dev/null 2>&1 < /dev/null &
sleep 3; ps -eo pid,args | grep -E "runs17/run18_v12" | grep -v grep | cut -c1-80; echo STARTED worker $W
