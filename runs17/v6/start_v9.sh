#!/bin/bash
# Start one worker on mix v6 with sync overlap 24 (run18_v9.sh, written by stage_mix6.sh). usage: start_v9.sh <worker 0|1>
W=$1; R=/opt/keyframe-v12-20261106; cd $R
ps -eo args | grep -E "train_text13\.py|runs17/run18|runs17/attach18" | grep -v grep | grep -q . && { echo "REFUSED: trainer, supervisor or attach helper running"; exit 1; }
[ -s runs17/run18_v9.sh ] && [ -s mix7b65_v6.env ] || { echo "REFUSED: stage_mix6.sh has not run here"; exit 1; }
. ./mix7b65_v6.env; for d in $(echo "$KF_MIX,$KF_DECAY_MIX" | tr ',' '\n' | cut -d= -f1 | sort -u); do ls /opt/data17/reels65/$d/*.u16 > /dev/null 2>&1 || { echo "REFUSED: domain $d missing"; exit 1; }; done
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "$USED" -lt 30000 ] || { echo "REFUSED: GPU still holds $USED MiB"; exit 1; }
echo "$(date -u +%FT%T) start by hand: run18_v9.sh $W (mix v6, sync 50/24; outer momentum 0.5; matrix LR 1.8e-3 at 16500 linear to 6e-4 at 76800)" >> logs/run18.log
ulimit -n 524288; setsid nohup bash runs17/run18_v9.sh $W > /dev/null 2>&1 < /dev/null &
sleep 3; ps -eo pid,args | grep -E "runs17/run18_v9" | grep -v grep | cut -c1-80; echo STARTED worker $W
