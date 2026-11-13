#!/bin/bash
# Start one worker with the lower LR: matrix LR 1.8e-3 at step 16,500 (was 2.34e-3),
# falling linearly to 6e-4 at step 76,800 as before; everything else as run18_v6.sh (outer momentum 0.5, sync 50/12,
# mix v4). run18_v7.sh is written here as a new file; run18_v6.sh is not touched. usage: start_v7.sh <worker 0|1>
W=$1; R=/opt/keyframe-v12-20261106; cd $R
ps -eo args | grep -E "train_text13\.py|runs17/run18|runs17/attach18" | grep -v grep | grep -q . && { echo "REFUSED: trainer, supervisor or attach helper running"; exit 1; }
sed -e 's/KF_LR=2.4e-3 /KF_LR=1.8e-3 /' -e 's/KF_ANNEAL_START=14500 /KF_ANNEAL_START=16500 /' \
    -e '2s/.*/# From the second restart of 2026-11-13: as run18_v6.sh (outer momentum 0.5, gain 1.4), with the matrix LR lowered to 1.8e-3 at step 16,500 (was 2.34e-3 there), linear to 6e-4 at step 76,800./' runs17/run18_v6.sh > runs17/run18_v7.sh
bash -n runs17/run18_v7.sh && [ "$(grep -c 'KF_LR=1.8e-3 KF_FLAT_LR=3e-4 KF_ANNEAL_START=16500 KF_ANNEAL_TO=6e-4' runs17/run18_v7.sh)" = 1 ] && [ "$(grep -c 'KF_OUTER_LR=0.7 KF_OUTER_MOM=0.5' runs17/run18_v7.sh)" = 1 ] || { echo "REFUSED: run18_v7.sh is not as expected"; exit 1; }
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "$USED" -lt 2000 ] || { echo "REFUSED: GPU still holds $USED MiB"; exit 1; }
echo "$(date -u +%FT%T) start by hand: run18_v7.sh $W (matrix LR 1.8e-3 at step 16500, linear to 6e-4 at 76800; outer momentum 0.5; sync 50/12, mix v4)" >> logs/run18.log
ulimit -n 524288; setsid nohup bash runs17/run18_v7.sh $W > /dev/null 2>&1 < /dev/null &
sleep 3; ps -eo pid,args | grep -E "runs17/run18_v7" | grep -v grep | cut -c1-80; echo STARTED worker $W
