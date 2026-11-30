#!/bin/bash
# start a generic-stack validation run on the new pod, detached (setsid nohup), under the GPU lock.
# usage: launch_rb.sh NAME STOP [REELS]     e.g. launch_rb.sh rb_smoke30_C 30 ; launch_rb.sh rb_tp120_C 120
W=/opt/pretrain_next/epic15a19_20261129; N=$1; S=$2; RE=${3:-/opt/pretrain_next/bench/reels}
cd $W; setsid nohup flock /opt/pretrain_next/.gpu_lock bash code/run_full.sh $N $W/configs/full_C_d3072_L26_e80x768k2.json 8 32 $S REELS=$RE \
   > /opt/pretrain_next/rebuild_logs/$N.out 2>&1 < /dev/null &
echo "launched $N stop=$S reels=$RE"
