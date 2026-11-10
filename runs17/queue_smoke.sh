#!/bin/bash
# after this pod's 7B LR check, wait until the other pod is ready too, then run the two-pod smoke together
# usage: queue_smoke.sh <worker> <lr run name>
R=/opt/keyframe-v12-20261106; cd $R; W=$1; N=$2; D=/workspace/keyframe_v12_20261106/outer
until grep -qE "LR7B_DONE|TRAIN_FAILED" runs17/lr7b_$N.out 2>/dev/null; do sleep 30; done
touch $D/smoke17_ready_w$W
until [ -e $D/smoke17_ready_w0 ] && [ -e $D/smoke17_ready_w1 ]; do sleep 5; done
bash runs17/smoke7b.sh $W > runs17/smoke7b.out 2>&1
