#!/bin/bash
# Continued-training control: x24q itself (24 layers, --init, all tensors trained, plain CE), same data / steps / LR / switches as
# heal.sh. Measures what continued training on sub65 alone costs (x24q is a soup). usage: control_ce.sh NAME LR STEPS
source /opt/pretrain_next/layer_redundancy/code/env.sh control "$@"
NAME=$1; LR=$2; STEPS=$3
cd $R; ulimit -n 524288; . $R/mix7b.env
export KF_FUSED_SWIGLU=1 KF_BF16_RESID=1 KF_PERF17=1 KF_GUARD=5 KF_VAL_EVERY=${VAL:-40} KF_TWIN_EVERY=0
export KF_VAL_EXCLUDE=$W/results/heldout_overlap_v2.json OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
OUT=$W/runs/$NAME; [ -e $OUT ] && { echo "exists: $OUT"; exit 1; }
exec $PY $W/code/train_text13_heal.py --out $OUT --reels /opt/data17/sub65 --cfg /opt/saga_import/x24q/cfg.json --steps $STEPS --micro 4 --accum 16 \
  --lr $LR --warmup 30 --decay-steps $(( STEPS / 5 )) --router-bias-lr 1e-3 --seed 17 --no-save --share-gpu --init $X24Q --emb-lr 0 \
  --save-final $W/ckpt/${NAME}_final.pt --mix "$KF_MIX"
