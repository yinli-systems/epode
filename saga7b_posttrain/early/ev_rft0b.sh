#!/bin/bash
# RFT0 retrain: pack has only 11M tokens -> 150 steps would be ~3.6 epochs (R13-style overfit). Train ~1.5 epochs (60 steps), eval, then release R15.
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT
N=rft0; rm -rf $L/runs/$N; logmd "TRAIN_START $N init=l2_64k steps=60 lr=5e-6 (1.5 epochs of 11M-token pack)"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LC_THETA_G=4000000 LC_SEQ=16384 LC_CKPT=8 $PY_TRAIN $L/code/lc_train.py --kind saga7b --init $L/runs/l2_64k/step_001200.pt --data $L/data/pack_rft0_16k --out $L/runs/$N --steps 60 \
  --micro 1 --accum 16 --lr 5e-6 --emb-lr 3e-6 --warmup 8 --no-reinit-special --val-every 100 --save-every 100000 > $L/logs/train_$N.log 2>&1
CK=$(ls -t $L/runs/$N/step_*.pt 2>/dev/null | head -1)
if [ -n "$CK" ]; then logmd "TRAIN_DONE $N $CK"; rm -rf $L/hfx/$N $L/eval/$N; EV_THETA_G=4000000 EV_MAXSEQ=131072 bash $L/code/ev4.sh $N $CK > $L/logs/ev_$N.log 2>&1; else logmd "TRAIN_FAIL $N"; fi
logmd "R14_GEN_DONE"
