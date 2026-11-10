#!/bin/bash
# Full-shape 7B LR check (kf7b_cfg, 49K data of the 7B stable mix): 800 steps = 0.84B tokens, warmup 150, decay 160,
# same seed and data order for every LR; compare final loss and held-out BPB. Also the first full-shape smoke test.
# usage: lr7b.sh <name> <lr>
R=/opt/keyframe-v12-20261106; cd $R; ulimit -n 524288
NAME=$1; LR=$2; . $R/mix7b.env
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 KF_FUSED_SWIGLU=1 KF_BF16_RESID=1 KF_PERF17=1 OMP_NUM_THREADS=8
export TORCHINDUCTOR_CACHE_DIR=$R/.inductor7b
PY=/opt/omni-tide-20261102/.venv/bin/python; OUT=runs17/lr7b_$NAME; rm -rf $OUT
$PY train_text13.py --out $OUT --reels $R/reels_7b --cfg $R/${KF_CFG:-kf7b_cfg.json} --steps 800 --micro 16 --accum 16 --lr $LR --emb-lr 3e-4 \
  --router-bias-lr 3e-3 --warmup 150 --decay-steps 160 --save-every 800 --seed 17 --mix "$($PY mix13.py $R/reels_7b "$KF_MIX")" > runs17/lr7b_$NAME.log 2>&1 \
  || { echo TRAIN_FAILED; tail -5 runs17/lr7b_$NAME.log; exit 1; }
$PY eval_kf12.py --ckpt $OUT/step_0000800.pt --cfg $R/${KF_CFG:-kf7b_cfg.json} --tokenizer tok/bpe49152.json --out runs17/lr7b_$NAME.eval.json --tasks mc,bpb --mc 2000 --docs 300 2>&1 | grep -E "^EVAL|Error" | cut -c1-500
echo LR7B_DONE $NAME
