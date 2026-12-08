#!/bin/bash
# Controlled proxy experiments on pod M (B300, FA4), 2026-11-23 (moved from the eval pod, which is being stopped).
# Protocol of runs17/proxy.sh: 0.3B total / ~0.11B active MoE (cfg_proxy65.json), sub65 = the 7B stable mix,
# 3632 steps x 262K tokens (0.95B), WSD with the last 20% decay, LR 3e-3, seed 17. Checkpoints every 200 steps; only the
# last six (the last 1,000 steps, used by the weight-averaging study) are kept while training, for M's disk.
# usage: proxy_m.sh <name> [env assignments...]   (KF_CFG, KF_SEED, KF_LR)
R=/opt/keyframe-v12-20261106; cd $R; ulimit -n 524288
NAME=$1; shift; for kv in "$@"; do export "$kv"; done
. $R/mix7b.env
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 KF_FUSED_SWIGLU=1 KF_BF16_RESID=1 KF_PERF17=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TORCHINDUCTOR_CACHE_DIR=$R/.ind_proxy_$NAME HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
PY=/opt/omni-tide-20261102/.venv/bin/python; STEPS=${KF_STEPS:-3632}
OUT=runs17/abl42/proxy_$NAME; rm -rf $OUT; mkdir -p $OUT
( while true; do ls $OUT/step_*.pt 2>/dev/null | head -n -6 | xargs -r rm -f; sleep 60; done ) & PR=$!
$PY train_text13.py --out $OUT --reels /opt/data17/sub65 --cfg ${KF_CFG:-runs17/cfg_proxy65.json} --steps $STEPS --micro 32 --accum 2 \
  --lr ${KF_LR:-3e-3} --emb-lr 3e-4 --router-bias-lr 3e-3 --warmup 200 --decay-steps $(( STEPS / 5 )) --save-every 200 \
  --seed ${KF_SEED:-17} --mix "$KF_MIX" > $OUT/train.log 2>&1; rc=$?
kill $PR; ls $OUT/step_*.pt | head -n -6 | xargs -r rm -f
[ $rc = 0 ] || { echo "PROXY_TRAIN_FAILED $NAME $(tail -3 $OUT/train.log)"; exit 1; }
CK=$(ls $OUT/step_*.pt | tail -1)
$PY eval_kf12.py --ckpt $CK --cfg ${KF_CFG:-runs17/cfg_proxy65.json} --tokenizer tok17/bpe65536_r1.json --out $OUT/eval_final.json --tasks mc,bpb --mc 100000 --docs 300 2>&1 | grep -E "^EVAL|Error" | cut -c1-300
echo "PROXY_DONE $NAME"
