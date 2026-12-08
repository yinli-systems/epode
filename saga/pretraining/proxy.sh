#!/bin/bash
# Proxy A/B run (0.3B total / ~0.11B active MoE, 1B tokens of the 7B stable mix). usage: proxy.sh <name> [env assignments...]
# Identical seed, data order and schedule across runs; compare held-out BPB (eval_kf12 bpb) at the end.
# 65K / architecture runs: KF_REELS=/opt/data17/sub65 KF_CFG=runs17/cfg_proxy65.json KF_TOK=tok17/bpe65536_r1.json KF_STEPS=3632 [KF_ARCH=gdn|mhc|gdn+mhc] [KF_SEED=n]
R=/opt/keyframe-v12-20261106; cd $R; ulimit -n 524288
NAME=$1; shift; for kv in "$@"; do export "$kv"; done
. $R/mix7b.env
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 KF_FUSED_SWIGLU=1 KF_BF16_RESID=1 KF_PERF17=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}   # pod N has a 13.6-core quota: 128 default threads thrash (3x throttled)
export TORCHINDUCTOR_CACHE_DIR=$R/.ind_proxy_$NAME
PY=/opt/omni-tide-20261102/.venv/bin/python
OUT=runs17/proxy_$NAME; rm -rf $OUT
$PY train_text13.py --out $OUT --reels ${KF_REELS:-$R/reels_7b} --cfg ${KF_CFG:-runs17/cfg_proxy.json} --steps ${KF_STEPS:-3800} --micro 32 --accum 2 \
  --lr ${KF_LR:-2e-3} --emb-lr 3e-4 --router-bias-lr 3e-3 --warmup 200 --decay-steps $(( ${KF_STEPS:-3800} / 5 )) --save-every ${KF_STEPS:-3800} \
  --seed ${KF_SEED:-17} --share-gpu --mix "$KF_MIX" > runs17/proxy_$NAME.log 2>&1 || { echo TRAIN_FAILED; tail -5 runs17/proxy_$NAME.log; exit 1; }
CK=$(ls $OUT/step_*.pt | tail -1)
$PY eval_kf12.py --ckpt $CK --cfg ${KF_CFG:-runs17/cfg_proxy.json} --tokenizer ${KF_TOK:-tok/bpe49152.json} --out runs17/proxy_$NAME.eval.json --tasks mc,bpb --mc 100000 --docs 300 2>&1 | grep -E "^EVAL|Error" | cut -c1-400
echo PROXY_DONE $NAME

