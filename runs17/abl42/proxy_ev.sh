#!/bin/bash
# Controlled proxy experiments on the eval pod (RTX PRO 6000, sm_120: FlexAttention instead of FA4), 2026-11-23.
# Same protocol as runs17/proxy.sh (0.3B total / ~0.11B active MoE, sub65 = the 7B stable mix, 3632 steps x 262K tokens,
# WSD with the last 20% decay, seed 17), plus checkpoints every 200 steps over the last 1,000 steps for the averaging study.
# usage: proxy_ev.sh <name> [env assignments...]   (KF_CFG, KF_SEED, KF_LR)
R=/opt/keyframe-v12-20261106; cd $R; ulimit -n 524288
NAME=$1; shift; for kv in "$@"; do export "$kv"; done
. $R/mix7b.env
B=/opt/ev1120/ev1120_bundle
export PYTHONPATH=$R:$B/kfv3:$B/ace PYTHONUNBUFFERED=1 KF_FUSED_SWIGLU=1 KF_BF16_RESID=1 KF_PERF17=1 KF_ATTN=flex
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TORCHINDUCTOR_CACHE_DIR=$R/.ind_proxy_$NAME HF_HOME=/opt/hf17 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
PY=/opt/ev/venv/bin/python; STEPS=${KF_STEPS:-3632}
OUT=runs17/abl42/proxy_$NAME; rm -rf $OUT; mkdir -p $OUT
$PY train_text13.py --out $OUT --reels /opt/data17/sub65 --cfg ${KF_CFG:-runs17/cfg_proxy65.json} --steps $STEPS --micro ${KF_MICRO:-16} --accum ${KF_ACC:-4} \
  --lr ${KF_LR:-3e-3} --emb-lr 3e-4 --router-bias-lr 3e-3 --warmup 200 --decay-steps $(( STEPS / 5 )) --save-every 200 \
  --seed ${KF_SEED:-17} --share-gpu --mix "$KF_MIX" > $OUT/train.log 2>&1 || { echo "PROXY_TRAIN_FAILED $NAME $(tail -3 $OUT/train.log)"; exit 1; }
# keep the last six checkpoints (the averaging study uses the last 1,000 steps)
ls $OUT/step_*.pt | head -n -6 | xargs -r rm -f
CK=$(ls $OUT/step_*.pt | tail -1)
$PY eval_kf12.py --ckpt $CK --cfg ${KF_CFG:-runs17/cfg_proxy65.json} --tokenizer tok17/bpe65536_r1.json --out $OUT/eval_final.json --tasks mc,bpb --mc 100000 --docs 300 2>&1 | grep -E "^EVAL|Error" | cut -c1-300
echo "PROXY_DONE $NAME"
