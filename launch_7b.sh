#!/bin/bash
# Keyframe 7B MoE pretraining from scratch on two DiLoCo workers (pod B = worker 0, pod A = worker 1), whole model per GPU.
# Model: kf7b_cfg.json (d2048, 24 layers, 44 experts x ff1024 top-4 + shared ff2048, GQA 16/4, window 1024 + global
# every 4, tied 49K embedding): 7.15B total, 1.36B active with head (plan7b.py).
# Before the first launch:
#   1. bench_moe7b.py on one GPU: pick the expert shape and the speed switches below from measured tok/s and MFU, and
#      check full-depth memory at the chosen micro (--full-memory).
#   2. a short LR check (KF_STEPS=2000 KF_LR=8e-4 / 1.2e-3 / 1.6e-3, compare loss at step 2000).
#   3. KF_MIX_ENV: the 7B data mix (KF_MIX for the stable phase, KF_DECAY_MIX for the last 20%) built only from domains
#      that passed the judge16 audit; reels are linked into $R/reels_7b from the same roots the E06 mix uses.
# usage: KF_WORKER=0|1 KF_MIX_ENV=/path/mix7b.env launch_7b.sh stable|decay [micro]
set -u
R=/opt/keyframe-v12-20261106; cd "$R"
ulimit -n 524288
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 \
       TORCHINDUCTOR_CACHE_DIR=$R/.inductor7b OMP_NUM_THREADS=8 KF_OUTER_STATE=$R/runs7b/outer_state KF_OUTER_SAVE=5
# speed switches, all measured on the 1B; keep only those bench_moe7b.py confirms for this shape
export KF_FUSED_SWIGLU=${KF_FUSED_SWIGLU:-1}
PY=/opt/omni-tide-20261102/.venv/bin/python
[ -n "${KF_MIX_ENV:-}" ] && [ -s "$KF_MIX_ENV" ] || { echo "set KF_MIX_ENV to the 7B mix file"; exit 2; }
. "$KF_MIX_ENV"
M=$R/reels_7b; mkdir -p $M
for d in $(echo "$KF_MIX,$KF_DECAY_MIX" | tr ',' '\n' | cut -d= -f1 | sort -u); do
  [ -e $M/$d ] && continue
  for root in /opt/data16/reels /opt/data14/reels /opt/data14/reels15 /opt/data13/reels $R/reels; do
    if [ -d $root/$d ] && ls $root/$d/*.u16 >/dev/null 2>&1; then ln -s $root/$d $M/$d; break; fi
  done
  [ -e $M/$d ] || { echo "missing domain $d"; exit 3; }
done
# 100B tokens: 96000 steps x 256 rows x 4096 = 1.05M tokens per step; decay over the last 20%
STEPS=${KF_STEPS:-96000}; DECAY=$((STEPS / 5)); END=$((STEPS - DECAY)); W=${KF_WORKER:-0}; MICRO=${2:-8}; ACC=$((256 / MICRO))
C="--reels $M --cfg $R/${KF_CFG:-kf7b_cfg.json} --steps $STEPS --micro $MICRO --accum $ACC --lr ${KF_LR:-1.2e-3} --emb-lr 3e-4 --router-bias-lr 3e-3 --warmup 2000 --decay-steps $DECAY --save-every 1000"
O="--outer-every 250 --worker-id $W --num-workers 2"; OD=/workspace/keyframe_v12_20261106/outer
mkdir -p runs7b
case "$1" in
  stable) X=""; ls runs7b/main/step_*.pt >/dev/null 2>&1 && X=--resume
          exec $PY train_text13.py $C $O --outer-dir $OD/7b --share-gpu $X --mix "$($PY mix13.py $M "$KF_MIX")" --stop-step $END --out runs7b/main ;;
  decay)  exec $PY train_text13.py $C $O --outer-dir $OD/7b_decay --share-gpu --resume --mix "$($PY mix13.py $M "$KF_DECAY_MIX")" --out runs7b/main ;;
  *) echo "usage: launch_7b.sh stable|decay [micro]"; exit 2 ;;
esac
