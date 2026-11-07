#!/bin/bash
# v14 1B MoE pretraining from scratch on two DiLoCo workers.
# Each worker reads its own pod's half of the new v14 sources (the two halves are split by file index, so they share
# a distribution) plus the full v13 reels and the question-format reels present on both pods.
# usage: KF_WORKER=0|1 launch_1b14.sh stable|decay [micro]
R=/opt/keyframe-v12-20261106; cd "$R"
ulimit -n 524288
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=$R/.inductor14 OMP_NUM_THREADS=8 KF_OUTER_STATE=$R/runs14/1b_outer_state KF_OUTER_SAVE=5
PY=/opt/omni-tide-20261102/.venv/bin/python
. ./v14_1b_mix.env
M=$R/reels_1b; mkdir -p $M
for d in $(echo "$KF_MIX,$KF_DECAY_MIX" | tr ',' '\n' | cut -d= -f1 | sort -u); do
  [ -e $M/$d ] && continue
  if [ -e /opt/data14/reels/$d ]; then ln -s /opt/data14/reels/$d $M/$d; elif [ -e $R/reels13/$d ]; then ln -s $(readlink -f $R/reels13/$d) $M/$d; fi
done
STEPS=${KF_STEPS:-24000}; DECAY=$((STEPS / 5)); END=$((STEPS - DECAY)); W=${KF_WORKER:-0}; MICRO=${2:-32}; ACC=$((256 / MICRO))
C="--reels $M --cfg $R/${KF_CFG:-kf14_A_cfg.json} --steps $STEPS --micro $MICRO --accum $ACC --lr ${KF_LR:-1.5e-3} --emb-lr 3e-4 --router-bias-lr 3e-3 --warmup 1000 --decay-steps $DECAY --save-every 1000"
O="--outer-every 250 --worker-id $W --num-workers 2"; OD=/workspace/keyframe_v12_20261106/outer   # decay restarts in a fresh exchange dir, as v13 did
case "$1" in
  stable) X=""; ls runs14/1b/step_*.pt >/dev/null 2>&1 && X=--resume
          exec $PY train_text13.py $C $O --outer-dir $OD/v14_1b $X --mix "$($PY mix13.py $M "$KF_MIX")" --stop-step $END --out runs14/1b ;;
  decay)  exec $PY train_text13.py $C $O --outer-dir $OD/v14_1bd --resume --mix "$($PY mix13.py $M "$KF_DECAY_MIX")" --out runs14/1b ;;
  *) exit 2 ;;
esac
