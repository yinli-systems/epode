#!/bin/bash
# v13 500M text MoE on two pods. Usage: KF_WORKER=0|1 launch_text13.sh smoke|bench|stable|decay [micro]
R=/opt/keyframe-v12-20261106; cd "$R"
ulimit -n 524288    # edu_zh alone has over 5000 memory-mapped reel files
export PYTHONPATH=$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=$R/.inductor13 OMP_NUM_THREADS=8 KF_OUTER_STATE=$R/runs13/outer_state KF_OUTER_SAVE=500
PY=/opt/omni-tide-20261102/.venv/bin/python
STEPS=${KF_STEPS:-20000}; DECAY=$((STEPS/5)); END=$((STEPS-DECAY)); W=${KF_WORKER:-0}; MICRO=${2:-32}; ACC=$((256/MICRO))
STABLE=${KF_MIX:?set KF_MIX}
C="--reels $R/reels13 --cfg ${KF_CFG:-$R/kf13_cfg.json} --steps $STEPS --micro $MICRO --accum $ACC --lr ${KF_LR:-2e-3} --emb-lr 3e-4 --router-bias-lr 3e-3 --warmup 500 --decay-steps $DECAY --save-every 500"
O="--outer-every 250 --outer-dir ${KF_OUTER_DIR:-/workspace/keyframe_v12_20261106/outer/v13} --worker-id $W --num-workers 2"
case "$1" in
  bench)  $PY train_text13.py $C --mix "$STABLE" --stop-step 40 --out runs13/bench_$$ --no-save ;;
  stable) X=""; ls runs13/main/step_*.pt >/dev/null 2>&1 && X=--resume; $PY train_text13.py $C $O $X --mix "$STABLE" --stop-step $END --out runs13/main ;;
  decay)  $PY train_text13.py $C $O --resume --mix "${KF_DECAY_MIX:?}" --out runs13/main ;;
  *) exit 2 ;;
esac
