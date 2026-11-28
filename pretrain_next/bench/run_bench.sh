#!/bin/bash
# One throughput run of the flagship trainer on one GPU, no checkpoints (bench only).
# usage: run_bench.sh NAME GPU next|f24 CFG MICRO ACCUM DOMAIN STOP [VAR=VAL ...]
#   next = pretrain_next/code/train_text13_next.py with the production switches of launch_7b_x.sh
#   f24  = b300-deepopt release final24_v3 (train_text13_experiment.py + production.env: FP8 MoE, fused QK, split CE, ...)
set -u
NAME=$1 GPU=$2 TR=$3 CFG=$4 MICRO=$5 ACC=$6 DOM=$7 STOP=$8; shift 8
B=/opt/pretrain_next/bench; R=/opt/keyframe-v12-20261106; mkdir -p $B/logs $B/runs; rm -rf $B/runs/$NAME
PY=/opt/omni-tide-20261102/.venv/bin/python
if [ "$TR" = f24 ]; then
  . /opt/b300-deepopt-20261120-0830/releases/final24_v3/production.env
  unset KF_MICRO; export KF_MICRO_SCHEDULE=${KF_MICRO_SCHEDULE_BENCH:-} KF_VAL_EVERY=0 KF_ASYNC_CHECKPOINT=0
  [ -z "$KF_MICRO_SCHEDULE" ] && unset KF_MICRO_SCHEDULE
  T=$KF_TRAINER
else
  export PYTHONPATH=/opt/pretrain_next/code:$R:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 \
         KF_FUSED_SWIGLU=1 KF_BF16_RESID=1 KF_PERF17=1 KF_OPT17=2 KF_GUARD=5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  T=/opt/pretrain_next/code/train_text13_next.py
fi
export KF_PROFILE_AT=0 KF_REQUIRE_CHAT=0 TORCHINDUCTOR_CACHE_DIR=$B/.inductor_$TR TRITON_CACHE_DIR=$B/.triton_$TR CUDA_VISIBLE_DEVICES=$GPU
for kv in "$@"; do export "$kv"; done
cd $R
echo "BENCH $NAME gpu=$GPU tr=$TR cfg=$CFG micro=$MICRO accum=$ACC dom=$DOM stop=$STOP extra=$*" > $B/logs/$NAME.log
exec $PY $T --out $B/runs/$NAME --reels $B/reels --mix "$DOM=1" --cfg $CFG --steps 100000 --stop-step $STOP --micro $MICRO --accum $ACC \
  --lr 4e-4 --emb-lr 3e-4 --router-bias-lr 3e-3 --warmup 100 --no-save --share-gpu >> $B/logs/$NAME.log 2>&1
