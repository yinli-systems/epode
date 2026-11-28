#!/bin/bash
# te-venv (torch 2.14 + Transformer Engine 2.21) variant of run_pair.sh. One pair-mode run (both GPUs of the pod, exact data parallel + sharded masters), no checkpoints unless SAVE=1.
# usage: run_pair.sh NAME CFG MICRO ACCUM DOMAIN STOP [VAR=VAL ...]
set -u
NAME=$1 CFG=$2 MICRO=$3 ACC=$4 DOM=$5 STOP=$6; shift 6
B=/opt/pretrain_next/bench; R=/opt/keyframe-v12-20261106; mkdir -p $B/logs $B/runs; rm -rf $B/runs/$NAME
. /opt/b300-deepopt-20261120-0830/releases/final24_v3/production.env
. /opt/pretrain_next/deps/dg_env.sh                 # te_env.sh + CUDA 13 home for DeepGEMM's JIT
unset KF_MICRO KF_MICRO_SCHEDULE; export KF_VAL_EVERY=0 KF_ASYNC_CHECKPOINT=0 KF_PROFILE_AT=0 KF_FA4_KEY_WARMUP=0
export PYTHONPATH=/opt/pretrain_next/code:$PYTHONPATH:/opt/pretrain_next/deps/te_overlay TORCHINDUCTOR_CACHE_DIR=$B/.inductor_te TRITON_CACHE_DIR=$B/.triton_te \
       CUDA_VISIBLE_DEVICES=0,1 NCCL_DEBUG=WARN
for kv in "$@"; do export "$kv"; done
SAVEARG=--no-save; [ "${SAVE:-}" = 1 ] && SAVEARG="--save-every ${SAVE_EVERY:-10}"
cd $R
echo "BENCH $NAME pair2 cfg=$CFG micro=$MICRO accum=$ACC dom=$DOM stop=$STOP extra=$*" > $B/logs/$NAME.log
exec /opt/te-venv/bin/torchrun --standalone --nproc_per_node=2 /opt/pretrain_next/code/train_text13_pair.py \
  --out $B/runs/$NAME --reels $B/reels --mix "$DOM=1" --cfg $CFG --steps 100000 --stop-step $STOP --micro $MICRO --accum $ACC \
  --lr 4e-4 --emb-lr 3e-4 --router-bias-lr 3e-3 --warmup 100 $SAVEARG --share-gpu >> $B/logs/$NAME.log 2>&1
