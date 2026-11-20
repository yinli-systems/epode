#!/bin/bash
# mid41 with the accepted speed release final24_v3 (2026-11-20, the configuration that resumed mid40 at 12:12 UTC):
# FP8 routed experts (fwd + dX, bf16 dW, backward recompute), fused QK-norm+RoPE with tuned tiles, split-vocab CE,
# tuned routing / SwiGLU kernels, micro schedule 24x10+16 (1.05M tokens/step), async checkpoints. Measured on the same
# checkpoint and batches: 117.4k tok/s vs 101.7k bf16 micro 8; val BPB +0.0002-0.0003. Needs the whole GPU.
# Same run, schedule and mix as launch_mid41.sh (which stays as the bf16 fallback).
set -u
R=/opt/keyframe-v12-20261106; cd $R
OUT=runs7b/mid41; mkdir -p $OUT logs
[ -e $OUT/step_0008000.pt ] || [ -n "$(ls $OUT/step_*.pt 2>/dev/null)" ] || ln $R/runs7b/stable3_8000/step_0008000.pt $OUT/step_0008000.pt
PROFILE=/opt/b300-deepopt-20261120-0830/releases/final24_v3/production.env
. $PROFILE || exit 2
D=${MID41_D:-19000}; S=$((8000 + D))
export KF_SOLO=1 KF_WORKER=1 KF_OUT=$OUT KF_STEPS=$S KF_DECAY_STEPS=$D KF_STOP=$S KF_LR=4e-4 KF_FLAT_LR=1.2e-4 \
       KF_ANNEAL_START=2000 KF_ANNEAL_TO=3.7022388e-4 \
       KF_MIX_ENV=$R/runs7b/mid41cfg/mix_mid41.env KF_REELS=$R/runs7b/mid41cfg/reels_mid41 KF_SAVE_EVERY=1000 KF_VAL_EVERY=500
unset KF_EXTRA
exec bash runs17/mid41/launch_7b_fast.sh stable 16 >> logs/mid41.log 2>&1
