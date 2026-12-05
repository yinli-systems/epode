#!/bin/bash
# run_exp_arm.sh NAME STOP ACCUM SAVE [FMT_ROWS].
# Adapted from router_bias_fix_20261204/run_rbias_arm.sh: step-7000 checkpoint, rows 7001..7200, router rule = the flagship's (sign).
#   ACCUM 64 = 4M tokens per step (micro 16 x 64 rows of 4096), ACCUM 16 = 1M (same rows in the same order, verify_1m.py).
#   SAVE 1 = save the single checkpoint at STOP (for the evals), 0 = --no-save. FMT_ROWS = format rows for arm C (exp_entry.py, 1 row in 20).
# Continues the flagship from its real step-4000 checkpoint (pair shards converted by convert_pair_to_single.py) on ONE B300 in the
# lossless 4M mode (micro 16 x 64, momentum + 16 expert masters offloaded bit-exactly), reading exactly the flagship's rows for steps
# 4001..4220 (sparse reels rebuilt and sha-verified by build_sparse_reels.py), with the flagship's args (lr 4e-4, emb 3e-4, router-bias 3e-3,
# warmup 2000, seed 20261130, decay 35763, steps 238419), KF_GUARD 5, no validation, no checkpoint saving (--no-save).
#   MODE sign = the flagship's rule (reproduction arm: loss / data sha vs the flagship log); prop = clamped proportional rule, gain PROP_LR.
# Test copies only: train_owner_generic_rbias.py (env switch, sha pinned below) via train_1gpu_rbias_entry.py (preload before offload).
set -euo pipefail
NAME=$1 STOP=$2 ACCUM=$3 SAVE=$4 FMT=${5:-} MODE=${RB_MODE:-sign} PLR=${RB_PLR:-0}   # run_exp_arm_r.sh (12-04 23:50 Dubai): router rule from env RB_MODE / RB_PLR
R=/opt/exp; EXT_ROOT=/opt/extreme_1gpu_20261203; D_CO=/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner
OUT=$R/runs/$NAME; LOG=$R/runs/$NAME.log
[ -e $OUT ] && { echo "OUT $OUT exists"; exit 2; }
[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && { echo "GPU busy"; exit 98; }
mkdir -p $OUT; ln -s $R/single_step7000/step_0007000.pt $OUT/step_0007000.pt
MIX=$(/opt/te-venv/bin/python -c "import json; print(json.load(open('$R/xfer/manifest.json'))['mix'])")
source /opt/b300-deepopt-20261120-0830/releases/final24_v3/production.env
source /opt/pretrain_next/deps/dg_env.sh
export LD_LIBRARY_PATH=/opt/pretrain_next/deps/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export FA_CLC=1 KF_TE_SKIP_LAST=0 EPIC_QUACK_TILE=1cta_128x256
unset KF_TE_SPEC KF_MICRO KF_MICRO_SCHEDULE EXTREME_TE_SPEC
W=/opt/pretrain_next/epic_quack_tilemap_owner_20261129/prepared/v1
export PYTHONPATH="$EXT_ROOT/code:$D_CO:/opt/pretrain_next/epic_quack_rowscale_20261129/prepared/v1/vendor/python:$W:/opt/pretrain_next/epic_quack_tilemap_20261129/prepared/v1:/opt/pretrain_next/epic_quack_rowscale_20261129/prepared/v1:/opt/pretrain_next/epic_transpose_clc_combo_20261129/prepared/v1:/opt/pretrain_next/epic_owner_integration_20261129/versions/mixed12_head_pack_v1:/opt/pretrain_next/epic_mixed_tuning_20261129/versions/v1:/opt/pretrain_next/epic_owner_integration_20261129/large_n/v2:/opt/pretrain_next/epic_owner_cache_20261129/versions/v4:/opt/pretrain_next/epic_kernel_20261129:/opt/pretrain_next/epic_validation_20261129:/opt/pretrain_next/code:/opt/pretrain_next/epic15a19_20261129/code:${PYTHONPATH:-}:/opt/pretrain_next/deps/te_overlay"
export TORCHINDUCTOR_CACHE_DIR=$EXT_ROOT/cache/inductor_te TRITON_CACHE_DIR=$EXT_ROOT/cache/triton_te
export CUDA_VISIBLE_DEVICES=0 RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export KF_CPU_AFFINITY=1 KF_CPU_SETS="0-63"
export KF_VAL_EVERY=0 KF_ASYNC_CHECKPOINT=0 KF_PROFILE_AT=0 KF_FA4_KEY_WARMUP=0
export KF_TE=1 KF_DG_WGRAD=1 KF_TE_FUSE_WGRAD=1 KF_SKIP_FOREIGN_MICROS=0 KF_PIN_DATA=1
export MAX_JOBS=8 TORCHINDUCTOR_COMPILE_THREADS=8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 EPIC_STRICT=0
export KF_STRICT_VAL=0 EPIC_HEALTH_EVERY=0 KF_STEP_AUDIT=1 KF_LOG_EVERY=${LOG_EVERY_OVERRIDE:-10}
export EPIC_FUSED_SWIGLU=1 EPIC_CONTIG_TANGENTS=1 KF_CE_CHUNK=32768 EPIC_MICRO_PLAN=plain
export KF_FP8_GMM_TUNING_MAP= KF_FP8_PACK_TUNING_MAP= KF_QK_TILES= KF_FP8_BWD_RECOMPUTE24_REPORT=
export EPIC15A19_C_TILEMAP=$EXT_ROOT/configs/SELECTED_MAP_C_1GPU.json
export DEEPOPT_FUSED_TQ=1 DEEPOPT_FORK=1 DEEPOPT_ROUTE=1 DEEPOPT_RPOST=1 DEEPOPT_ATTN=1 DEEPOPT_NS=0 FA_DISABLE_2CTA=1
export EXTREME_MOE_V2=1 EXTREME_FUSE_ADD2=1 EXTREME_QK_V2=1 EXTREME_RLIN_V2=1 EXTREME_UNMASKED_SWIGLU=1 EXTREME_DIRECT_QUACK=1 EXTREME_FAST_GNORM=1
export EXTREME_GC_AT_STEP=2 EXTREME_LAZY_PIN=1 EXTREME_FAST_MASKS=1 EXTREME_FAST_DATA=0
export EXTREME_OFFLOAD_MOM=1 EXTREME_OFFLOAD_MOM_COUNT=-1 EXTREME_OFFLOAD_3D_MASTERS=16
export EXTREME_MXFP8_HEAD=0 EXTREME_MUFU_CE=0 EXTREME_FP8_WGRAD=0 EXTREME_FUSE_QGKV=0
export EPIC_QUACK_TILEMAP_OWNER_COUNTER_DIR=$OUT/quack_counts; mkdir -p $EPIC_QUACK_TILEMAP_OWNER_COUNTER_DIR
export KF_ROUTER_BIAS_MODE=$MODE KF_ROUTER_BIAS_PROP_LR=$PLR
export RBIAS_PRELOAD=$OUT/step_0007000.pt RBIAS_TRAINER=${RBIAS_TRAINER_OVERRIDE:-$D_CO/train_owner_generic_rbias.py} KF_ROUTER_LR_MULT=${KF_ROUTER_LR_MULT:-0.1}
export RBIAS_TRAINER_SHA=${RBIAS_TRAINER_SHA_OVERRIDE:-e972c98053f73dd55b8a6add667372c18c9cb5abc46885dcc0163cc346901591}
cd /opt/keyframe-v12-20261106
echo "$(date -u +%FT%TZ) start $NAME stop=$STOP accum=$ACCUM save=$SAVE fmt=$FMT" > $LOG
SAVEARG=--no-save; [ "$SAVE" = 1 ] && SAVEARG="--save-every 1000000"
ENTRY=$EXT_ROOT/code/train_1gpu_rbias_entry.py; [ -n "$FMT" ] && { ENTRY=$R/exp_entry.py; export EXP_FMT_ROWS=$FMT EXP_FMT_EVERY=${FMT_EVERY_OVERRIDE:-20}; }
flock /opt/pretrain_next/.gpu_lock /opt/te-venv/bin/python $ENTRY --out $OUT --reels $R/reels_s1 --mix "$MIX" \
  --cfg $EXT_ROOT/configs/full_C_d3072_L26_e80x768k2.json --steps 238419 --stop-step $STOP --micro 16 --accum $ACCUM --lr 4e-4 --emb-lr 3e-4 \
  --router-bias-lr 3e-3 --warmup 2000 --seed 20261130 --decay-steps 35763 --share-gpu --resume $SAVEARG >> $LOG 2>&1
echo "$(date -u +%FT%TZ) rc=$? ARM_DONE $NAME" >> $LOG
