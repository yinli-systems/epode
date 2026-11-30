#!/usr/bin/env bash
# Production Launcher for Extreme-V4 Lossless Stack on 2xB300 (SM103)
# Flagship Guardrails Enforced:
#   - Peak LR = 3e-4 (router LR = 0.1 * LR = 3e-5, emb_lr = 3e-4, router_bias_lr = 3e-3)
#   - Warmup = 2000 steps, WSD schedule, last 10% linear decay (`--decay-steps $((STEPS / 10))`)
#   - Single-node 2xB300 PairShadow + OwnerCache v4 (NO DiLoCo outer momentum!)
#   - NaN/Inf spike guard (`KF_GUARD=5`): skips spike steps & logs instead of crashing
#   - Context curriculum support (`STAGE=S1_4k | S2_8k | S3_16k | S4_32k`; jumps `rope_theta_global=4e6` at 16K!)

set -euo pipefail

EXT_ROOT=/opt/pretrain_next/extreme_tp_20261129
D_CO=/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner
CFG=${CFG:-/opt/pretrain_next/epic15a19_20261129/configs/full_C_d3072_L26_e80x768k2.json}
BATCH=${BATCH:-4M}
OUT=${OUT:-/workspace/flagship_1t_20261129/runs/flagship_v4_s1}
REELS=${REELS:-/opt/pretrain_next/bench/reels}
MIX=${MIX:-real=1}
STEPS=${STEPS:-238419}
DECAY_STEPS=${DECAY_STEPS:-$((STEPS / 10))}
SAVE_EVERY=${SAVE_EVERY:-500}
LR=${LR:-3e-4}
EMB_LR=${EMB_LR:-3e-4}
RB_LR=${RB_LR:-3e-3}
WARMUP=${WARMUP:-2000}
SEED=${SEED:-20261130}

case "$BATCH" in
  1M)
    MICRO=16; ACC=16
    SCHED=$(python3 -c "print(','.join(['16']*16))")
    ;;
  2M)
    MICRO=16; ACC=32
    SCHED=$(python3 -c "print(','.join(['16']*32))")
    ;;
  4M)
    MICRO=16; ACC=64
    SCHED=$(python3 -c "print(','.join(['16']*64))")
    ;;
  *)
    echo "Unsupported BATCH=$BATCH (choose 1M, 2M, or 4M)" >&2
    exit 64
    ;;
esac

echo "[Preflight 1/2] Verifying all frozen source SHA-256 hashes..."
CUDA_VISIBLE_DEVICES="" /opt/te-venv/bin/python "$D_CO/owner_integration_contract.py" --prelaunch

echo "[Preflight 2/2] Checking GPU idle state..."
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader

if [ "${EXTREME_GO:-0}" != "1" ]; then
  echo "Dry-run preflight PASSED (BATCH=$BATCH, LR=$LR, WARMUP=$WARMUP, DECAY_STEPS=$DECAY_STEPS, MICRO_SCHEDULE=16x$ACC)."
  echo "Pass EXTREME_GO=1 to start training."
  exit 0
fi

flock /opt/pretrain_next/.gpu_lock bash -c '
  set -euo pipefail
  if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
    echo "Refusing launch: foreign GPU process active!" >&2
    exit 98
  fi
  source /opt/b300-deepopt-20261120-0830/releases/final24_v3/production.env
  source /opt/pretrain_next/deps/dg_env.sh
  export LD_LIBRARY_PATH=/opt/pretrain_next/deps/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

  export FA_CLC=1
  unset KF_TE_SPEC KF_MICRO
  export KF_TE_SKIP_LAST=0
  unset EPIC_TRANSPOSE_CLC_GPU_ALLOWED EPIC_TRANSPOSE_CLC_MODE
  unset EPIC_QUACK_OWNER_GPU_ALLOWED EPIC_QUACK_OWNER_MODE
  unset EPIC_QUACK_TILEMAP_OWNER_GPU_ALLOWED EPIC_EXTERNAL_GPU_LOCK
  export EPIC_QUACK_TILE=1cta_128x256

  W=/opt/pretrain_next/epic_quack_tilemap_owner_20261129/prepared/v1
  export PYTHONPATH="'"$EXT_ROOT"'/code:'"$D_CO"':/opt/pretrain_next/epic_quack_rowscale_20261129/prepared/v1/vendor/python:$W:/opt/pretrain_next/epic_quack_tilemap_20261129/prepared/v1:/opt/pretrain_next/epic_quack_rowscale_20261129/prepared/v1:/opt/pretrain_next/epic_transpose_clc_combo_20261129/prepared/v1:/opt/pretrain_next/epic_owner_integration_20261129/versions/mixed12_head_pack_v1:/opt/pretrain_next/epic_mixed_tuning_20261129/versions/v1:/opt/pretrain_next/epic_owner_integration_20261129/large_n/v2:/opt/pretrain_next/epic_owner_cache_20261129/versions/v4:/opt/pretrain_next/epic_kernel_20261129:/opt/pretrain_next/epic_validation_20261129:/opt/pretrain_next/code:/opt/pretrain_next/epic15a19_20261129/code:${PYTHONPATH:-}:/opt/pretrain_next/deps/te_overlay"
  export TORCHINDUCTOR_CACHE_DIR='"$EXT_ROOT"'/cache/inductor_te
  export TRITON_CACHE_DIR='"$EXT_ROOT"'/cache/triton_te

  export CUDA_VISIBLE_DEVICES=0,1 NCCL_DEBUG=WARN PYTHONUNBUFFERED=1
  export KF_VAL_EVERY=250 KF_ASYNC_CHECKPOINT=1 KF_PROFILE_AT=0 KF_FA4_KEY_WARMUP=0
  export KF_FP8_PACK_TUNING_MAP= KF_QK_TILES= KF_FP8_BWD_RECOMPUTE24_REPORT=
  export KF_TE=1 KF_DG_WGRAD=1 KF_TE_FUSE_WGRAD=1 KF_CPU_AFFINITY=1 KF_SKIP_FOREIGN_MICROS=1 KF_PIN_DATA=1
  export MAX_JOBS=8 TORCHINDUCTOR_COMPILE_THREADS=8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 EPIC_STRICT=0
  export KF_PAIR_ASYNC_SAVE=1 KF_STRICT_VAL=0 EPIC_HEALTH_EVERY=100 KF_STEP_AUDIT=1 KF_LOG_EVERY=10 KF_GUARD=5
  export EPIC_FUSED_SWIGLU=1 EPIC_CONTIG_TANGENTS=1 KF_CE_CHUNK=32768 KF_PDL=1 EPIC_MICRO_PLAN=plain
  export KF_FP8_GMM_TUNING_MAP= KF_FP8_PACK_TUNING_MAP=

  export KF_MICRO_SCHEDULE="'"$SCHED"'"
  export EPIC15A19_C_TILEMAP="'"$EXT_ROOT"'/results/SELECTED_MAP_C_ALL.json"
  export DEEPOPT_BIDIR_COLL=1 NCCL_PROTO=Simple NCCL_MIN_NCHANNELS=16 NCCL_MAX_NCHANNELS=16
  export DEEPOPT_FUSED_TQ=1 DEEPOPT_FORK=1 DEEPOPT_ROUTE=1 DEEPOPT_RPOST=1 DEEPOPT_ATTN=1 DEEPOPT_NS=1
  export EXTREME_V4_ENABLE=1 EXTREME_FAST_DATA=1 EXTREME_CE_CHUNK_M16=16384

  mkdir -p "'"$OUT"'"
  export EPIC_QUACK_TILEMAP_OWNER_COUNTER_DIR="'"$OUT"'/quack_counts_$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir -p "$EPIC_QUACK_TILEMAP_OWNER_COUNTER_DIR"
  RESUME_ARG=()
  if [ "${RESUME:-0}" = "1" ]; then RESUME_ARG=(--resume); fi

  cd /opt/keyframe-v12-20261106
  exec /opt/te-venv/bin/torchrun --standalone --nproc_per_node=2 "'"$EXT_ROOT"'/code/train_extreme_v4_entry.py" \
    --out "'"$OUT"'" --reels "'"$REELS"'" --mix "'"$MIX"'" --cfg "'"$CFG"'" --steps "'"$STEPS"'" \
    --decay-steps "'"$DECAY_STEPS"'" --micro "'"$MICRO"'" --accum "'"$ACC"'" --save-every "'"$SAVE_EVERY"'" \
    --lr "'"$LR"'" --emb-lr "'"$EMB_LR"'" --router-bias-lr "'"$RB_LR"'" \
    --warmup "'"$WARMUP"'" --seed "'"$SEED"'" --share-gpu "${RESUME_ARG[@]}"
'
