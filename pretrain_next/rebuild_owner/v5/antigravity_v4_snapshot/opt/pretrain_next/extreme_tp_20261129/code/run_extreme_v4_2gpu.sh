#!/usr/bin/env bash
# Isolated Extreme-V4 2xB300 Runner & Gate Verifier
# - Zero modifications to frozen files
# - Zero bytes written to `/` for runs/logs (uses /dev/shm/extreme_tp_20261129/{runs,logs})
# - Acquires /opt/pretrain_next/.gpu_lock exclusively and checks GPU idle before launch

set -euo pipefail
[[ "$#" -ge 4 ]] || { echo "usage: $0 NAME MICRO ACCUM STOP [VAR=VAL ...]" >&2; exit 64; }
NAME=$1 MICRO=$2 ACC=$3 STOP=$4; shift 4

CFG=${EXT_CFG:-/opt/pretrain_next/epic15a19_20261129/configs/full_C_d3072_L26_e80x768k2.json}
E=/opt/pretrain_next/epic15a19_20261129
D_CO=$E/deepopt/code_owner
EXT_ROOT=/opt/pretrain_next/extreme_tp_20261129
SHM_ROOT=/dev/shm/extreme_tp_20261129
mkdir -p "$SHM_ROOT/runs" "$SHM_ROOT/logs" "$EXT_ROOT/cache/inductor_te" "$EXT_ROOT/cache/triton_te" "$EXT_ROOT/results"

flock /opt/pretrain_next/.gpu_lock bash -c '
  set -euo pipefail
  NAME=$1; MICRO=$2; ACC=$3; STOP=$4; CFG=$5; E=$6; D_CO=$7; EXT_ROOT=$8; SHM_ROOT=$9; shift 9

  if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
    echo "Refusing launch: foreign GPU process active!" >&2
    exit 98
  fi

  source /opt/b300-deepopt-20261120-0830/releases/final24_v3/production.env
  source /opt/pretrain_next/deps/dg_env.sh
  export LD_LIBRARY_PATH=/opt/pretrain_next/deps/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

  export FA_CLC=1
  unset KF_TE_SPEC
  export KF_TE_SKIP_LAST=0
  unset KF_MICRO KF_MICRO_SCHEDULE
  unset EPIC_TRANSPOSE_CLC_GPU_ALLOWED EPIC_TRANSPOSE_CLC_MODE
  unset EPIC_QUACK_OWNER_GPU_ALLOWED EPIC_QUACK_OWNER_MODE
  unset EPIC_QUACK_TILEMAP_OWNER_GPU_ALLOWED EPIC_EXTERNAL_GPU_LOCK
  export EPIC_QUACK_TILE=1cta_128x256

  W=/opt/pretrain_next/epic_quack_tilemap_owner_20261129/prepared/v1
  export PYTHONPATH="$EXT_ROOT/code:$D_CO:/opt/pretrain_next/epic_quack_rowscale_20261129/prepared/v1/vendor/python:$W:/opt/pretrain_next/epic_quack_tilemap_20261129/prepared/v1:/opt/pretrain_next/epic_quack_rowscale_20261129/prepared/v1:/opt/pretrain_next/epic_transpose_clc_combo_20261129/prepared/v1:/opt/pretrain_next/epic_owner_integration_20261129/versions/mixed12_head_pack_v1:/opt/pretrain_next/epic_mixed_tuning_20261129/versions/v1:/opt/pretrain_next/epic_owner_integration_20261129/large_n/v2:/opt/pretrain_next/epic_owner_cache_20261129/versions/v4:/opt/pretrain_next/epic_kernel_20261129:/opt/pretrain_next/epic_validation_20261129:/opt/pretrain_next/code:/opt/pretrain_next/epic15a19_20261129/code:${PYTHONPATH:-}:/opt/pretrain_next/deps/te_overlay"

  export TORCHINDUCTOR_CACHE_DIR=$EXT_ROOT/cache/inductor_te
  export TRITON_CACHE_DIR=$EXT_ROOT/cache/triton_te

  export CUDA_VISIBLE_DEVICES=0,1 NCCL_DEBUG=WARN PYTHONUNBUFFERED=1
  export KF_VAL_EVERY=0 KF_ASYNC_CHECKPOINT=0 KF_PROFILE_AT=0 KF_FA4_KEY_WARMUP=0
  export KF_FP8_PACK_TUNING_MAP= KF_QK_TILES= KF_FP8_BWD_RECOMPUTE24_REPORT=
  export KF_TE=1 KF_DG_WGRAD=1 KF_TE_FUSE_WGRAD=1 KF_CPU_AFFINITY=1 KF_SKIP_FOREIGN_MICROS=1 KF_PIN_DATA=1
  export MAX_JOBS=8 TORCHINDUCTOR_COMPILE_THREADS=8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 EPIC_STRICT=1
  export KF_PAIR_ASYNC_SAVE=0 KF_STRICT_VAL=0 EPIC_HEALTH_EVERY=0 KF_STEP_AUDIT=1 KF_LOG_EVERY=5
  export EPIC_FUSED_SWIGLU=1 EPIC_CONTIG_TANGENTS=1 KF_CE_CHUNK=32768 KF_PDL=1
  export KF_FP8_GMM_TUNING_MAP= KF_FP8_PACK_TUNING_MAP=
  export EPIC_MICRO_PLAN=plain

  export EPIC15A19_C_TILEMAP="$EXT_ROOT/results/SELECTED_MAP_C_ALL.json"
  export DEEPOPT_BIDIR_COLL=1 NCCL_PROTO=Simple NCCL_MIN_NCHANNELS=16 NCCL_MAX_NCHANNELS=16
  export DEEPOPT_FUSED_TQ=1 DEEPOPT_FORK=1 DEEPOPT_ROUTE=1 DEEPOPT_RPOST=1 DEEPOPT_ATTN=1 DEEPOPT_NS=1
  export EXTREME_V4_ENABLE=1 EXTREME_CE_CHUNK_M16=16384

  REELS=/opt/pretrain_next/bench/reels MIX=real=1 STEPS=100000 LR=4e-4 EMB_LR=3e-4 RB_LR=3e-3 WARMUP=100 SEED=20261106
  for kv in "$@"; do
    export "$kv"
  done

  OUT="$SHM_ROOT/runs/$NAME"
  LOG="$SHM_ROOT/logs/$NAME.log"
  rm -rf "$OUT" "$LOG"
  export EPIC_QUACK_TILEMAP_OWNER_COUNTER_DIR="$OUT/quack_counts_$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir -p "$EPIC_QUACK_TILEMAP_OWNER_COUNTER_DIR"

  CUDA_VISIBLE_DEVICES="" /opt/te-venv/bin/python "$D_CO/owner_integration_contract.py" --prelaunch > "$LOG" 2>&1

  nvidia-smi --query-gpu=timestamp,index,power.draw,clocks.sm,clocks.mem,memory.used,utilization.gpu,temperature.gpu,clocks_event_reasons.sw_power_cap --format=csv,noheader -lms 500 > "$SHM_ROOT/logs/$NAME.power.csv" 2>&1 &
  SP=$!
  trap "kill $SP 2>/dev/null || true" EXIT

  cd /opt/keyframe-v12-20261106
  /opt/te-venv/bin/torchrun --standalone --nproc_per_node=2 "$EXT_ROOT/code/train_extreme_v4_entry.py" \
    --out "$OUT" --reels "$REELS" --mix "$MIX" --cfg "$CFG" --steps "$STEPS" --stop-step "$STOP" \
    --micro "$MICRO" --accum "$ACC" --lr "$LR" --emb-lr "$EMB_LR" \
    --router-bias-lr "$RB_LR" --warmup "$WARMUP" --seed "$SEED" --share-gpu --no-save >> "$LOG" 2>&1
  kill $SP 2>/dev/null || true
' _ "$NAME" "$MICRO" "$ACC" "$STOP" "$CFG" "$E" "$D_CO" "$EXT_ROOT" "$SHM_ROOT" "$@"
