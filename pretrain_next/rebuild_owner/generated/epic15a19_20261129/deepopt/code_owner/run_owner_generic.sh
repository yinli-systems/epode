#!/bin/bash
# epic15a19/deepopt: copy of ../../code_owner/run_owner_generic.sh; only E/CO point at deepopt/ (runs, logs, caches, trainer copy).
# epic15a19: owner/QuACK stack (train_owner_generic.py) on arbitrary MoE shapes, 2-GPU pair run.
# Env mirrors /opt/pretrain_next/epic_quack_tilemap_owner_20261129/prepared/v1/run_candidate_body.sh, except:
#   * shape-tuned maps OFF: KF_FP8_GMM_TUNING_MAP= KF_FP8_PACK_TUNING_MAP= (shim OIC enforces empty)
#   * KF_MICRO_SCHEDULE unset by default (plain MICRO x ACCUM); pass KF_MICRO_SCHEDULE=... as VAR to opt in
#   * code_owner/ first on PYTHONPATH (shim owner_integration_contract.py + owner_cache_backend_generic.py)
#   * no cgroup cpuset restore (launch_quack_owner.py/affinity_entry.py); same as run_full.sh
#   * inductor/triton caches under code_owner/cache (not the shared bench cache)
# Does NOT take the GPU lock: call it inside `flock /opt/pretrain_next/.gpu_lock ...` (queue script).
# usage: run_owner_generic.sh NAME CFG MICRO ACCUM STOP [VAR=VAL ...]
#   VAR: SAVE=1 SAVE_EVERY=N RESUME=1 FLAT_LR=x DECAY_STEPS=N MIX=... REELS=... STEPS=... LR=... EMB_LR=... RB_LR=... WARMUP=... SEED=...
#        KF_MICRO_SCHEDULE=12,12,...  (any other KF_/EPIC_ env var is exported as given)
#        CPU_CAPTURE=1: CPU-only validation; runs/logs go to code_owner/validation/, torchrun is replaced by
#                       cpu_capture_launch.py (same env + CLI), no GPU query, no CUDA.
set -euo pipefail
[[ "$#" -ge 5 ]] || { echo "usage: $0 NAME CFG MICRO ACCUM STOP [VAR=VAL ...]" >&2; exit 64; }
NAME=$1 CFG=$2 MICRO=$3 ACC=$4 STOP=$5; shift 5
[[ "$NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "bad NAME" >&2; exit 64; }
test -f "$CFG" || { echo "missing CFG $CFG" >&2; exit 64; }
E=/opt/pretrain_next/epic15a19_20261129/deepopt
CO=$E/code_owner
W=/opt/pretrain_next/epic_quack_tilemap_owner_20261129/prepared/v1
source /opt/b300-deepopt-20261120-0830/releases/final24_v3/production.env
source /opt/pretrain_next/deps/dg_env.sh; export LD_LIBRARY_PATH=/opt/pretrain_next/deps/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export FA_CLC=1
unset KF_TE_SPEC
export KF_TE_SKIP_LAST=0
unset KF_MICRO KF_MICRO_SCHEDULE
unset EPIC_TRANSPOSE_CLC_GPU_ALLOWED EPIC_TRANSPOSE_CLC_MODE
unset EPIC_QUACK_OWNER_GPU_ALLOWED EPIC_QUACK_OWNER_MODE
unset EPIC_QUACK_TILEMAP_OWNER_GPU_ALLOWED EPIC_EXTERNAL_GPU_LOCK
export EPIC_QUACK_TILE=1cta_128x256
export PYTHONPATH="$CO:/opt/pretrain_next/epic_quack_rowscale_20261129/prepared/v1/vendor/python:$W:/opt/pretrain_next/epic_quack_tilemap_20261129/prepared/v1:/opt/pretrain_next/epic_quack_rowscale_20261129/prepared/v1:/opt/pretrain_next/epic_transpose_clc_combo_20261129/prepared/v1:/opt/pretrain_next/epic_owner_integration_20261129/versions/mixed12_head_pack_v1:/opt/pretrain_next/epic_mixed_tuning_20261129/versions/v1:/opt/pretrain_next/epic_owner_integration_20261129/large_n/v2:/opt/pretrain_next/epic_owner_cache_20261129/versions/v4:/opt/pretrain_next/epic_kernel_20261129:/opt/pretrain_next/epic_validation_20261129:/opt/pretrain_next/code:/opt/pretrain_next/epic15a19_20261129/code:$PYTHONPATH:/opt/pretrain_next/deps/te_overlay"
mkdir -p "$CO/cache/inductor_te" "$CO/cache/triton_te"
export TORCHINDUCTOR_CACHE_DIR=$CO/cache/inductor_te TRITON_CACHE_DIR=$CO/cache/triton_te
export CUDA_VISIBLE_DEVICES=0,1 NCCL_DEBUG=WARN PYTHONUNBUFFERED=1
export KF_VAL_EVERY=0 KF_ASYNC_CHECKPOINT=0 KF_PROFILE_AT=0 KF_FA4_KEY_WARMUP=0
export KF_FP8_PACK_TUNING_MAP= KF_QK_TILES= KF_FP8_BWD_RECOMPUTE24_REPORT=
export KF_TE=1 KF_DG_WGRAD=1 KF_TE_FUSE_WGRAD=1 KF_CPU_AFFINITY=1 KF_SKIP_FOREIGN_MICROS=1 KF_PIN_DATA=1
export MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 EPIC_STRICT=1
export KF_PAIR_ASYNC_SAVE=0 KF_STRICT_VAL=0 EPIC_HEALTH_EVERY=0 KF_STEP_AUDIT=1 KF_LOG_EVERY=10
export EPIC_FUSED_SWIGLU=1 EPIC_CONTIG_TANGENTS=1 KF_CE_CHUNK=32768
export KF_FP8_GMM_TUNING_MAP= KF_FP8_PACK_TUNING_MAP=
export EPIC_MICRO_PLAN=plain
SAVE=0 SAVE_EVERY=200 RESUME=0 FLAT_LR= REELS=/opt/pretrain_next/bench/reels MIX=real=1 STEPS=100000 LR=4e-4 EMB_LR=3e-4 RB_LR=3e-3 WARMUP=100 SEED=20261106
for kv in "$@"; do
  [[ "$kv" == *=* ]] || { echo "bad VAR=VAL: $kv" >&2; exit 64; }
  export "$kv"
done
RUNS=${DP_RUNS_DIR:-$E/runs}; LOGS=${DP_LOGS_DIR:-$E/logs}   # deepopt: production launcher points these at epic15a19 runs/ logs/
if [ "${CPU_CAPTURE:-0}" = 1 ]; then RUNS=$CO/validation/runs; LOGS=$CO/validation/logs; fi
OUT=$RUNS/$NAME
EXTRA=(--no-save)
if [ "$SAVE" = 1 ]; then EXTRA=(--save-every "$SAVE_EVERY"); fi
if [ "$RESUME" = 1 ]; then
  test -d "$OUT" || { echo "RESUME=1 but no $OUT" >&2; exit 66; }
  EXTRA+=(--resume)
else
  [ -e "$OUT" ] && { echo "refuse existing $OUT" >&2; exit 73; }
fi
if [ -n "$FLAT_LR" ]; then EXTRA+=(--flat-lr "$FLAT_LR"); fi
if [ -n "${DECAY_STEPS:-}" ]; then EXTRA+=(--decay-steps "$DECAY_STEPS"); fi   # epic15a19: WSD decay for production (launch_production.sh)
mkdir -p "$LOGS"
LOG=$LOGS/$NAME.log
# quack_owner_runtime writes its selected-shape counter file (only if a tilemap shape was used, i.e. the base
# config) at exit with open('x'): give every launch a fresh directory.
export EPIC_QUACK_TILEMAP_OWNER_COUNTER_DIR=$OUT/quack_counts_$(date -u +%Y%m%dT%H%M%SZ)
if [ "${CPU_CAPTURE:-0}" = 1 ]; then
  export CUDA_VISIBLE_DEVICES="" EPIC_GENERIC_CPU_REPORT=$CO/validation/$NAME.cpu_report.json
  CUDA_VISIBLE_DEVICES="" /opt/te-venv/bin/python "$CO/owner_integration_contract.py" --prelaunch
  cd /opt/keyframe-v12-20261106
  exec /opt/te-venv/bin/python "$CO/cpu_capture_launch.py" --standalone --nproc_per_node=2 "$CO/train_owner_generic.py" \
   --out "$OUT" --reels "$REELS" --mix "$MIX" --cfg "$CFG" --steps "$STEPS" --stop-step "$STOP" \
   --micro "$MICRO" --accum "$ACC" --lr "$LR" --emb-lr "$EMB_LR" \
   --router-bias-lr "$RB_LR" --warmup "$WARMUP" --seed "$SEED" --share-gpu "${EXTRA[@]}"
fi
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader > "$LOGS/$NAME.gpucheck" 2>&1 || true
echo "EPIC15A19 OWNER-GENERIC $NAME pair2 cfg=$CFG micro=$MICRO accum=$ACC stop=$STOP sched=${KF_MICRO_SCHEDULE:-plain} extra=$* $(date -u +%FT%TZ)" >> "$LOG"
CUDA_VISIBLE_DEVICES="" /opt/te-venv/bin/python "$CO/owner_integration_contract.py" --prelaunch >> "$LOG" 2>&1
mkdir -p "$EPIC_QUACK_TILEMAP_OWNER_COUNTER_DIR"
cd /opt/keyframe-v12-20261106
exec /opt/te-venv/bin/torchrun --standalone --nproc_per_node=2 "$CO/train_owner_generic.py" \
 --out "$OUT" --reels "$REELS" --mix "$MIX" --cfg "$CFG" --steps "$STEPS" --stop-step "$STOP" \
 --micro "$MICRO" --accum "$ACC" --lr "$LR" --emb-lr "$EMB_LR" \
 --router-bias-lr "$RB_LR" --warmup "$WARMUP" --seed "$SEED" --share-gpu "${EXTRA[@]}" >> "$LOG" 2>&1
