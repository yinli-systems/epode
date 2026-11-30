#!/bin/bash
set -euo pipefail
MODE=${EPIC_QUACK_TILEMAP_OWNER_MODE:-preflight}
case "$MODE" in
  preflight) ;;
  gate)
    [[ "${EPIC_QUACK_TILEMAP_OWNER_GPU_ALLOWED:-0}" == "1" && "${EPIC_EXTERNAL_GPU_LOCK:-0}" == "1" ]] || { echo "explicit_parent_GPU_and_external_lock_required" >&2; exit 64; }
    ;;
  *) echo "mode_must_be_preflight_or_gate" >&2; exit 64 ;;
esac
[[ "$#" == 2 ]] || exit 64
NAME=$1; PLAN=$2
CFG=/opt/pretrain_next/epic_lab_20261129/configs/full_3072_matched_active.json
MICRO=8; ACC=32; STOP=40
W=/opt/pretrain_next/epic_quack_tilemap_owner_20261129/prepared/v1
[[ "$NAME" =~ ^[A-Za-z0-9_]+$ ]] || exit 64
source /opt/b300-deepopt-20261120-0830/releases/final24_v3/production.env
source /opt/pretrain_next/deps/dg_env.sh
export FA_CLC=1
unset KF_TE_SPEC
export KF_TE_SKIP_LAST=0
unset KF_MICRO KF_MICRO_SCHEDULE
unset EPIC_TRANSPOSE_CLC_GPU_ALLOWED EPIC_TRANSPOSE_CLC_MODE
unset EPIC_QUACK_OWNER_GPU_ALLOWED EPIC_QUACK_OWNER_MODE
export EPIC_QUACK_TILE=1cta_128x256
export PYTHONPATH="/opt/pretrain_next/epic_quack_rowscale_20261129/prepared/v1/vendor/python:$W:/opt/pretrain_next/epic_quack_tilemap_20261129/prepared/v1:/opt/pretrain_next/epic_quack_rowscale_20261129/prepared/v1:/opt/pretrain_next/epic_transpose_clc_combo_20261129/prepared/v1:/opt/pretrain_next/epic_owner_integration_20261129/versions/mixed12_head_pack_v1:/opt/pretrain_next/epic_mixed_tuning_20261129/versions/v1:/opt/pretrain_next/epic_owner_integration_20261129/large_n/v2:/opt/pretrain_next/epic_owner_cache_20261129/versions/v4:/opt/pretrain_next/epic_kernel_20261129:/opt/pretrain_next/epic_validation_20261129:/opt/pretrain_next/code:$PYTHONPATH:/opt/pretrain_next/deps/te_overlay"
export TORCHINDUCTOR_CACHE_DIR=/opt/pretrain_next/bench/.inductor_te TRITON_CACHE_DIR=/opt/pretrain_next/bench/.triton_te
export CUDA_VISIBLE_DEVICES=0,1 NCCL_DEBUG=WARN PYTHONUNBUFFERED=1
export KF_VAL_EVERY=0 KF_ASYNC_CHECKPOINT=0 KF_PROFILE_AT=0 KF_FA4_KEY_WARMUP=0
export KF_FP8_PACK_TUNING_MAP= KF_QK_TILES= KF_FP8_BWD_RECOMPUTE24_REPORT=
export KF_TE=1 KF_DG_WGRAD=1 KF_TE_FUSE_WGRAD=1 KF_CPU_AFFINITY=1 KF_SKIP_FOREIGN_MICROS=1 KF_PIN_DATA=1
export MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 EPIC_STRICT=1
SAVE=0 SAVE_EVERY=100 RESUME=0 FLAT_LR= REELS=/opt/pretrain_next/bench/reels MIX=real=1 STEPS=100000 LR=4e-4 EMB_LR=3e-4 WARMUP=100 SEED=20261106
export KF_PAIR_ASYNC_SAVE=0 KF_STRICT_VAL=0 EPIC_HEALTH_EVERY=0 KF_STEP_AUDIT=1 KF_LOG_EVERY=10
case "$PLAN" in
 mixed12) export KF_MICRO_SCHEDULE="12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,8,8" ;;
 *) exit 64 ;;
esac
export EPIC_MICRO_PLAN="$PLAN"
export EPIC_FUSED_SWIGLU=1 EPIC_CONTIG_TANGENTS=1 KF_CE_CHUNK=32768
export KF_FP8_GMM_TUNING_MAP=/opt/pretrain_next/epic_mixed_tuning_20261129/versions/v1/runs/mixed12_tune_v1_20261129/merged_gmm_map.json
export KF_FP8_PACK_TUNING_MAP=/opt/pretrain_next/epic_mixed_tuning_20261129/versions/v1/runs/mixed12_tune_v1_20261129/merged_pack_map.json
if [[ "$MODE" == "preflight" ]]; then export CUDA_VISIBLE_DEVICES=""; fi
CUDA_VISIBLE_DEVICES="" /opt/te-venv/bin/python "$W/owner_integration_contract.py" --prelaunch
if [[ "$MODE" == "preflight" ]]; then exit 0; fi
OUT="$W/runs/$NAME"
mkdir -p "$W/runs" "$W/logs"
EXTRA=(--no-save)
if [ "$SAVE" = 1 ]; then EXTRA=(--save-every "$SAVE_EVERY"); fi
if [ "$RESUME" = 1 ]; then
  test -d "$OUT"
  EXTRA+=(--resume)
else
  test ! -e "$OUT" || { echo "Refusing existing run $OUT"; exit 73; }
fi
if [ -n "$FLAT_LR" ]; then EXTRA+=(--flat-lr "$FLAT_LR"); fi
cd /opt/keyframe-v12-20261106
exec /opt/te-venv/bin/torchrun --standalone --nproc_per_node=2 "$W/train_quack_owner_v1.py" \
 --out "$OUT" --reels "$REELS" --mix "$MIX" --cfg "$CFG" --steps "$STEPS" --stop-step "$STOP" \
 --micro "$MICRO" --accum "$ACC" --lr "$LR" --emb-lr "$EMB_LR" \
 --router-bias-lr 3e-3 --warmup "$WARMUP" --seed "$SEED" --share-gpu "${EXTRA[@]}"
