#!/bin/bash
# 吞吐工作线（bench）复现 epic QuACK_owner_v2（11-29 07:48，141,541 tok/s）。
# 来源：/opt/pretrain_next/epic_quack_owner_20261129/prepared/v2/run_candidate_body.sh + launch_quack_owner.py（只读使用，不改）。
# 与原脚本唯一的差别：输出目录 OUT 和计数目录放在 /opt/pretrain_next/bench/runs/ 下，不写 epic 目录。
# 代码文件仍从 epic 原路径加载（它们的 source_manifest 对绝对路径做 sha256 校验，任何改动都会在启动时被拒绝），
# 快照见 /opt/pretrain_next/bench/epic_snapshot_20261129/quack_owner_v2/SNAPSHOT_SHA256.json。
# 用法: run_quack_owner_v2_repro.sh <run 名> [preflight|gate]   （gate 必须在 GPU 锁里调用）
set -euo pipefail
NAME=$1; MODE=${2:-preflight}
[[ "$NAME" =~ ^[A-Za-z0-9_]+$ ]] || exit 64
CFG=/opt/pretrain_next/epic_lab_20261129/configs/full_3072_matched_active.json
MICRO=8; ACC=32; STOP=40
W=/opt/pretrain_next/epic_quack_owner_20261129/prepared/v2
source /opt/b300-deepopt-20261120-0830/releases/final24_v3/production.env
source /opt/pretrain_next/deps/dg_env.sh
for k in RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT PYTHONOPTIMIZE KF_TE_SPEC KF_MICRO KF_MICRO_SCHEDULE EPIC_TRANSPOSE_CLC_GPU_ALLOWED EPIC_TRANSPOSE_CLC_MODE; do unset $k || true; done
export OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export FA_CLC=1 KF_TE_SKIP_LAST=0 EPIC_QUACK_TILE=1cta_128x256
export PYTHONPATH="/opt/pretrain_next/epic_quack_rowscale_20261129/prepared/v1/vendor/python:$W:/opt/pretrain_next/epic_quack_rowscale_20261129/prepared/v1:/opt/pretrain_next/epic_transpose_clc_combo_20261129/prepared/v1:/opt/pretrain_next/epic_owner_integration_20261129/versions/mixed12_head_pack_v1:/opt/pretrain_next/epic_mixed_tuning_20261129/versions/v1:/opt/pretrain_next/epic_owner_integration_20261129/large_n/v2:/opt/pretrain_next/epic_owner_cache_20261129/versions/v4:/opt/pretrain_next/epic_kernel_20261129:/opt/pretrain_next/epic_validation_20261129:/opt/pretrain_next/code:${PYTHONPATH:-}:/opt/pretrain_next/deps/te_overlay"
export TORCHINDUCTOR_CACHE_DIR=/opt/pretrain_next/bench/.inductor_te TRITON_CACHE_DIR=/opt/pretrain_next/bench/.triton_te
export CUDA_VISIBLE_DEVICES=0,1 NCCL_DEBUG=WARN PYTHONUNBUFFERED=1
export KF_VAL_EVERY=0 KF_ASYNC_CHECKPOINT=0 KF_PROFILE_AT=0 KF_FA4_KEY_WARMUP=0
export KF_FP8_PACK_TUNING_MAP= KF_QK_TILES= KF_FP8_BWD_RECOMPUTE24_REPORT=
export KF_TE=1 KF_DG_WGRAD=1 KF_TE_FUSE_WGRAD=1 KF_CPU_AFFINITY=1 KF_SKIP_FOREIGN_MICROS=1 KF_PIN_DATA=1
export MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 EPIC_STRICT=1
export KF_PAIR_ASYNC_SAVE=0 KF_STRICT_VAL=0 EPIC_HEALTH_EVERY=0 KF_STEP_AUDIT=1 KF_LOG_EVERY=10
export KF_MICRO_SCHEDULE="12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,8,8" EPIC_MICRO_PLAN=mixed12
export EPIC_FUSED_SWIGLU=1 EPIC_CONTIG_TANGENTS=1 KF_CE_CHUNK=32768
export KF_FP8_GMM_TUNING_MAP=/opt/pretrain_next/epic_mixed_tuning_20261129/versions/v1/runs/mixed12_tune_v1_20261129/merged_gmm_map.json
export KF_FP8_PACK_TUNING_MAP=/opt/pretrain_next/epic_mixed_tuning_20261129/versions/v1/runs/mixed12_tune_v1_20261129/merged_pack_map.json
export EPIC_EXTERNAL_GPU_LOCK=1 EPIC_QUACK_OWNER_GPU_ALLOWED=1 EPIC_QUACK_OWNER_MODE=gate
OUT=/opt/pretrain_next/bench/runs/$NAME
CUDA_VISIBLE_DEVICES="" /opt/te-venv/bin/python "$W/owner_integration_contract.py" --prelaunch
[ "$MODE" = preflight ] && { echo preflight_ok; exit 0; }
test ! -e "$OUT" || { echo "Refusing existing run $OUT"; exit 73; }
mkdir -p "$OUT"; export EPIC_QUACK_OWNER_COUNTER_DIR="$OUT"
echo "{\"who\":\"pretrain_next/bench 吞吐工作线\",\"what\":\"epic QuACK_owner_v2 复现\",\"utc\":\"$(date -u +%FT%TZ)\"}" > "$OUT/WHO.json"
cd /opt/keyframe-v12-20261106
exec /opt/te-venv/bin/torchrun --standalone --nproc_per_node=2 "$W/train_quack_owner_v1.py" \
 --out "$OUT" --reels /opt/pretrain_next/bench/reels --mix real=1 --cfg "$CFG" --steps 100000 --stop-step "$STOP" \
 --micro "$MICRO" --accum "$ACC" --lr 4e-4 --emb-lr 3e-4 \
 --router-bias-lr 3e-3 --warmup 100 --seed 20261106 --share-gpu --no-save
