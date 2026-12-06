#!/bin/bash
# run_kl.sh MODE (pod kl0o1fk91ewddz 1x B300; 2026-12-07 00:05 Dubai; -> 无损档 4M,
# . Single-GPU LOSSLESS 4M continuation of the flagship from its step-16000 checkpoint (pair shards converted by
# convert_pair_to_single.py, bit-exact reload check), same data (flagship live mix = batch 1 + math, reels_s1), same format data (fmt v4.1,
# 1 row in 250), same router rule (D2: prop 1e-3, router LR 0.3x, trainer copy rbias2 sha 31b2e4f4...), same hyper-parameters
# (lr 4e-4, emb 3e-4, router-bias 3e-3, warmup 2000, seed 20261130, decay 35763, steps 238419, stop 202656), 1024 rows/step as micro 16 x 64.
#   MODE gate : steps 16001..16010, --no-save, no validation -> compare data sha + loss with the flagship log (gate_compare.py)
#   MODE smoke: 20 steps on the chunks already copied (MIXFILE=live_mix_smoke.txt), --no-save: does the stack run, throughput
#   MODE run  : continue to the stop step, --save-every 500, held-out validation every 250 like the flagship
set -euo pipefail
MODE=${1:?gate|run|smoke|prof}; TAG=${TAG:-}
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv \
  VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv TRITON_CACHE_DIR=/opt/cache/triton TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_home/ds
K=/opt/kl; EXT_ROOT=/opt/extreme_1gpu_20261203; D_CO=/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner
OUT=$K/run_$MODE$TAG; LOG=$K/run_$MODE$TAG.log
[ -e $OUT ] && { echo "OUT $OUT exists"; exit 2; }
[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && { echo "GPU busy"; exit 98; }
mkdir -p $OUT; ln -s $K/single_step16000/step_0016000.pt $OUT/step_0016000.pt
MIX=$(cat ${MIXFILE:-$K/live_mix_16000.txt} | tr -d '\n')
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
export KF_ASYNC_CHECKPOINT=0 KF_PROFILE_AT=0 KF_FA4_KEY_WARMUP=0
export KF_TE=1 KF_DG_WGRAD=1 KF_TE_FUSE_WGRAD=1 KF_SKIP_FOREIGN_MICROS=0 KF_PIN_DATA=1
export MAX_JOBS=8 TORCHINDUCTOR_COMPILE_THREADS=8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 EPIC_STRICT=0
export EPIC_HEALTH_EVERY=0 KF_STEP_AUDIT=1 KF_LOG_EVERY=10 KF_GUARD=5
export EPIC_FUSED_SWIGLU=1 EPIC_CONTIG_TANGENTS=1 KF_CE_CHUNK=32768 EPIC_MICRO_PLAN=plain
export KF_FP8_GMM_TUNING_MAP= KF_FP8_PACK_TUNING_MAP= KF_QK_TILES= KF_FP8_BWD_RECOMPUTE24_REPORT=
export EPIC15A19_C_TILEMAP=$EXT_ROOT/configs/SELECTED_MAP_C_1GPU.json
export DEEPOPT_FUSED_TQ=1 DEEPOPT_FORK=1 DEEPOPT_ROUTE=1 DEEPOPT_RPOST=1 DEEPOPT_ATTN=1 DEEPOPT_NS=0 FA_DISABLE_2CTA=1
export EXTREME_MOE_V2=1 EXTREME_FUSE_ADD2=1 EXTREME_QK_V2=1 EXTREME_RLIN_V2=1 EXTREME_UNMASKED_SWIGLU=1 EXTREME_DIRECT_QUACK=1 EXTREME_FAST_GNORM=1
export EXTREME_GC_AT_STEP=2 EXTREME_LAZY_PIN=1 EXTREME_FAST_MASKS=1 EXTREME_FAST_DATA=0
export EXTREME_OFFLOAD_MOM=1 EXTREME_OFFLOAD_MOM_COUNT=-1 EXTREME_OFFLOAD_3D_MASTERS=16
export EXTREME_MXFP8_HEAD=0 EXTREME_MUFU_CE=0 EXTREME_FP8_WGRAD=0 EXTREME_FUSE_QGKV=0
export EPIC_QUACK_TILEMAP_OWNER_COUNTER_DIR=$OUT/quack_counts; mkdir -p $EPIC_QUACK_TILEMAP_OWNER_COUNTER_DIR
export KF_ROUTER_BIAS_MODE=prop KF_ROUTER_BIAS_PROP_LR=1e-3 KF_ROUTER_LR_MULT=0.3
export RBIAS_PRELOAD=$OUT/step_0016000.pt RBIAS_TRAINER=$D_CO/train_owner_generic_rbias2.py
export RBIAS_TRAINER_SHA=31b2e4f4e4ea523e0f3016837e68adf4c5f0c4e591aec9a5bef28071c07403e9
export FMT_ROWS=/opt/fd1t/fmt_v4_1/rows.u16 FMT_EVERY=250
if [ $MODE = prof ]; then STOP=${PSTOP:-16008}; SAVEARG=--no-save; export KF_VAL_EVERY=0 KF_STRICT_VAL=0   # prof: timing/profiler env passed in by the caller (KF_TIMING_AT, KF_PROFILE_AT, ...) + any EXTREME_* overrides in OVERRIDES
elif [ $MODE = smoke ]; then STOP=16020; SAVEARG=--no-save; export KF_VAL_EVERY=0 KF_STRICT_VAL=0   # smoke: only the chunks already copied
elif [ $MODE = gate ]; then STOP=16010; SAVEARG=--no-save; export KF_VAL_EVERY=0 KF_STRICT_VAL=0
else STOP=202656; SAVEARG="--save-every 500"
  export KF_VAL_EVERY=250 KF_STRICT_VAL=1 KF_VAL_DIR=/opt/fd1t/reels_s1/heldout_v1 KF_VAL_DOCS=150 KF_VAL_TOK=/opt/fd1t/tok/bpe65536_r1.json; fi
[ -n "${OVERRIDES:-}" ] && eval "export $OVERRIDES"   # e.g. OVERRIDES="EXTREME_OFFLOAD_3D_MASTERS=12 KF_CE_CHUNK=65536"
cd /opt/keyframe-v12-20261106
echo "$(date -u +%FT%TZ) start $MODE stop=$STOP" > $LOG
flock /opt/pretrain_next/.gpu_lock /opt/te-venv/bin/python $K/kl_entry.py --out $OUT --reels /opt/fd1t/reels_s1 --mix "$MIX" \
  --cfg $EXT_ROOT/configs/full_C_d3072_L26_e80x768k2.json --steps 238419 --stop-step $STOP --micro 16 --accum 64 --lr 4e-4 --emb-lr 3e-4 \
  --router-bias-lr 3e-3 --warmup 2000 --seed 20261130 --decay-steps 35763 --share-gpu --resume $SAVEARG >> $LOG 2>&1
echo "$(date -u +%FT%TZ) rc=$? RUN_DONE $MODE" >> $LOG
