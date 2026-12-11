#!/bin/bash
# run_continuation.sh: launch script of Odyssey 15B's single-GPU continuation (1 x NVIDIA B300), as used from step 22,500 on.
# One process trains all 15.1B parameters: FP8 expert GEMMs (Transformer Engine, DeepGEMM), FlashAttention-4, fused kernels, and
# optimiser momentum plus 3D master weights offloaded to CPU memory (EXTREME_OFFLOAD_*).
# Hyper-parameters: 4M tokens per step (micro 16 x accum 64 rows of 4,097 tokens); peak LR 4e-4, embedding LR 3e-4, warmup 2,000;
# warmup-stable-decay with a 35,763-step decay; 238,419 planned steps, stable phase until step 202,656; seed 20261130.
# Router: proportional load-balancing bias (gain 1e-3) and a 0.3x router learning rate (KF_ROUTER_*), the fix described in the report.
# Format data: 1 in 250 training rows is replaced by a formatted row, deterministically in the global row index (kl_entry.py).
# Checkpoints every 500 steps; held-out validation (150 documents per data group) every 250 steps.
# Before the continuation started, MODE=gate replayed ten steps of the previous two-GPU run and required identical per-step data
# hashes and per-step loss differences below 2e-4.
# Paths are those of the training machine (/opt/...). The trainer and kernels are in odyssey/training/stack; the model shape is
# odyssey/configs (d 3,072, 26 layers, 80 experts x 768, top-2).
set -euo pipefail
MODE=run; TAG=_c
SRC_CK=${SRC_CK:-/opt/uh/r20340_run/step_0022000.pt}; S0=$(basename $SRC_CK .pt | sed 's/step_00*//')
R=/opt/fd1t/reels_s1_c20261210
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv \
  VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv TRITON_CACHE_DIR=/opt/cache/triton TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_home/ds
K=/opt/uh; EXT_ROOT=/opt/extreme_1gpu_20261203; D_CO=/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner
OUT=$K/r${S0}_$MODE$TAG; LOG=$K/r${S0}_$MODE$TAG.log
[ -e $OUT ] && { echo "OUT $OUT exists"; exit 2; }
[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && { echo "GPU busy"; exit 98; }
[ "$(stat -c %s $SRC_CK)" = 92028597429 ] || { echo "bad start ckpt size"; exit 1; }
mkdir -p $OUT; ln -s $SRC_CK $OUT/$(basename $SRC_CK)
MIXF=/opt/j4x/mix_v5.txt; [ "$(sha256sum $MIXF | cut -c1-16)" = bb01371c07911594 ] || { echo "mix sha mismatch"; exit 1; }
MIX=$(tr -d '\n' < $MIXF)
for c in $(echo "$MIX" | tr ',' '\n' | cut -d= -f1); do [ -f $R/$c/CHUNK.json ] || { echo "missing chunk $c"; exit 1; }; done
[ -f /opt/fd1t/reels_s1/heldout_v1/HELDOUT_V1_REPORT.json ] || { echo "missing heldout_v1"; exit 1; }   # heldout_v1 = jsonl files + report, no CHUNK.json
[ "$(sha256sum /opt/fd1t/fmt_v4_1/rows.u16 | cut -c1-16)" = 5202ef44645ea8fd ] || { echo "fmt rows sha mismatch"; exit 1; }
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
export RBIAS_PRELOAD=$OUT/$(basename $SRC_CK) RBIAS_TRAINER=$D_CO/train_owner_generic_rbias2.py
export RBIAS_TRAINER_SHA=31b2e4f4e4ea523e0f3016837e68adf4c5f0c4e591aec9a5bef28071c07403e9
export FMT_ROWS=/opt/fd1t/fmt_v4_1/rows.u16 FMT_EVERY=250
if [ $MODE = gate ]; then STOP=20010; SAVEARG=--no-save; export KF_VAL_EVERY=0 KF_STRICT_VAL=0
else STOP=202656; SAVEARG="--save-every 500"
  export KF_VAL_EVERY=250 KF_STRICT_VAL=1 KF_VAL_DIR=/opt/fd1t/reels_s1/heldout_v1 KF_VAL_DOCS=150 KF_VAL_TOK=/opt/fd1t/tok/bpe65536_r1.json; fi
[ -n "${OVERRIDES:-}" ] && eval "export $OVERRIDES"   # e.g. OVERRIDES="EXTREME_OFFLOAD_3D_MASTERS=12 KF_CE_CHUNK=65536"
cd /opt/keyframe-v12-20261106
echo "$(date -u +%FT%TZ) start $MODE stop=$STOP" > $LOG
flock /opt/pretrain_next/.gpu_lock /opt/te-venv/bin/python $K/kl_entry.py --out $OUT --reels $R --mix "$MIX" \
  --cfg $EXT_ROOT/configs/full_C_d3072_L26_e80x768k2.json --steps 238419 --stop-step $STOP --micro 16 --accum 64 --lr 4e-4 --emb-lr 3e-4 \
  --router-bias-lr 3e-3 --warmup 2000 --seed 20261130 --decay-steps 35763 --share-gpu --resume $SAVEARG >> $LOG 2>&1
echo "$(date -u +%FT%TZ) rc=$? RUN_DONE $MODE" >> $LOG
