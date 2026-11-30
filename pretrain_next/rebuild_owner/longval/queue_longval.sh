#!/bin/bash
# Long-range lossless acceptance: C (deepopt C) then final v3 (v3 + DEEPOPT_NS=0 + FA_DISABLE_2CTA=1), 2000 steps each,
# same seed / data (longval reels) / LR schedule (production: matrix LR 3e-4, emb 3e-4, router bias 3e-3, warmup 2000),
# val loss + BPB every 250 steps on longval/data/val (held-out source files). No checkpoints. GPU pause flag set for the
# whole queue and removed at the end (also on failure).
set -u
R=/opt/pretrain_next/rebuild_owner; L=$R/longval; E=/opt/pretrain_next/epic15a19_20261129; D=$E/deepopt; X=/opt/pretrain_next/extreme_tp_20261129
S12=12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,8,8
S14=14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,8,8,8,8
MIX="en=0.45,code=0.30,math=0.15,zh=0.10"
COMMON="REELS=$L/data/reels MIX=$MIX STEPS=100000 LR=3e-4 EMB_LR=3e-4 RB_LR=3e-3 WARMUP=2000 SEED=20261130 KF_VAL_EVERY=250 KF_VAL_DIR=$L/data/val KF_VAL_DOCS=300 KF_STRICT_VAL=0"
say(){ echo "[$(date -u +%FT%TZ)] $* load=$(cut -d' ' -f1-3 /proc/loadavg)"; }
cleanup(){ rm -f /dev/shm/pause_emb_gpu; say "pause flag removed"; }
trap cleanup EXIT
touch /dev/shm/pause_emb_gpu
for i in $(seq 1 60); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 2; done
say LONGVAL_BEGIN apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
if [ "${SKIP_C:-0}" != 1 ]; then
  DP_YIELD=0 bash $D/tools/gpu_job.sh lv2000_C 2000 16000 KF_MICRO_SCHEDULE=$S12 EPIC15A19_C_TILEMAP=$E/results/tilemap_c/SELECTED_MAP_C.json \
    DEEPOPT_BIDIR_COLL=1 NCCL_PROTO=Simple NCCL_MIN_NCHANNELS=64 NCCL_MAX_NCHANNELS=64 DEEPOPT_FUSED_TQ=1 DEEPOPT_FORK=1 DEEPOPT_ROUTE=1 DEEPOPT_RPOST=1 DEEPOPT_ATTN=1 $COMMON
  say lv2000_C rc=$?
fi
timeout -k 60 16000 $X/code/run_extreme_2gpu.sh lv2000_v3 8 32 2000 KF_MICRO_SCHEDULE=$S14 EPIC15A19_C_TILEMAP=$X/results/SELECTED_MAP_C_ALL.json \
  DEEPOPT_BIDIR_COLL=1 NCCL_PROTO=Simple NCCL_MIN_NCHANNELS=32 NCCL_MAX_NCHANNELS=32 DEEPOPT_FUSED_TQ=1 DEEPOPT_FORK=1 DEEPOPT_ROUTE=1 DEEPOPT_RPOST=1 DEEPOPT_ATTN=1 \
  DEEPOPT_NS=0 FA_DISABLE_2CTA=1 EXTREME_ENABLE=1 EXTREME_MOE_V2=1 EXTREME_FUSE_ADD2=1 EXTREME_QK_V2=1 EXTREME_RLIN_V2=1 EXTREME_HEAD_V2=1 \
  EXTREME_GC_AT_STEP=3 EXTREME_LAZY_PIN=1 EXTREME_OVERLAP_RS=1 $COMMON
say lv2000_v3 rc=$?
say LONGVAL_END
