#!/bin/bash
# V5 step A: antigravity's extreme_v4 entry measured on OUR baseline settings (NS=0, FA 1CTA, real data hashes, micro 14),
# 30-step gate vs v3fix_1M_fa1cta + early speed; then bundle ablations (each bundle off) to attribute gains.
set -u
R=/opt/pretrain_next/rebuild_owner; X=/opt/pretrain_next/extreme_tp_20261129
S14=14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,8,8,8,8
BASE="EPIC15A19_C_TILEMAP=$X/results/SELECTED_MAP_C_ALL.json DEEPOPT_BIDIR_COLL=1 NCCL_PROTO=Simple NCCL_MIN_NCHANNELS=32 NCCL_MAX_NCHANNELS=32 DEEPOPT_FUSED_TQ=1 DEEPOPT_FORK=1 DEEPOPT_ROUTE=1 DEEPOPT_RPOST=1 DEEPOPT_ATTN=1 DEEPOPT_NS=0 FA_DISABLE_2CTA=1 EXTREME_V4_ENABLE=1 EXTREME_FAST_DATA=0 EXTREME_GC_AT_STEP=3 EXTREME_LAZY_PIN=1 EXTREME_OVERLAP_RS=1"
say(){ echo "[$(date -u +%FT%TZ)] $*"; }
for spec in ${SPECS:-"v5a_all_s60:60:"}; do
  N=${spec%%:*}; rest=${spec#*:}; ST=${rest%%:*}; EXTRA=${rest#*:}
  ENTRY=$X/code/train_extreme_v4_entry.py $R/v5/run_v5_2gpu.sh $N 8 32 $ST KF_MICRO_SCHEDULE=$S14 $BASE ${EXTRA//,/ }; say $N rc=$?
done
say V5A_END
