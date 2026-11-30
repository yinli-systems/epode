#!/bin/bash
# rebuild_owner main validation queue (each GPU job takes /opt/pretrain_next/.gpu_lock itself; started with nohup setsid).
# 1 U3/U4 units  2 generic reference 30 steps  3 owner/QuACK (stack A) 120  4 deepopt C 120 x2 (C-vs-C drift)
# 5 extreme v3 1M 120 (two runs)  6 v3 2M / 4M 20 steps
set -u
R=/opt/pretrain_next/rebuild_owner; E=/opt/pretrain_next/epic15a19_20261129; D=$E/deepopt; X=/opt/pretrain_next/extreme_tp_20261129
CFG=$E/configs/full_C_d3072_L26_e80x768k2.json
S12=12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,8,8
S14=14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,8,8,8,8
TM_C=$E/results/tilemap_c/SELECTED_MAP_C.json; TM_ALL=$X/results/SELECTED_MAP_C_ALL.json
CV="DEEPOPT_BIDIR_COLL=1 NCCL_PROTO=Simple NCCL_MIN_NCHANNELS=64 NCCL_MAX_NCHANNELS=64 DEEPOPT_FUSED_TQ=1 DEEPOPT_FORK=1 DEEPOPT_ROUTE=1 DEEPOPT_RPOST=1 DEEPOPT_ATTN=1"
V3=(EPIC15A19_C_TILEMAP=$TM_ALL DEEPOPT_BIDIR_COLL=1 NCCL_PROTO=Simple NCCL_MIN_NCHANNELS=32 NCCL_MAX_NCHANNELS=32
    DEEPOPT_FUSED_TQ=1 DEEPOPT_FORK=1 DEEPOPT_ROUTE=1 DEEPOPT_RPOST=1 DEEPOPT_ATTN=1 DEEPOPT_NS=1
    EXTREME_ENABLE=1 EXTREME_MOE_V2=1 EXTREME_FUSE_ADD2=1 EXTREME_QK_V2=1 EXTREME_RLIN_V2=1 EXTREME_HEAD_V2=1
    EXTREME_GC_AT_STEP=3 EXTREME_LAZY_PIN=1 EXTREME_OVERLAP_RS=1)
T=${TAG:-r1}
say(){ echo "[$(date -u +%FT%TZ)] $*"; }
step(){ [[ ",${ONLY:-all}," == *",$1,"* || "${ONLY:-all}" == all ]]; }
say QUEUE_BEGIN $T
if step units; then
  ( cd /opt/keyframe-v12-20261106; source $R/tools/owner_env.sh; export CUDA_VISIBLE_DEVICES=0 UNITS=U3,U4
    $R/tools/gpu_job.sh $R/logs/units_u34_$T.log 2400 /opt/te-venv/bin/python $R/tests/test_owner_units_gpu.py $R/results/units_u34_$T.json ); say units rc=$?
fi
if step ref; then
  flock /opt/pretrain_next/.gpu_lock bash $E/code/run_full.sh gen30_C_$T $CFG 8 32 30 KF_TE_FUSE_WGRAD=1 EPIC_FUSED_SWIGLU=1 EPIC_CONTIG_TANGENTS=1 KF_CE_CHUNK=32768; say ref rc=$?
fi
if step own; then
  DP_YIELD=0 bash $D/tools/gpu_job.sh own120_A_$T 120 1800 KF_MICRO_SCHEDULE=$S12 EPIC15A19_C_TILEMAP=$TM_C; say own rc=$?
fi
if step dpc; then
  for i in 1 2; do DP_YIELD=0 bash $D/tools/gpu_job.sh dpC120_${T}_$i 120 1800 KF_MICRO_SCHEDULE=$S12 EPIC15A19_C_TILEMAP=$TM_C $CV; say dpc$i rc=$?; done
fi
if step v3; then
  for i in 1 2; do $X/code/run_extreme_2gpu.sh v3_1M_${T}_$i 8 32 120 KF_MICRO_SCHEDULE=$S14 "${V3[@]}"; say v3_$i rc=$?; done
fi
if step big; then
  $X/code/run_extreme_2gpu.sh v3_2M_$T 8 64 20 KF_MICRO_SCHEDULE=$(python3 -c "print(','.join(['14']*32+['8']*8))") "${V3[@]}"; say v3_2M rc=$?
  $X/code/run_extreme_2gpu.sh v3_4M_$T 8 128 20 KF_MICRO_SCHEDULE=$(python3 -c "print(','.join(['14']*72+['8']*2))") "${V3[@]}"; say v3_4M rc=$?
fi
say QUEUE_END $T
