#!/usr/bin/env bash
# Autonomous GPU Benchmark & Gate Pipeline (Stages 1 -> 2 -> 3)
set -uo pipefail

EXT_ROOT=/opt/pretrain_next/extreme_tp_20261129
SHM_ROOT=/dev/shm/extreme_tp_20261129
CMP=/opt/pretrain_next/epic15a19_20261129/deepopt/tools/compare_deep.py
REF=/opt/pretrain_next/epic15a19_20261129/runs/own120_C_m12_tm
TMAP=$EXT_ROOT/results/SELECTED_MAP_C_ALL.json

echo "[$(date -u +%FT%TZ)] Stage 1: waiting for active ext_v2_m12_s50 to finish..."
while ps -ef | grep -q "[r]un_extreme_2gpu.sh ext_v2_m12_s50"; do
  sleep 3
done

echo "[$(date -u +%FT%TZ)] Stage 1 finished! Running compare_deep gate..."
/opt/te-venv/bin/python "$CMP" "$REF" "$SHM_ROOT/runs/ext_v2_m12_s50" | tee "$EXT_ROOT/results/gate_v2_m12_s50.json"

echo "[$(date -u +%FT%TZ)] Stage 2: launching ext_v2_m12_ovl_s50 (EXTREME_OVERLAP_RS=1, ch32)..."
"$EXT_ROOT/code/run_extreme_2gpu.sh" ext_v2_m12_ovl_s50 8 32 50 \
  KF_MICRO_SCHEDULE=12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,8,8 \
  EPIC15A19_C_TILEMAP="$TMAP" \
  DEEPOPT_BIDIR_COLL=1 NCCL_PROTO=Simple NCCL_MIN_NCHANNELS=32 NCCL_MAX_NCHANNELS=32 \
  DEEPOPT_FUSED_TQ=1 DEEPOPT_FORK=1 DEEPOPT_ROUTE=1 DEEPOPT_RPOST=1 DEEPOPT_ATTN=1 DEEPOPT_NS=1 \
  EXTREME_ENABLE=1 EXTREME_MOE_V2=1 EXTREME_FUSE_ADD2=1 EXTREME_QK_V2=1 EXTREME_RLIN_V2=1 \
  EXTREME_HEAD_V2=1 EXTREME_GC_AT_STEP=3 EXTREME_LAZY_PIN=1 EXTREME_OVERLAP_RS=1

echo "[$(date -u +%FT%TZ)] Stage 2 finished! Running compare_deep gate..."
/opt/te-venv/bin/python "$CMP" "$REF" "$SHM_ROOT/runs/ext_v2_m12_ovl_s50" | tee "$EXT_ROOT/results/gate_v2_m12_ovl_s50.json"

# Pick faster gate-passing overlap config between Stage 1 and Stage 2
read -r BEST_OVL BEST_CH < <(/opt/te-venv/bin/python - << 'PYEOF'
import json, statistics
def score(p):
    d = json.load(open(p))
    r = next(iter(d['runs'].values()))
    if not r.get('numerics_passed'):
        return -1.0
    w = [v for k, v in r['tok_s_windows'].items() if int(k) >= 20]
    return statistics.median(w) if w else -1.0
s1 = score('/opt/pretrain_next/extreme_tp_20261129/results/gate_v2_m12_s50.json')
s2 = score('/opt/pretrain_next/extreme_tp_20261129/results/gate_v2_m12_ovl_s50.json')
if s2 > s1:
    print("1 32")
else:
    print("0 64")
PYEOF
)
echo "[$(date -u +%FT%TZ)] Selected BEST_OVL=$BEST_OVL BEST_CH=$BEST_CH for Stage 3!"

echo "[$(date -u +%FT%TZ)] Stage 3: launching ext_v2_m16_s50 (UNIFORM 16x16 = 1,048,576 tok/step)..."
if "$EXT_ROOT/code/run_extreme_2gpu.sh" ext_v2_m16_s50 16 16 50 \
  EPIC15A19_C_TILEMAP="$TMAP" \
  DEEPOPT_BIDIR_COLL=1 NCCL_PROTO=Simple NCCL_MIN_NCHANNELS="$BEST_CH" NCCL_MAX_NCHANNELS="$BEST_CH" \
  DEEPOPT_FUSED_TQ=1 DEEPOPT_FORK=1 DEEPOPT_ROUTE=1 DEEPOPT_RPOST=1 DEEPOPT_ATTN=1 DEEPOPT_NS=1 \
  EXTREME_ENABLE=1 EXTREME_MOE_V2=1 EXTREME_FUSE_ADD2=1 EXTREME_QK_V2=1 EXTREME_RLIN_V2=1 \
  EXTREME_HEAD_V2=1 EXTREME_GC_AT_STEP=3 EXTREME_LAZY_PIN=1 EXTREME_OVERLAP_RS="$BEST_OVL"; then
  echo "[$(date -u +%FT%TZ)] Stage 3 (16x16) succeeded! Running compare_deep gate..."
  /opt/te-venv/bin/python "$CMP" "$REF" "$SHM_ROOT/runs/ext_v2_m16_s50" | tee "$EXT_ROOT/results/gate_v2_m16_s50.json"
else
  echo "[$(date -u +%FT%TZ)] Stage 3 (16x16) hit VRAM limit; testing 14x16+16x2 (18 microbatches)..."
  "$EXT_ROOT/code/run_extreme_2gpu.sh" ext_v2_m14_s50 8 32 50 \
    KF_MICRO_SCHEDULE=14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,16,16 \
    EPIC15A19_C_TILEMAP="$TMAP" \
    DEEPOPT_BIDIR_COLL=1 NCCL_PROTO=Simple NCCL_MIN_NCHANNELS="$BEST_CH" NCCL_MAX_NCHANNELS="$BEST_CH" \
    DEEPOPT_FUSED_TQ=1 DEEPOPT_FORK=1 DEEPOPT_ROUTE=1 DEEPOPT_RPOST=1 DEEPOPT_ATTN=1 DEEPOPT_NS=1 \
    EXTREME_ENABLE=1 EXTREME_MOE_V2=1 EXTREME_FUSE_ADD2=1 EXTREME_QK_V2=1 EXTREME_RLIN_V2=1 \
    EXTREME_HEAD_V2=1 EXTREME_GC_AT_STEP=3 EXTREME_LAZY_PIN=1 EXTREME_OVERLAP_RS="$BEST_OVL"
  /opt/te-venv/bin/python "$CMP" "$REF" "$SHM_ROOT/runs/ext_v2_m14_s50" | tee "$EXT_ROOT/results/gate_v2_m14_s50.json"
fi

echo "ALL_STAGES_1_TO_3_COMPLETE"
