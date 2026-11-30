#!/usr/bin/env bash
# Final Autonomous Benchmark, 120-Step Canonical Proof, Post-V2 Trace, & 2M/4M Scaling Suite
set -uo pipefail

EXT_ROOT=/opt/pretrain_next/extreme_tp_20261129
SHM_ROOT=/dev/shm/extreme_tp_20261129
CMP=/opt/pretrain_next/epic15a19_20261129/deepopt/tools/compare_deep.py
ANA=/opt/pretrain_next/epic15a19_20261129/deepopt/tools/analyze_trace.py
REF=/opt/pretrain_next/epic15a19_20261129/runs/own120_C_m12_tm
TMAP=$EXT_ROOT/results/SELECTED_MAP_C_ALL.json

COMMON_ENV=(
  "EPIC15A19_C_TILEMAP=$TMAP"
  "DEEPOPT_BIDIR_COLL=1" "NCCL_PROTO=Simple" "NCCL_MIN_NCHANNELS=32" "NCCL_MAX_NCHANNELS=32"
  "DEEPOPT_FUSED_TQ=1" "DEEPOPT_FORK=1" "DEEPOPT_ROUTE=1" "DEEPOPT_RPOST=1" "DEEPOPT_ATTN=1" "DEEPOPT_NS=1"
  "EXTREME_ENABLE=1" "EXTREME_MOE_V2=1" "EXTREME_FUSE_ADD2=1" "EXTREME_QK_V2=1"
  "EXTREME_RLIN_V2=1" "EXTREME_HEAD_V2=1" "EXTREME_GC_AT_STEP=3" "EXTREME_LAZY_PIN=1" "EXTREME_OVERLAP_RS=1"
)

echo "[$(date -u +%FT%TZ)] Stage 3B: Testing UNIFORM 16x16 (ext_v2_m16_ovl_s50) with Dynamo lifetime drops..."
M16_OK=0
if "$EXT_ROOT/code/run_extreme_2gpu.sh" ext_v2_m16_ovl_s50 16 16 50 "${COMMON_ENV[@]}"; then
  M16_OK=1
  /opt/te-venv/bin/python "$CMP" "$REF" "$SHM_ROOT/runs/ext_v2_m16_ovl_s50" | tee "$EXT_ROOT/results/gate_v2_m16_ovl_s50.json"
else
  echo "[$(date -u +%FT%TZ)] 16x16 still hit memory ceiling; testing 14x16+8x4 (ext_v2_m14_ovl_s50, max_micro=14)..."
  if "$EXT_ROOT/code/run_extreme_2gpu.sh" ext_v2_m14_ovl_s50 8 32 50 \
    KF_MICRO_SCHEDULE=14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,8,8,8,8 "${COMMON_ENV[@]}"; then
    /opt/te-venv/bin/python "$CMP" "$REF" "$SHM_ROOT/runs/ext_v2_m14_ovl_s50" | tee "$EXT_ROOT/results/gate_v2_m14_ovl_s50.json"
  fi
fi

# Select overall winning 1M-batch schedule (m12 vs m16 vs m14)
WIN_MODE=$(/opt/te-venv/bin/python - << 'PYEOF'
import json, os, statistics
cands = [
    ('m12', '/opt/pretrain_next/extreme_tp_20261129/results/gate_v2_m12_ovl_s50.json'),
    ('m16', '/opt/pretrain_next/extreme_tp_20261129/results/gate_v2_m16_ovl_s50.json'),
    ('m14', '/opt/pretrain_next/extreme_tp_20261129/results/gate_v2_m14_ovl_s50.json'),
]
best_name, best_med = 'm12', -1.0
for name, p in cands:
    if not os.path.exists(p):
        continue
    d = json.load(open(p))
    r = next(iter(d['runs'].values()))
    if not r.get('numerics_passed'):
        continue
    w = [v for k, v in r['tok_s_windows'].items() if int(k) >= 20]
    med = statistics.median(w) if w else -1.0
    if med > best_med:
        best_med, best_name = med, name
print(f"{best_name}:{round(best_med)}")
PYEOF
)
CHAMP=${WIN_MODE%%:*}
echo "[$(date -u +%FT%TZ)] Selected 1M-batch Champion = $WIN_MODE ! Launching Canonical 120-Step Run + Step 14..15 GPU Trace..."

if [ "$CHAMP" = "m16" ]; then
  "$EXT_ROOT/code/run_extreme_2gpu.sh" ext_v2_champ_120 16 16 120 DEEPOPT_PROFILE=14:2:gpu "${COMMON_ENV[@]}"
  BASE_MICRO=16; BASE_ACC2M=32; BASE_ACC4M=64; SCHED_2M=""; SCHED_4M=""
elif [ "$CHAMP" = "m14" ]; then
  "$EXT_ROOT/code/run_extreme_2gpu.sh" ext_v2_champ_120 8 32 120 \
    KF_MICRO_SCHEDULE=14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,8,8,8,8 \
    DEEPOPT_PROFILE=14:2:gpu "${COMMON_ENV[@]}"
  BASE_MICRO=8; BASE_ACC2M=64; BASE_ACC4M=128
  SCHED_2M="KF_MICRO_SCHEDULE=14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,8" # fallback below
else
  "$EXT_ROOT/code/run_extreme_2gpu.sh" ext_v2_champ_120 8 32 120 \
    KF_MICRO_SCHEDULE=12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,12,8,8 \
    DEEPOPT_PROFILE=14:2:gpu "${COMMON_ENV[@]}"
  BASE_MICRO=12; BASE_ACC2M=42; BASE_ACC4M=84
fi

echo "[$(date -u +%FT%TZ)] Canonical 120-Step Run Complete! Running compare_deep..."
/opt/te-venv/bin/python "$CMP" "$REF" "$SHM_ROOT/runs/ext_v2_champ_120" | tee "$EXT_ROOT/results/gate_v2_champ_120.json"

if [ -f "$ANA" ] && ls "$SHM_ROOT/runs/ext_v2_champ_120"/dp_trace_*.json >/dev/null 2>&1; then
  /opt/te-venv/bin/python "$ANA" "$SHM_ROOT/runs/ext_v2_champ_120"/dp_trace_*.json > "$EXT_ROOT/results/prof_v2_champ_gpu14.json" 2>/dev/null || true
fi

# Stage 5: Measure 2M (512 rows = 2,097,152 tok/step) and 4M (1024 rows = 4,194,304 tok/step) Global Batch Throughput!
echo "[$(date -u +%FT%TZ)] Stage 5A: Measuring 2M Global Batch (2,097,152 tok/step, 30 steps)..."
if [ "$CHAMP" = "m16" ]; then
  "$EXT_ROOT/code/run_extreme_2gpu.sh" ext_v2_batch2m_s30 16 32 30 "${COMMON_ENV[@]}"
elif [ "$CHAMP" = "m14" ]; then
  S2M=$(python3 -c "print(','.join(['14']*32 + ['8']*8))")
  "$EXT_ROOT/code/run_extreme_2gpu.sh" ext_v2_batch2m_s30 8 64 30 "KF_MICRO_SCHEDULE=$S2M" "${COMMON_ENV[@]}"
else
  S2M=$(python3 -c "print(','.join(['12']*40 + ['8']*4))")
  "$EXT_ROOT/code/run_extreme_2gpu.sh" ext_v2_batch2m_s30 8 64 30 "KF_MICRO_SCHEDULE=$S2M" "${COMMON_ENV[@]}"
fi
grep -v "\"event\": \"step_audit\"" "$SHM_ROOT/runs/ext_v2_batch2m_s30/log.jsonl" | tee "$EXT_ROOT/results/log_batch2m.jsonl"

echo "[$(date -u +%FT%TZ)] Stage 5B: Measuring 4M Global Batch (4,194,304 tok/step — 1T Flagship Critical Batch, 20 steps)..."
if [ "$CHAMP" = "m16" ]; then
  "$EXT_ROOT/code/run_extreme_2gpu.sh" ext_v2_batch4m_s20 16 64 20 "${COMMON_ENV[@]}"
elif [ "$CHAMP" = "m14" ]; then
  S4M=$(python3 -c "print(','.join(['14']*72 + ['8']*2))")
  "$EXT_ROOT/code/run_extreme_2gpu.sh" ext_v2_batch4m_s20 8 128 20 "KF_MICRO_SCHEDULE=$S4M" "${COMMON_ENV[@]}"
else
  S4M=$(python3 -c "print(','.join(['12']*84 + ['8']*2))")
  "$EXT_ROOT/code/run_extreme_2gpu.sh" ext_v2_batch4m_s20 8 128 20 "KF_MICRO_SCHEDULE=$S4M" "${COMMON_ENV[@]}"
fi
grep -v "\"event\": \"step_audit\"" "$SHM_ROOT/runs/ext_v2_batch4m_s20/log.jsonl" | tee "$EXT_ROOT/results/log_batch4m.jsonl"

echo "FINAL_PIPELINE_ALL_DONE"
