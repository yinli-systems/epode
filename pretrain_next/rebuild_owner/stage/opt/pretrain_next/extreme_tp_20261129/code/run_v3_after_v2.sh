#!/usr/bin/env bash
# Seamless V3 Zero-Cast Chainer: waits for V2 2M/4M runs to finish, then runs V3 (`addfork3_rlin` zero-cast)
# eliminating the remaining 129.5 ms/step `copy/native_cast_layout` bottleneck!
set -uo pipefail

EXT_ROOT=/opt/pretrain_next/extreme_tp_20261129
SHM_ROOT=/dev/shm/extreme_tp_20261129
CMP=/opt/pretrain_next/epic15a19_20261129/deepopt/tools/compare_deep.py
ANA=/opt/pretrain_next/epic15a19_20261129/deepopt/tools/analyze_trace.py
REF=/opt/pretrain_next/epic15a19_20261129/runs/own120_C_m12_tm
TMAP=$EXT_ROOT/results/SELECTED_MAP_C_ALL.json

echo "[$(date -u +%FT%TZ)] V3 Chainer: waiting for final_pipeline.sh (V2 2M & 4M runs) to finish..."
while ps -ef | grep -q "[r]un_final_pipeline.sh"; do
  sleep 4
done
echo "[$(date -u +%FT%TZ)] V2 2M & 4M runs complete! Activating extreme_v3_staged.py -> extreme_v2.py..."
cp "$EXT_ROOT/code/extreme_v3_staged.py" "$EXT_ROOT/code/extreme_v2.py"

# Free bulky temporary trace files from V2 run in /dev/shm before V3 runs (gates/logs already saved in EXT_ROOT/results!)
rm -f "$SHM_ROOT/runs/ext_v2_champ_120"/dp_trace_*.json 2>/dev/null || true

COMMON_ENV=(
  "EPIC15A19_C_TILEMAP=$TMAP"
  "DEEPOPT_BIDIR_COLL=1" "NCCL_PROTO=Simple" "NCCL_MIN_NCHANNELS=32" "NCCL_MAX_NCHANNELS=32"
  "DEEPOPT_FUSED_TQ=1" "DEEPOPT_FORK=1" "DEEPOPT_ROUTE=1" "DEEPOPT_RPOST=1" "DEEPOPT_ATTN=1" "DEEPOPT_NS=1"
  "EXTREME_ENABLE=1" "EXTREME_MOE_V2=1" "EXTREME_FUSE_ADD2=1" "EXTREME_QK_V2=1"
  "EXTREME_RLIN_V2=1" "EXTREME_HEAD_V2=1" "EXTREME_GC_AT_STEP=3" "EXTREME_LAZY_PIN=1" "EXTREME_OVERLAP_RS=1"
)

echo "[$(date -u +%FT%TZ)] Launching V3 Canonical 120-Step 1M-Batch Run (ext_v3_champ_120) + Step 14..15 GPU Trace..."
"$EXT_ROOT/code/run_extreme_2gpu.sh" ext_v3_champ_120 8 32 120 \
  KF_MICRO_SCHEDULE=14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,14,8,8,8,8 \
  DEEPOPT_PROFILE=14:2:gpu "${COMMON_ENV[@]}"

/opt/te-venv/bin/python "$CMP" "$REF" "$SHM_ROOT/runs/ext_v3_champ_120" | tee "$EXT_ROOT/results/gate_v3_champ_120.json"

CUDA_VISIBLE_DEVICES="" taskset -c 64-95 /opt/te-venv/bin/python "$ANA" \
  --out "$EXT_ROOT/results/prof_v3_champ_gpu14.json" --steps 2 \
  "$SHM_ROOT/runs/ext_v3_champ_120"/dp_trace_gpu14.rank0.json \
  "$SHM_ROOT/runs/ext_v3_champ_120"/dp_trace_gpu14.rank1.json || true

echo "[$(date -u +%FT%TZ)] Launching V3 2M Global Batch (ext_v3_batch2m_s20, 20 steps)..."
S2M=$(python3 -c "print(','.join(['14']*32 + ['8']*8))")
"$EXT_ROOT/code/run_extreme_2gpu.sh" ext_v3_batch2m_s20 8 64 20 "KF_MICRO_SCHEDULE=$S2M" "${COMMON_ENV[@]}"
grep -v "\"event\": \"step_audit\"" "$SHM_ROOT/runs/ext_v3_batch2m_s20/log.jsonl" | tee "$EXT_ROOT/results/log_v3_batch2m.jsonl"

echo "[$(date -u +%FT%TZ)] Launching V3 4M Global Batch (ext_v3_batch4m_s20, 20 steps — Flagship 1T Critical Batch)..."
S4M=$(python3 -c "print(','.join(['14']*72 + ['8']*2))")
"$EXT_ROOT/code/run_extreme_2gpu.sh" ext_v3_batch4m_s20 8 128 20 "KF_MICRO_SCHEDULE=$S4M" "${COMMON_ENV[@]}"
grep -v "\"event\": \"step_audit\"" "$SHM_ROOT/runs/ext_v3_batch4m_s20/log.jsonl" | tee "$EXT_ROOT/results/log_v3_batch4m.jsonl"

echo "V3_ALL_COMPLETE"
