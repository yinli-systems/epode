#!/bin/bash
# Epode pod: judge v2 (0-9 digit, logprob expectation, Qwen3-30B-A3B FP8) over judge/prompts -> judge/labels_v2 (resumable by id).
# Runs in 28-min segments under our GPU lock so other agents can grab the GPU between segments.
cd /opt/pretrain_next/data1t; PD=${1:-judge/prompts}; OUT=${2:-judge/labels_v2}; mkdir -p logs
for seg in $(seq 1 60); do
  L=logs/judge_v2b_$(basename $PD)_seg$seg.log
  flock /opt/pretrain_next/.epode_gpu_lock_data env GPU_UTIL=${GPU_UTIL:-0.45} MAX_LEN=8192 ATTN_BACKEND=TRITON_ATTN VLLM_USE_DEEP_GEMM=0 DG_JIT_CACHE_DIR=/opt/pretrain_next/data1t/cache/dg \
     /opt/vllm-venv/bin/python /opt/pretrain_next/data1t_v2/code/judge_v2.py run $PD $OUT models/qwen3_30b_fp8 x 28 > $L 2>&1
  grep -q SEGMENT_END $L && continue; grep -q "Free memory on device" $L && { sleep 300; continue; }
  echo "$(date -u) finished at seg $seg"; break
done
