#!/bin/bash
cd /opt/pretrain_next/data1t
for seg in $(seq 1 40); do
  flock /opt/pretrain_next/.epode_gpu_lock_data env GPU_UTIL=0.20 MAX_LEN=8192 ATTN_BACKEND=TRITON_ATTN VLLM_USE_DEEP_GEMM=0 DG_JIT_CACHE_DIR=/opt/pretrain_next/data1t/cache/dg /opt/vllm-venv/bin/python code/judge_v2.py run judge/prompts judge/labels_v2 models/qwen3_30b_fp8 --minutes 28 > logs/judge_v2_seg$seg.log 2>&1
  grep -q SEGMENT_END logs/judge_v2_seg$seg.log && continue; grep -q "Free memory on device" logs/judge_v2_seg$seg.log && { sleep 300; continue; }; echo "$(date -u) finished at seg $seg"; break
done
