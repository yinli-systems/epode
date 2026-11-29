#!/bin/bash
# new pod: wait for a GPU with < 20 GB used, take the shared lock, label in reverse file order
cd /opt/pretrain_next/data1t
for seg in $(seq 1 40); do
  until G=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F", " "\$2<20000{print \$1; exit}"); [ -n "$G" ]; do sleep 60; done
  flock /opt/pretrain_next/.gpu_lock env CUDA_VISIBLE_DEVICES=$G REVERSE=1 GPU_UTIL=0.85 MAX_LEN=8192 ATTN_BACKEND=TRITON_ATTN VLLM_USE_DEEP_GEMM=0 DG_JIT_CACHE_DIR=/opt/pretrain_next/data1t/cache/dg /opt/vllm-venv/bin/python code/judge_v2.py run judge/prompts judge/labels_v2_new models/qwen3_30b_fp8 --minutes 28 > logs/judge_v2_new_seg$seg.log 2>&1
  grep -q SEGMENT_END logs/judge_v2_new_seg$seg.log || { echo "$(date -u) finished at seg $seg"; break; }
done
