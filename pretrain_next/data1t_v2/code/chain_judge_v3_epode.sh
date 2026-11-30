#!/bin/bash
# Epode: judge v3 (strict A/B/C/D) over judge/prompts_v3 -> judge/labels_v3, 28-min segments under our GPU lock.
# When stopping it, kill the python AND its VLLM::EngineCore child (an orphaned EngineCore keeps the lock + GPU memory).
cd /opt/pretrain_next/data1t; mkdir -p logs
for seg in $(seq 1 60); do
  L=logs/judge_v3_seg$seg.log
  flock /opt/pretrain_next/.epode_gpu_lock_data env GPU_UTIL=${GPU_UTIL:-0.45} MAX_LEN=8192 ATTN_BACKEND=TRITON_ATTN VLLM_USE_DEEP_GEMM=0 \
     /opt/vllm-venv/bin/python /opt/pretrain_next/data1t_v2/code/judge_v3.py run judge/prompts_v3 judge/labels_v3 models/qwen3_30b_fp8 28 > $L 2>&1
  grep -q SEGMENT_END $L && continue; grep -q "Free memory on device" $L && { sleep 300; continue; }
  echo "$(date -u) finished at seg $seg"; break
done
