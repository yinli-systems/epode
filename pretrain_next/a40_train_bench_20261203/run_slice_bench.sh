#!/bin/bash
# run_slice_bench.sh (EVAL pod; 2026-12-03 12:20Z): slice_bench.py on one free A40 of our set (0,1,2,4; same lock as the evals).
D=/opt/flag_eval; O=$D/a40_bench; mkdir -p $O
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRITON_CACHE_DIR=/opt/cache/triton PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
while true; do
  for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v S=" 0 1 2 4 " '$2 < 1024 && index(S, " " $1 " ") {print $1}'); do
    mkdir $D/gpu_lock/$g 2>/dev/null && { G=$g; break 2; }
  done
  sleep 15
done
echo "$(date -u +%T) GPU $G" > $O/slice.log
CUDA_VISIBLE_DEVICES=$G /opt/omni-tide-20261102/.venv/bin/python $O/slice_bench.py $O/slice.json >> $O/slice.log 2>&1
echo "$(date -u +%T) rc=$?" >> $O/slice.log; rmdir $D/gpu_lock/$G
