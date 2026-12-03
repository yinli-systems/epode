#!/bin/bash
# run_bpb_check.sh (EVAL pod; 2026-12-03 05:40Z): run bpb_check.py on the step-1000 export on a free A40 (same claim/lock as run_step_eval.sh).
set -u; D=/opt/flag_eval; O=$D/results/bpbcheck_step1000.log
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  TRITON_CACHE_DIR=/opt/cache/triton PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv \
  TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
mkdir -p $D/gpu_lock
while true; do
  for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 1024 {print $1}'); do
    mkdir $D/gpu_lock/$g 2>/dev/null && { G=$g; break 2; }
  done
  sleep 30
done
echo "$(date -u +%T) GPU $G" > $O
CUDA_VISIBLE_DEVICES=$G nice -n 5 /opt/omni-tide-20261102/.venv/bin/python $D/bpb_check.py $D/ckpt/step_0001000.pt >> $O 2>&1
echo "$(date -u +%T) rc=$?" >> $O; rmdir $D/gpu_lock/$G
