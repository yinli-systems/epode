#!/bin/bash
# run_test_fast_ll.sh (EVAL pod; 2026-12-03 11:30Z): test_fast_ll.py on the step-2000 export, free GPU of our set (same lock).
D=/opt/flag_eval
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  TRITON_CACHE_DIR=/opt/cache/triton HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
while true; do
  for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v S=" 0 1 2 4 " '$2 < 1024 && index(S, " " $1 " ") {print $1}'); do
    mkdir $D/gpu_lock/$g 2>/dev/null && { G=$g; break 2; }
  done
  sleep 15
done
M=${1:-fast}; LG=$D/results/test_fast_ll_$M.log
echo "$(date -u +%T) GPU $G" > $LG
CUDA_VISIBLE_DEVICES=$G /opt/omni-tide-20261102/.venv/bin/python $D/test_fast_ll.py $D/ckpt/step_0002000.pt $D/results/test_fast_ll_$M.json $M >> $LG 2>&1
echo "$(date -u +%T) rc=$?" >> $LG; rmdir $D/gpu_lock/$G
