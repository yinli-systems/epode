#!/bin/bash
# run_gen_examples.sh STEP (EVAL pod; 2026-12-03 10:10Z): gen_examples.py on a free GPU of our set (0,1,2,4; same lock as run_step_eval).
set -u; S=$(printf %07d $1); D=/opt/flag_eval; O=$D/results/samples_step$S.md; LOG=$D/results/samples_step$S.log
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home TRITON_CACHE_DIR=/opt/cache/triton \
  TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
while true; do
  for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v S=" 0 1 2 4 " '$2 < 1024 && index(S, " " $1 " ") {print $1}'); do
    mkdir $D/gpu_lock/$g 2>/dev/null && { G=$g; break 2; }
  done
  sleep 15
done
echo "$(date -u +%T) GPU $G" > $LOG
CUDA_VISIBLE_DEVICES=$G /opt/omni-tide-20261102/.venv/bin/python $D/gen_examples.py $D/ckpt/step_$S.pt $O >> $LOG 2>&1
echo "$(date -u +%T) rc=$?" >> $LOG; rmdir $D/gpu_lock/$G
