#!/bin/bash
# run_pilot_score.sh (EVAL pod; 2026-12-03 11:40Z): pilot_score.py on a free GPU of our set (0,1,2,4; same lock as the evals).
D=/opt/flag_eval; P=$D/know_pilot
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home TRITON_CACHE_DIR=/opt/cache/triton \
  TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_ENABLE_HF_TRANSFER=0 \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
while true; do
  for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v S=" 0 1 2 4 " '$2 < 1024 && index(S, " " $1 " ") {print $1}'); do
    mkdir $D/gpu_lock/$g 2>/dev/null && { G=$g; break 2; }
  done
  sleep 20
done
echo "$(date -u +%T) GPU $G" > $P/score.log
CUDA_VISIBLE_DEVICES=$G nice -n 5 /opt/omni-tide-20261102/.venv/bin/python $P/pilot_score.py $P/pilot_scores.json >> $P/score.log 2>&1
echo "$(date -u +%T) rc=$?" >> $P/score.log; rmdir $D/gpu_lock/$G
