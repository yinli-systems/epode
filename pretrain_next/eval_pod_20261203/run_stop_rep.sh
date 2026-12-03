#!/bin/bash
# run_stop_rep.sh STEP... (EVAL pod; 2026-12-03 10:35Z): stop_rep_test.py on each step, on a free GPU of our set (0,1,2,4; same lock).
D=/opt/flag_eval
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home TRITON_CACHE_DIR=/opt/cache/triton \
  TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
for st in "$@"; do S=$(printf %07d $st)
  while true; do
    for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v S=" 0 1 2 4 " '$2 < 1024 && index(S, " " $1 " ") {print $1}'); do
      mkdir $D/gpu_lock/$g 2>/dev/null && { G=$g; break 2; }
    done
    sleep 15
  done
  echo "$(date -u +%T) step $st on GPU $G" >> $D/results/stop_rep.log
  CUDA_VISIBLE_DEVICES=$G /opt/omni-tide-20261102/.venv/bin/python $D/stop_rep_test.py $D/ckpt/step_$S.pt $D/results/stop_rep_step$S.json > $D/results/stop_rep_step$S.log 2>&1
  echo "$(date -u +%T) step $st rc=$? $(grep STOPREP $D/results/stop_rep_step$S.log | cut -c1-600)" >> $D/results/stop_rep.log; rmdir $D/gpu_lock/$G &
done
wait; echo STOPREP_ALL_DONE >> $D/results/stop_rep.log
