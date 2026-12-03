#!/bin/bash
# run_math_probe.sh TAG....
# Runs math_probe.py on each checkpoint (a step number -> ckpt/step_NNNNNNN.pt, any other tag -> ckpt_avg/TAG.pt) on ONE of our GPUs
# (0,1,2,4): claimed with the same 2 s poll + mkdir lock + gpu_hold.py as run_step_eval.sh v5, released at the end.
# Output: results/math_probe_TAG.json, summary lines in results/math_probe.log.
D=/opt/flag_eval; PY=/opt/omni-tide-20261102/.venv/bin/python; L=$D/results/math_probe.log
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=/opt/cache/triton TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
G=""; while [ -z "$G" ]; do
  for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 1024 && index(" 0 1 2 4 ", " " $1 " ") {print $1}'); do
    mkdir $D/gpu_lock/$g 2>/dev/null && { G=$g; break; }; done
  [ -z "$G" ] && sleep 2
done
CUDA_VISIBLE_DEVICES=$G PYTORCH_CUDA_ALLOC_CONF= $PY $D/gpu_hold.py $$ 0.9 >> $L 2>&1 & HP=$!
echo "$(date -u +%T) math probe on GPU $G: $*" >> $L
for t in "$@"; do
  if [[ $t =~ ^[0-9]+$ ]]; then C=$D/ckpt/step_$(printf %07d $t).pt; else C=$D/ckpt_avg/$t.pt; fi
  CUDA_VISIBLE_DEVICES=$G $PY $D/math_probe.py $C $D/results/math_probe_$t.json > $D/results/math_probe_$t.log 2>&1
  echo "$(date -u +%T) $t rc=$? $(grep MATHPROBE $D/results/math_probe_$t.log | cut -c1-700)" >> $L
done
kill $HP 2>/dev/null; wait $HP 2>/dev/null; rmdir $D/gpu_lock/$G; echo "$(date -u +%T) MATH_PROBE_DONE" >> $L
