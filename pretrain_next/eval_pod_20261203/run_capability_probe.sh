#!/bin/bash
# run_capability_probe.sh STEP: capability_probe.py on the
# local eval export /opt/flag_eval/ckpt/step_<STEP>.pt, same env as the B300 eval units (HF port, fused Triton kernels off). Refuses if
# another process is on the GPU.
set -u; S=$(printf %07d $1); D=/opt/flag_eval; O=$D/results/capability; mkdir -p $O; LOG=$O/probe_step$S.log
[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && { echo "GPU busy" >> $LOG; exit 3; }
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_HUB_OFFLINE=1 \
  TRITON_CACHE_DIR=/opt/cache/triton TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
echo "$(date -u +%T) start" > $LOG
CUDA_VISIBLE_DEVICES=0 /opt/omni-tide-20261102/.venv/bin/python $D/capability_probe.py $D/ckpt/step_$S.pt $O/probe_step$S.json $O/probe_step$S.md >> $LOG 2>&1
echo "$(date -u +%T) rc=$?" >> $LOG
