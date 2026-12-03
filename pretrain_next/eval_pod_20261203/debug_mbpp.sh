#!/bin/bash
# debug_mbpp.sh GPU (EVAL pod; 2026-12-03 10:08Z): rerun the failing MBPP shard in the foreground with faulthandler to see why it exits 1.
D=/opt/flag_eval; O=$D/results/step_0002000
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  TRITON_CACHE_DIR=/opt/cache/triton HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
mkdir $D/gpu_lock/$1 || exit 1
FE_SAMPLES=$O/shards/mbpp_lf3_s0of2.json FE_INCLUDE=$D/lm_tasks FE_MAXBS=0 CUDA_VISIBLE_DEVICES=$1 /opt/omni-tide-20261102/.venv/bin/python -X faulthandler $D/flag_eval.py $D/ckpt/step_0002000.pt $D/full_C.json /opt/tmp/dbg_mbpp.json mbpp_lf 3 64 > /opt/tmp/dbg_mbpp.log 2>&1
echo "rc=$?" >> /opt/tmp/dbg_mbpp.log; rmdir $D/gpu_lock/$1
