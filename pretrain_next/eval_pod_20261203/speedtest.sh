#!/bin/bash
# speedtest.sh GPU: time gsm8k_cot 8-shot on the first 128 docs of the
# newest checkpoint at fixed batch 64 and 128 (step 1000 ran it at 'auto' = 4: 3.5 s per doc), to pick the generation batch.
set -u; G=$1; D=/opt/flag_eval; O=$D/speedtest; mkdir -p $O
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  TRITON_CACHE_DIR=/opt/cache/triton PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv \
  HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
C=$(ls $D/ckpt/step_*.pt | sort | tail -1)
for bs in 64 128; do
  echo "$(date -u +%T) bs $bs start ($C)" >> $O/speed.log
  FE_LIMIT=128 CUDA_VISIBLE_DEVICES=$G /opt/omni-tide-20261102/.venv/bin/python $D/flag_eval.py $C $D/full_C.json $O/gsm8k_bs$bs.json gsm8k_cot 8 $bs > $O/gsm8k_bs$bs.log 2>&1
  echo "$(date -u +%T) bs $bs rc=$? $(grep -E "FLAGEVAL " $O/gsm8k_bs$bs.log | cut -c1-120) $(grep FLAGEVAL_DONE $O/gsm8k_bs$bs.log)" >> $O/speed.log
done
echo SPEEDTEST_DONE >> $O/speed.log
