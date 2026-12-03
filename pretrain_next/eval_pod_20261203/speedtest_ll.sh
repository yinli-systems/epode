#!/bin/bash
# speedtest_ll.sh GPU (EVAL pod; 2026-12-03 09:50Z): loglikelihood speed vs the 'auto' batch cap (FE_MAXBS 32 = current, 128),
# on 2000 HellaSwag docs + MMLU 5-shot limited to 20 docs per subject, newest checkpoint.
set -u; G=$1; D=/opt/flag_eval; O=$D/speedtest; mkdir -p $O
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  TRITON_CACHE_DIR=/opt/cache/triton PIP_CACHE_DIR=/opt/cache/pip UV_CACHE_DIR=/opt/cache/uv VIRTUALENV_OVERRIDE_APP_DATA=/opt/cache/venv \
  HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
C=$(ls $D/ckpt/step_*.pt | sort | tail -1)
for t in "hellaswag 0 2000" "mmlu 5 20"; do set -- $t
  for mb in 32 128; do
    FE_MAXBS=$mb FE_LIMIT=$3 CUDA_VISIBLE_DEVICES=$G /opt/omni-tide-20261102/.venv/bin/python $D/flag_eval.py $C $D/full_C.json $O/ll_$1_mb$mb.json $1 $2 auto > $O/ll_$1_mb$mb.log 2>&1
    echo "$(date -u +%T) $1 maxbs $mb rc=$? $(grep -o "Determined largest batch size: [0-9]*\|Determined Largest batch size: [0-9]*" $O/ll_$1_mb$mb.log | head -1) $(grep FLAGEVAL_DONE $O/ll_$1_mb$mb.log)" >> $O/speed.log
  done
done
echo LL_DONE >> $O/speed.log
