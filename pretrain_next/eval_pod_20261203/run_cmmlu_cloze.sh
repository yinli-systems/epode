#!/bin/bash
# run_cmmlu_cloze.sh STEP [CKPT] (pod vm9 1x B300 or the eval pod; 2026-12-04 03:10 Dubai): CMMLU cloze 0-shot and 5-shot (make_cmmlu_cloze.py
# tasks under /opt/flag_eval/lm_tasks/cmmlu_cloze) on one checkpoint export, both in parallel on GPU ${GPU:-0}, FastLL on, top-2 config.
set -u; STEP=$1; S=$(printf %07d $STEP); D=/opt/flag_eval; C=${2:-$D/ckpt/step_$S.pt}; O=$D/results/cmmlu_cloze; mkdir -p $O
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=/opt/cache/triton TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FE_FASTLL=1 \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
for n in 0 5; do
  ( t0=$(date +%s); FE_INCLUDE=$D/lm_tasks FE_MAXBS=64 CUDA_VISIBLE_DEVICES=${GPU:-0} /opt/omni-tide-20261102/.venv/bin/python $D/flag_eval.py $C $D/full_C.json \
      $O/step${S}_cloze$n.json cmmlu_cloze $n auto > $O/step${S}_cloze$n.log 2>&1
    echo "$(date -u +%T) step $STEP cmmlu_cloze ${n}-shot rc=$? $(( $(date +%s) - t0 )) s" >> $O/runs.log ) &
done; wait
