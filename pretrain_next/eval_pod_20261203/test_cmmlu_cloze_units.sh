#!/bin/bash
# test_cmmlu_cloze_units.sh (pod vm9 B300; 2026-12-04 03:20 Dubai): end-to-end test of the new standard unit on step 4000: make_units.py
# (WANT=cmmlu_cloze5, 2 shards) -> the units run as run_step_eval runs them (FE_SAMPLES shard, FE_INCLUDE lm_tasks) -> summarize_step.py.
# The cmmlu_cloze5 column must equal the unsharded run (34.05) up to batching noise.
set -u; D=/opt/flag_eval; O=$D/results/test_cmmlu_cloze_units; mkdir -p $O/units; L=$O/test.log
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=/opt/cache/triton TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FE_FASTLL=1 \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
PY=/opt/omni-tide-20261102/.venv/bin/python
$PY $D/make_units.py $O cmmlu_cloze5 > $L 2>&1; cat $O/units.tsv >> $L
while IFS=$'\t' read -r name tasks nfs bs mb inc smp; do (
  [ "$smp" = - ] && smp=""; [ "$inc" = 1 ] && inc=$D/lm_tasks || inc=""
  FE_SAMPLES=$smp FE_INCLUDE=$inc FE_MAXBS=$mb CUDA_VISIBLE_DEVICES=0 $PY $D/flag_eval.py $D/ckpt/step_0004000.pt $D/full_C.json $O/units/$name.json $tasks $nfs $bs > $O/units/$name.log 2>&1
  echo "$(date -u +%T) $name rc=$?" >> $L ) & done < $O/units.tsv; wait
$PY $D/summarize_step.py $O 4000 >> $L 2>&1; echo TEST_DONE >> $L
