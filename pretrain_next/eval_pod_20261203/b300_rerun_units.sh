#!/bin/bash
# b300_rerun_units.sh STEP UNIT... (pod vm9; 2026-12-04 01:47 Dubai): re-run specific eval units on the B300 in parallel, same env and
# runner as b300_eval_units.sh (used for the two MBPP shards that failed because the lm_tasks symlink target was missing on the B300).
set -u; STEP=$1; shift; S=$(printf %07d $STEP); D=/opt/flag_eval; O=$D/results/step_$S; L=/opt/ab100_20261203/b300_eval_$STEP.log
say(){ echo "$(date -u +%T) $*" >> $L; }
PY=/opt/omni-tide-20261102/.venv/bin/python; CFG=$D/full_C.json; C=$D/ckpt/step_$S.pt
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=/opt/cache/triton HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=1 \
  TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FE_FASTLL=1 \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
for name in "$@"; do (
  IFS=$'\t' read -r _ tasks nfs bs mb inc smp < <(awk -F'\t' -v n=$name '$1 == n' $O/units.tsv)
  [ "$smp" = - ] && smp=""; [ "$inc" = 1 ] && inc=$D/lm_tasks || inc=""; t0=$(date +%s)
  FE_SAMPLES=$smp FE_INCLUDE=$inc FE_MAXBS=$mb CUDA_VISIBLE_DEVICES=0 $PY $D/flag_eval.py $C $CFG $O/units/$name.json $tasks $nfs $bs > $O/units/$name.log 2>&1
  say "$name rerun rc=$? $(( $(date +%s) - t0 )) s" ) &
done
wait; say "B300_RERUN_DONE $*"
