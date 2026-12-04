#!/bin/bash
# run_topk_bench.sh STEP "K1 K2 .." PAR: the full step-eval
# unit set (units.tsv of that step: avg7, hellaswag, MMLU 5-shot, MMLU cloze 5-shot, CMMLU, GSM8K CoT, HumanEval, MBPP) with inference top-k
# changed (configs full_C_k<K>.json from run_topk_sweep.sh), PAR units at a time on the one GPU, then summarize_step.py per K.
# Waits for run_topk_sweep.sh to finish first. Results: results/topk/step_<S>_k<K>/units/*.json and topk/bench_step<S>.tsv.
set -u; STEP=$1; KS=$2; PAR=${3:-6}; S=$(printf %07d $STEP); D=/opt/flag_eval; T=$D/results/topk; U=$D/results/step_$S/units.tsv; LOG=$T/bench_step$S.log
until grep -q TOPK_SWEEP_DONE $T/sweep_step$S.log 2>/dev/null; do sleep 10; done
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=/opt/cache/triton HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=1 \
  TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FE_FASTLL=1 \
  EPODE_MOE_GROUPED=0 EPODE_FUSED_PREFILL=0 EPODE_FUSED_STEP=0 EPODE_MOE_FUSED=0 EPODE_MOE_TGROUPED=0
export D S U T LOG
one(){ K=$1; name=$2; O=$T/step_${S}_k$K; mkdir -p $O/units
  IFS=$'\t' read -r _ tasks nfs bs mb inc smp < <(awk -F'\t' -v n=$name '$1 == n' $U)
  [ "$smp" = - ] && smp=""; [ "$inc" = 1 ] && inc=$D/lm_tasks || inc=""; t0=$(date +%s)
  FE_SAMPLES=$smp FE_INCLUDE=$inc FE_MAXBS=$mb CUDA_VISIBLE_DEVICES=0 /opt/omni-tide-20261102/.venv/bin/python $D/flag_eval.py $D/ckpt/step_$S.pt \
    $D/full_C_k$K.json $O/units/$name.json $tasks $nfs $bs > $O/units/$name.log 2>&1
  echo "$(date -u +%T) k=$K $name rc=$? $(( $(date +%s) - t0 )) s" >> $LOG; }
export -f one
echo "$(date -u +%T) start k=$KS par=$PAR" > $LOG
for K in $KS; do cut -f1 $U | sed "s/^/$K /"; done | xargs -P $PAR -L 1 bash -c 'one $0 $1'
for K in $KS; do echo -e "k$K\t$(/opt/omni-tide-20261102/.venv/bin/python $D/summarize_step.py $T/step_${S}_k$K $STEP 2>&1 | tail -1)" >> $T/bench_step$S.tsv; done
/opt/omni-tide-20261102/.venv/bin/python $D/summarize_step.py $T/step_${S}_k$(echo $KS | cut -d' ' -f1) $STEP 2>&1 | head -1 > $T/bench_header.tsv
echo "$(date -u +%T) TOPK_BENCH_DONE" >> $LOG
