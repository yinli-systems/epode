#!/bin/bash
# np2_validate.sh. After step 7000's
# regular eval (EVAL_DONE), on one claimed GPU (reserved first, same rules as run_step_eval.sh):
#   V1 test_np2_real.py on the step-7000 checkpoint: torch vs fast path on real text (prefill KL / top-1 / BPB, padded batch, greedy gen)
#   V2 the same lm-eval units as the regular step-7000 eval (same shard index files) with the fast path (np2 model dir + Triton flags):
#      gsm8k_cot8_s0of2, humaneval0 (generation), mmlu5_s0of3, hellaswag0_s0of2 (loglikelihood via FastLL); scores and times are then
#      compared with results/step_0007000/units/*.json and progress.log by compare_np2.py
# Results in results/np2_check/. Adoption is decided by main after reading them (no automatic switch).
set -u; D=/opt/flag_eval; O=$D/results/np2_check; mkdir -p $O; L=$O/validate.log; S=0007000; C=$D/ckpt/step_$S.pt
PY=/opt/omni-tide-20261102/.venv/bin/python; EVAL_GPUS=${EVAL_GPUS:-"0 1 2 4"}; FORCE_GPUS=${FORCE_GPUS:-2}
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp TRANSFORMERS_CACHE=/opt/hf_home HF_DATASETS_CACHE=/opt/hf_eval/datasets \
  TRITON_CACHE_DIR=/opt/cache/triton TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_ALLOW_CODE_EVAL=1 \
  HF_DATASETS_TRUST_REMOTE_CODE=1 FE_FASTLL=1 \
  EPODE_MODEL_DIR=$D/model_np2 EPODE_MOE_GROUPED=0 EPODE_MOE_TGROUPED=1 EPODE_FUSED_PREFILL=1 EPODE_FUSED_STEP=1 EPODE_MOE_FUSED=1 EPODE_FAST_GEN=1
say(){ echo "$(date -u +%T) $*" >> $L; }
until grep -q "EVAL_DONE step $S" $D/results/step_$S/progress.log 2>/dev/null; do sleep 15; done
take_reserved(){ local f g hp; for f in $D/reserve/*.hold; do [ -e "$f" ] || continue; g=$(basename $f .hold)
    mkdir $D/reserve/take_$g 2>/dev/null || continue; hp=$(cat $f); rm -f $f; kill $hp 2>/dev/null; sleep 2; echo $g; return; done; }
claim(){ while :; do g=$(take_reserved); [ -n "$g" ] && { echo $g; return; }
    for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v S=" $EVAL_GPUS " -v F=" $FORCE_GPUS " '($2 < 1024 || (index(F, " " $1 " ") && $2 < 4096)) && index(S, " " $1 " ") {print $1}'); do
      mkdir $D/gpu_lock/$g 2>/dev/null && { echo $g; return; }; done; sleep 2; done; }
g=$(claim); say "np2 validation on GPU $g"
CUDA_VISIBLE_DEVICES=$g PYTORCH_CUDA_ALLOC_CONF= $PY $D/gpu_hold.py $$ 0.9 >> $O/hold.log 2>&1 & hp=$!
t0=$(date +%s); CUDA_VISIBLE_DEVICES=$g $PY $D/test_np2_real.py $C $D/full_C.json $O/real.json > $O/real.log 2>&1
say "V1 real rc=$? $(( $(date +%s) - t0 )) s $(grep NP2REAL $O/real.log | cut -c1-900)"
for u in gsm8k_cot8_s0of2 humaneval0 mmlu5_s0of3 hellaswag0_s0of2; do
  line=$(awk -F'\t' -v u=$u '$1 == u' $D/results/step_$S/units.tsv); [ -n "$line" ] || { say "$u not in units.tsv"; continue; }
  IFS=$'\t' read -r name tasks nfs bs mb inc smp <<< "$line"; [ "$smp" = - ] && smp=""; [ "$inc" = 1 ] && inc=$D/lm_tasks || inc=""
  t0=$(date +%s)
  FE_SAMPLES=$smp FE_INCLUDE=$inc FE_MAXBS=$mb CUDA_VISIBLE_DEVICES=$g $PY $D/flag_eval.py $C $D/full_C.json $O/$name.json $tasks $nfs $bs > $O/$name.log 2>&1
  say "V2 $name rc=$? $(( $(date +%s) - t0 )) s (batch $bs cap $mb)"
done
$PY $D/compare_np2.py $D/results/step_$S $O >> $L 2>&1
kill $hp 2>/dev/null; wait $hp 2>/dev/null; rmdir $D/gpu_lock/$g 2>/dev/null; rmdir $D/reserve/take_$g 2>/dev/null; say "NP2_VALIDATE_DONE (GPU $g released)"
