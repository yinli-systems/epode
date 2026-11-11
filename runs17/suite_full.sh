#!/bin/bash
# Full benchmark suite of one exported checkpoint on the RTX PRO 6000 (same settings as steps 8000 / 9000).
# Waits for the checkpoint's HF folder (SHA256SUMS verified) and for every other step's suite to finish, then runs two
# queues side by side (two, so a third job such as the proxy check still fits on the GPU), then a fill pass that
# reruns any task that did not end with rc=0. Datasets come from the local cache (offline).
# usage: suite_full.sh <step>
printf %s 剪辑小模型 > /proc/$$/comm 2>/dev/null
cd /opt/剪辑小模型; S=$1; M=/opt/剪辑小模型/step_$S/hf; O=/opt/剪辑小模型/results/step_$S; mkdir -p $O/logs $O/cache; G=max_gen_toks=1024
export HF_HOME=/opt/剪辑小模型/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_ALLOW_CODE_EVAL=1 EPODE_FAST_GEN=0 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "$(date -u +%T) $*" >> $O/summary.log; }
until [ -f $M/SHA256SUMS ] && (cd $M && sha256sum -c SHA256SUMS > /dev/null 2>&1); do sleep 60; done
say "checkpoint verified; waiting for other suites"
others() { ps -eo args | grep -E "run_gen[0-9]*\.sh|mmlu_pro_split\.sh|suite9000_|suite_full\.sh" | grep -v grep | grep -vE "(run_gen3\.sh|mmlu_pro_split\.sh|suite_full\.sh) $S( |$)" | grep -q .; }
while others; do sleep 60; done
P1=mmlu_pro_biology,mmlu_pro_business,mmlu_pro_chemistry,mmlu_pro_computer_science,mmlu_pro_economics,mmlu_pro_engineering,mmlu_pro_health
P2=mmlu_pro_history,mmlu_pro_law,mmlu_pro_math,mmlu_pro_other,mmlu_pro_philosophy,mmlu_pro_physics,mmlu_pro_psychology
drop() {
  for b in 64 32 16; do
    t0=$(date +%s); say "START drop_fixed shots=3 batch=$b"
    ./venv/bin/剪辑小模型 -m lm_eval --model hf --model_args pretrained=$M,trust_remote_code=True,dtype=bfloat16,add_bos_token=True --include_path /opt/剪辑小模型/tasks \
        --tasks drop_fixed --num_fewshot 3 --batch_size $b --output_path $O/drop_fixed --log_samples --seed 1234 --use_cache $O/cache/drop_fixed > $O/logs/drop_fixed.log 2>&1
    rc=$?; say "END drop_fixed rc=$rc batch=$b $(( $(date +%s) - t0 )) s"
    if [ $rc != 0 ] && grep -q "OutOfMemoryError" $O/logs/drop_fixed.log; then continue; fi
    break
  done
  grep -a -E "^\|" $O/logs/drop_fixed.log | head -12 >> $O/summary.log
}
A="hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq,commonsense_qa:0:16 mmlu:5:8 leaderboard_mmlu_pro:5:8 gsm8k_cot:8:128 gsm8k_cot:8:96:max_gen_toks=512 nq_open:5:256 triviaqa:5:256 humaneval:0:64 humaneval_plus:0:64 mbpp:3:64 mbpp_plus:3:64"
B="bbh_cot_fewshot:3:80 minerva_math_algebra:4:64:$G minerva_math_precalc:4:64:$G minerva_math_geometry:4:64:$G minerva_math_counting_and_prob:4:64:$G minerva_math_intermediate_algebra:4:64:$G minerva_math_prealgebra:4:64:$G minerva_math_num_theory:4:64:$G"
say "suite $S starts (2 queues)"
( bash run_gen3.sh $S $A; drop ) & 
sleep 30
( bash run_gen3.sh $S $B; bash mmlu_pro_split.sh $S p1 64 $P1; bash mmlu_pro_split.sh $S p2 64 $P2 ) &
wait
say "fill pass starts"
ok() { grep -aq "END $1 rc=0" $O/summary.log; }
for spec in $A $B; do
  IFS=: read t k b g <<< "$spec"; D=$t; [ -n "$g" ] && D="${t}__$(echo $g | tr '=,' '-_')"
  ok "$D" || bash run_gen3.sh $S $spec
done
ok drop_fixed || drop
ok mmlu_pro__max_gen_toks-1024_p1 || bash mmlu_pro_split.sh $S p1 64 $P1
ok mmlu_pro__max_gen_toks-1024_p2 || bash mmlu_pro_split.sh $S p2 64 $P2
say "SUITE_DONE $S"
