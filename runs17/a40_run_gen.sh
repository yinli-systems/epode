#!/bin/bash
# Generative benchmarks of one exported checkpoint on the A40 (lm-eval 0.4.13, task-default prompts and generation
# settings, greedy, BOS prepended). One lm-eval run per task; a task that runs out of GPU
# memory is retried at half the batch. --use_cache keeps every finished request in sqlite, so an interrupted task
# resumes where it stopped. Logs, samples and results under results/<step>/.
# usage: run_gen.sh <step> [task:shots:batch ...]
printf %s 剪辑小模型 > /proc/$$/comm 2>/dev/null
cd /opt/剪辑小模型; S=$1; shift; M=/opt/剪辑小模型/step_$S/hf; O=/opt/剪辑小模型/results/step_$S; mkdir -p $O/logs $O/cache
export HF_HOME=/opt/剪辑小模型/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TASKS=${*:-"gsm8k_cot:8:128 minerva_math:4:96 bbh_cot_fewshot:3:64 drop:3:64 triviaqa:5:256 nq_open:5:256"}
for spec in $TASKS; do
  IFS=: read t k b g <<< "$spec"                  # optional 4th field: lm-eval --gen_kwargs, e.g. max_gen_toks=1024
  GK=""; D=$t; [ -n "$g" ] && { GK="--gen_kwargs $g"; D="${t}__$(echo $g | tr '=,' '-_')"; }
  while :; do
    t0=$(date +%s); echo "$(date -u +%T) START $D shots=$k batch=$b" >> $O/summary.log
    ./venv/bin/剪辑小模型 -m lm_eval --model hf \
        --model_args pretrained=$M,trust_remote_code=True,dtype=bfloat16,add_bos_token=True \
        --tasks $t --num_fewshot $k --batch_size $b $GK --output_path $O/$D --log_samples --seed 1234 --use_cache $O/cache/$D > $O/logs/$D.log 2>&1
    rc=$?; echo "$(date -u +%T) END $D rc=$rc batch=$b $(( $(date +%s) - t0 )) s" >> $O/summary.log
    if [ $rc != 0 ] && grep -q "OutOfMemoryError" $O/logs/$D.log && [ $b -gt 8 ]; then b=$((b / 2)); continue; fi
    break
  done
  grep -a -E "^\|" $O/logs/$D.log | head -40 >> $O/summary.log
done
echo "$(date -u +%T) GEN_DONE" >> $O/summary.log
