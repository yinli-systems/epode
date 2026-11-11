#!/bin/bash
# On the A40: when the current queue (TriviaQA, NQ) is done, run DROP again with the fixed few-shot target
# (tasks/drop_fixed; lm-eval's own drop task puts "number,date,spans,worker_id,hit_id" in every in-context answer).
printf %s 剪辑小模型 > /proc/$$/comm 2>/dev/null
cd /opt/剪辑小模型; O=/opt/剪辑小模型/results/step_8000
while pgrep -f "run_gen.sh 8000 drop" > /dev/null; do sleep 30; done
export HF_HOME=/opt/剪辑小模型/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for b in 32 16; do
  t0=$(date +%s); echo "$(date -u +%T) START drop_fixed shots=3 batch=$b" >> $O/summary.log
  ./venv/bin/剪辑小模型 -m lm_eval --model hf --model_args pretrained=/opt/剪辑小模型/step_8000/hf,trust_remote_code=True,dtype=bfloat16,add_bos_token=True \
      --include_path /opt/剪辑小模型/tasks --tasks drop_fixed --num_fewshot 3 --batch_size $b --output_path $O/drop_fixed \
      --log_samples --seed 1234 --use_cache $O/cache/drop_fixed > $O/logs/drop_fixed.log 2>&1
  rc=$?; echo "$(date -u +%T) END drop_fixed rc=$rc batch=$b $(( $(date +%s) - t0 )) s" >> $O/summary.log
  if [ $rc != 0 ] && grep -q "OutOfMemoryError" $O/logs/drop_fixed.log; then continue; fi
  break
done
grep -a -E "^\|" $O/logs/drop_fixed.log | head -10 >> $O/summary.log
