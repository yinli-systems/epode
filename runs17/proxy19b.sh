#!/bin/bash
# v19b proxy check on the evaluation pod (0.5B, bpe49152), second run on the audited data in /opt/data19b/out.
# Re-encodes a v19b block, then, only when the GPU is nearly free (the benchmark suites have priority), trains two arms
# at equal tokens (control mix only; 70% control + 30% v19b) and scores the start checkpoint and both arms.
# Log: /opt/data19b/proxy/proxy19b.log
printf %s 剪辑小模型 > /proc/$$/comm 2>/dev/null
cd /opt/data19b; P0=/opt/data19/proxy; P=/opt/data19b/proxy; PY=/opt/剪辑小模型/venv/bin/剪辑小模型; L=$P/proxy19b.log; T=${KF19_TOKENS:-80e6}; mkdir -p $P
say() { echo "$(date -u +%T) $*" >> $L; }
export HF_HOME=/opt/剪辑小模型/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_ALLOW_CODE_EVAL=1 OMP_NUM_THREADS=8
[ -s $P/v19b_49.u16 ] || { nice -n 10 $PY proxy19.py mix --root /opt/data19b/out --out $P/v19b_49.u16 --tokens 60e6 >> $L 2>&1; }
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
room() { [ "$(used)" -lt "$1" ] && sleep 90 && [ "$(used)" -lt "$1" ]; }          # free twice, 90 s apart: not a gap between two suite tasks
for arm in "ctl:$P0/control49.u16=1" "v19b:$P0/control49.u16=0.7,$P/v19b_49.u16=0.3"; do
  n=${arm%%:*}; d=${arm#*:}
  [ -s $P/arm_$n/model.safetensors ] && continue
  for try in 1 2 3; do
    until room 35000; do sleep 120; done
    say "train arm $n ($d) tokens $T try $try"
    $PY proxy19.py train --init $P0/note20000 --data "$d" --out $P/arm_$n --tokens $T --batch 8 >> $L 2>&1 && break
    say "arm $n FAILED (try $try)"; sleep 300
  done
done
for m in note20000 arm_ctl arm_v19b; do
  M=$P/$m; [ $m = note20000 ] && M=$P0/note20000
  [ -s $M/model.safetensors ] || continue
  for spec in "hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq,commonsense_qa:0:64:" "mmlu:5:32:" "leaderboard_mmlu_pro:5:32:--limit 2000" \
              "gsm8k_cot:8:128:" "nq_open:5:256:" "triviaqa:5:256:--limit 3000" "minerva_math:4:64:--limit 100" "humaneval:0:64:"; do
    IFS=: read t k b x <<< "$spec"; D=${t%%,*}; O=$P/eval/$m/$D
    [ -n "$(find $O -name 'results_*.json' 2>/dev/null | head -1)" ] && continue
    for try in 1 2; do
      until room 60000; do sleep 120; done
      mkdir -p $P/eval/$m/logs; t0=$(date +%s)
      $PY -m lm_eval --model hf --model_args pretrained=$M,trust_remote_code=True,dtype=bfloat16,add_bos_token=True --tasks $t --num_fewshot $k \
          --batch_size $b $x --output_path $O --seed 1234 --confirm_run_unsafe_code > $P/eval/$m/logs/$D.log 2>&1
      rc=$?; say "eval $m $D rc=$rc $(( $(date +%s) - t0 )) s"; [ $rc = 0 ] && break; sleep 120
    done
    grep -a -E "^\|" $P/eval/$m/logs/$D.log | grep -vE "^\|\s+- |^\| - " | head -24 | sed "s/^/$m /" >> $L
  done
done
say PROXY19B_DONE
