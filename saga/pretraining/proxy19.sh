#!/bin/bash
# v19 proxy check on the evaluation pod (0.5B, bpe49152): waits for the v19 build, re-encodes a v19 block, trains two
# arms at equal tokens (control mix only; 70% control + 30% v19) when the GPU has room, then scores the start
# checkpoint and both arms with the same lm-eval tasks. Log: /opt/data19/proxy/proxy19.log
printf %s 剪辑小模型 > /proc/$$/comm 2>/dev/null
cd /opt/data19; P=/opt/data19/proxy; PY=/opt/剪辑小模型/venv/bin/剪辑小模型; L=$P/proxy19.log; T=${KF19_TOKENS:-80e6}
say() { echo "$(date -u +%T) $*" >> $L; }
export HF_HOME=/opt/剪辑小模型/hf TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_ALLOW_CODE_EVAL=1 OMP_NUM_THREADS=8
until grep -aq "^DOMAIN wikilead19" logs/build19_a.log && grep -aq "^DOMAIN paq19" logs/build19_c.log; do sleep 60; done
say "v19 build complete"
[ -s $P/v19_49.u16 ] || { nice -n 10 $PY proxy19.py mix --out $P/v19_49.u16 --tokens 60e6 >> $L 2>&1; }
room() { [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 60000 ]; }
for arm in "ctl:$P/control49.u16=1" "v19:$P/control49.u16=0.7,$P/v19_49.u16=0.3"; do
  n=${arm%%:*}; d=${arm#*:}
  [ -s $P/arm_$n/model.safetensors ] && continue
  until room; do sleep 60; done
  say "train arm $n ($d) tokens $T"
  $PY proxy19.py train --init $P/note20000 --data "$d" --out $P/arm_$n --tokens $T >> $L 2>&1 || say "arm $n FAILED"
done
for m in note20000 arm_ctl arm_v19; do
  [ -s $P/$m/model.safetensors ] || continue
  for spec in "hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq,commonsense_qa:0:64:" "mmlu:5:32:" "leaderboard_mmlu_pro:5:32:--limit 2000" \
              "gsm8k_cot:8:128:" "nq_open:5:256:" "triviaqa:5:256:--limit 3000" "minerva_math:4:64:--limit 100" "humaneval:0:64:"; do
    IFS=: read t k b x <<< "$spec"; D=${t%%,*}; O=$P/eval/$m/$D
    [ -n "$(find $O -name 'results_*.json' 2>/dev/null | head -1)" ] && continue
    until room; do sleep 60; done
    mkdir -p $P/eval/$m/logs; t0=$(date +%s)
    $PY -m lm_eval --model hf --model_args pretrained=$P/$m,trust_remote_code=True,dtype=bfloat16,add_bos_token=True --tasks $t --num_fewshot $k \
        --batch_size $b $x --output_path $O --seed 1234 --confirm_run_unsafe_code > $P/eval/$m/logs/$D.log 2>&1
    say "eval $m $D rc=$? $(( $(date +%s) - t0 )) s"
    grep -a -E "^\|" $P/eval/$m/logs/$D.log | grep -vE "^\|\s+- |^\| - " | head -24 | sed "s/^/$m /" >> $L
  done
done
say PROXY19_DONE
