#!/bin/bash
# judge-noise estimate: regenerate chat transcripts with other seeds for r1_lc and judge them
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT; VP=/opt/saga_chat/vplug:$CHAT:$HERE
until grep -q "R7_EVAL_DONE\|TRAIN_FAIL r7" /workspace/saga_loop/LOG.md; do sleep 30; done
for S in 4321 777; do
  N=r1_lc_s$S; [ -s /opt/chat17/chat_eval/$N.jsonl ] || CSEED=$S retry env PYTHONPATH=$VP $PY_VLLM $L/code/chat_eval_s.py gen $N $L/hfx/r1_lc --epode saga7b --util 0.12 > $L/logs/noise_$N.log 2>&1 &
  sleep 150
done; wait
for S in 4321 777; do retry $PY_VLLM $L/code/judge.py r1_lc_s$S 0.25 >> $L/logs/noise_judge.log 2>&1; done
logmd "JUDGE_NOISE r1_lc seeds: 1234=$(python3 -c "import json;print(json.load(open('/opt/chat17/chat_eval/judge2_r1_lc.json'))['all'])") $(for S in 4321 777; do python3 -c "import json;d=json.load(open('/opt/chat17/chat_eval/judge2_r1_lc_s$S.json'));print('$S=%s(mt %s)'%(d['all'],d['suites']['mt_bench']['mean']))"; done | tr '\n' ' ')"
