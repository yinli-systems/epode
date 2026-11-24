#!/bin/bash
# after r5 eval: loopstress r5, rank, DPO v2 (on-policy pairs only, gentler UL) from best, eval + loopstress.
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT
VP=/opt/saga_chat/vplug:$CHAT:$HERE
until grep -q EV_DONE $L/logs/ev_r5_sft.log 2>/dev/null || grep -q "TRAIN_FAIL r5" /workspace/saga_loop/LOG.md; do sleep 30; done
[ -f $L/eval/r5_sft/loopstress.json ] || retry env PYTHONPATH=$VP $PY_VLLM $L/code/loopstress.py $L/hfx/r5_sft $L/eval/r5_sft/loopstress.json > $L/eval/r5_sft/loopstress.log 2>&1
python3 $L/code/summ.py r5_sft >> /workspace/saga_loop/LOG.md
python3 $L/code/best.py r1_lc r5_sft r23_sft r4_dpo > $L/logs/best_r6.txt; logmd "RANKING6 $(tr '\n' ';' < $L/logs/best_r6.txt)"
read BN BCK BS < $L/logs/best_r6.txt; logmd "R6 base = $BN"
python3 - <<'PY'
import json
P=[json.loads(l) for l in open('/opt/saga_loop/data/r2/pairs.jsonl')]
with open('/opt/saga_loop/data/r2/dpo_onpolicy.jsonl','w') as f:
    for p in P: f.write(json.dumps(dict(id=p['id'],kind=p['kind'],messages=p['messages'],chosen=p['chosen'],rejected=p['rejected']),ensure_ascii=False)+'\n')
print(len(P))
PY
logmd "TRAIN_START r6_dpo init=$BCK"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY_TRAIN $HERE/saga_deep_train_dpo.py --kind saga7b --init $BCK --pairs $L/data/r2/dpo_onpolicy.jsonl --out $L/runs/r6_dpo \
  --loss apo_zero --len-norm --beta 2.5 --sft-w 0.40 --ul-w 0.30 --eos-nll-w 0.15 --lr 2.5e-6 --emb-lr 5e-7 --special-lr-mult 2.0 \
  --epochs 1.0 --rows-per-step 64 --micro 2 --warmup 10 --save-every 100000 > $L/logs/train_r6_dpo.log 2>&1
CK=$(ls -t $L/runs/r6_dpo/step_*.pt 2>/dev/null | head -1)
[ -z "$CK" ] && { logmd "TRAIN_FAIL r6_dpo $(grep -m1 -A3 Traceback $L/logs/train_r6_dpo.log | tr '\n' ' ' | cut -c1-300)"; exit 1; }
logmd "TRAIN_DONE r6_dpo $CK"
echo r6_dpo > $L/cur_ev; bash $L/code/ev2.sh r6_dpo $CK > $L/logs/ev_r6_dpo.log 2>&1
retry env PYTHONPATH=$VP $PY_VLLM $L/code/loopstress.py $L/hfx/r6_dpo $L/eval/r6_dpo/loopstress.json > $L/eval/r6_dpo/loopstress.log 2>&1
python3 $L/code/summ.py r6_dpo >> /workspace/saga_loop/LOG.md; logmd "R6_EVAL_DONE"
