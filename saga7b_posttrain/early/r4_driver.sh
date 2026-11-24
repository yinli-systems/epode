#!/bin/bash
# after r23 eval: pick init (r23_sft unless it regressed vs r1_lc), DPO on mixed pairs, eval.
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT
until grep -q EV_DONE $L/logs/ev_r23_sft.log 2>/dev/null || grep -q "TRAIN_FAIL r23" /workspace/saga_loop/LOG.md; do sleep 30; done
INIT=$(python3 - <<'PY'
import json
def J(n):
    try: return json.load(open(f'/opt/saga_loop/eval/{n}/summary.json'))
    except Exception: return {}
a, b = J('r23_sft'), J('r1_lc')
ok = a and a.get('avg8', 0) >= b.get('avg8', 0) - 0.6 and a.get('if_ps', 0) >= b.get('if_ps', 0) - 1.5 and a.get('judge', 0) >= b.get('judge', 0) - 0.15
print('/opt/saga_loop/runs/r23_sft/step_000600.pt' if ok else '/opt/saga_loop/runs/r1_lc/step_000300.pt')
PY
)
logmd "R4 DPO init = $INIT"
$PY_VLLM $L/code/dpo_mix.py $L/data/r2/dpo_mix.jsonl 6000 > $L/logs/dpo_mix.log 2>&1; logmd "$(tail -1 $L/logs/dpo_mix.log)"
while pgrep -f "saga_loop/code/ev|lc_train.py|saga_deep_train" >/dev/null; do sleep 30; done
logmd "TRAIN_START r4_dpo init=$INIT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY_TRAIN $HERE/saga_deep_train_dpo.py --kind saga7b --init $INIT --pairs $L/data/r2/dpo_mix.jsonl --out $L/runs/r4_dpo \
  --loss apo_zero --len-norm --beta 2.5 --sft-w 0.30 --ul-w 0.65 --eos-nll-w 0.15 --lr 3.5e-6 --emb-lr 1.0e-6 --special-lr-mult 3.0 \
  --epochs 1.0 --rows-per-step 64 --micro 2 --warmup 10 --save-every 100000 > $L/logs/train_r4_dpo.log 2>&1
CK=$(ls -t $L/runs/r4_dpo/step_*.pt 2>/dev/null | head -1)
[ -z "$CK" ] && { logmd "TRAIN_FAIL r4_dpo $(grep -m1 -A3 Traceback $L/logs/train_r4_dpo.log | tr '\n' ' ' | cut -c1-300)"; exit 1; }
logmd "TRAIN_DONE r4_dpo $CK"
echo r4_dpo > $L/cur_ev; bash $L/code/ev2.sh r4_dpo $CK > $L/logs/ev_r4_dpo.log 2>&1
