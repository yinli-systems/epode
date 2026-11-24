#!/bin/bash
# R16 semantic round. Named ev_* so the R14/R15 drivers (pgrep "saga_loop/code/ev") wait for it. Runs after R13_DONE:
# gold-verified semantic data -> pack (with R13/R12 replay) -> SFT from r13_fix -> full ev4 (incl. sem_eval) -> R16_DONE
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT
while pgrep -f "lc_train.py" >/dev/null || pgrep -f "code/ev4.sh" >/dev/null; do sleep 20; done
logmd "R16_GEN_START (semantic: datasets+puzzles2+ambiguity, gold-verified)"
[ -s $L/data/big/r16_sem.jsonl ] || UTIL=0.42 retry $PY_VLLM $L/code/r16_sem.py $L/data/big/r16_sem.jsonl > $L/logs/r16_sem.log 2>&1
logmd "R16_DATA $(grep R16_DATA $L/logs/r16_sem.log | tail -1 | cut -c1-300)"
[ -s $L/data/big/r16_sem.jsonl ] || { logmd "R16_FAIL no data"; exit 1; }
python3 - <<'PY'
import json
s = json.load(open('/opt/saga_loop/code/src_r13.json'))
s = [[n, p, k, (10000 if n == 'math_sft2' else c), (0.6 if n == 'r13' else 0.3 if n == 'r12_sft' else 1.0 if n in ('rft_math', 'math_sft2') else w), x] for n, p, k, c, w, x in s]
s.append(['math_big', '/opt/saga_loop/data/big/math_big.jsonl', 'chat', 12000, 0.6, False])
s.insert(0, ['r16_sem', '/opt/saga_loop/data/big/r16_sem.jsonl', 'chat', 999999, 1.0, False])
json.dump(s, open('/opt/saga_loop/code/src_r16.json', 'w'), indent=0)
PY
$PY_TRAIN $L/code/lpack3.py $L/code/src_r16.json $L/data/pack_r16_16k --seq 16384 --workers 32 > $L/logs/pack_r16.log 2>&1
logmd "R16_PACKED $(grep PACKED $L/logs/pack_r16.log | head -1 | cut -c1-200)"
B=$(python3 $L/code/best.py r13_fix l2_64k 2>/dev/null | head -1 | cut -d" " -f1); [ -z "$B" ] && B=r13_fix; INIT=$(ls -t $L/runs/$B/step_*.pt | head -1); logmd "R16 init = $B (best of r13_fix, l2_64k by composite) $(python3 $L/code/best.py r13_fix l2_64k | tr "\n" ";")"
N=r16_sem; logmd "TRAIN_START $N init=$INIT steps=180 lr=1e-5"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LC_THETA_G=4000000 LC_SEQ=16384 LC_CKPT=8 $PY_TRAIN $L/code/lc_train.py --kind saga7b --init $INIT --data $L/data/pack_r16_16k --out $L/runs/$N --steps 180 \
  --micro 1 --accum 16 --lr 1e-5 --emb-lr 5e-6 --warmup 20 --no-reinit-special --val-every 100 --save-every 100000 > $L/logs/train_$N.log 2>&1
CK=$(ls -t $L/runs/$N/step_*.pt 2>/dev/null | head -1)
[ -z "$CK" ] && { logmd "TRAIN_FAIL $N $(grep -m1 -A3 Traceback $L/logs/train_$N.log | tr '\n' ' ' | cut -c1-300)"; exit 1; }
logmd "TRAIN_DONE $N $CK"
EV_THETA_G=4000000 EV_MAXSEQ=131072 bash $L/code/ev4.sh $N $CK > $L/logs/ev_$N.log 2>&1
logmd "R16_DONE"
