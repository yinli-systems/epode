#!/bin/bash
# (named ev_* so R15 and friends wait) fixed R14 IF generation -> smoke tests of every remaining generator -> early semantic RFT round on L2 -> R14 completion marker
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT; VP=/opt/saga_chat/vplug:$CHAT:$HERE
[ -s $L/data/big/if_verified.jsonl ] || UTIL=0.42 retry $PY_VLLM $L/code/r14_if.py $L/data/big/if_prompts_60k.jsonl $L/data/big/if_verified.jsonl > $L/logs/r14_if.log 2>&1
logmd "R14_IF $(grep R14_IF $L/logs/r14_if.log | tail -1)"
# smoke tests (tiny sizes) so a bug can't burn hours later
python3 $L/code/smoke_make.py > $L/logs/smoke_make.log 2>&1
SM=$L/data/smoke; mkdir -p $SM
UTIL=0.42 $PY_VLLM $L/code/smoke/r15_reason.py $SM/r15.jsonl 20 > $L/logs/smoke_r15.log 2>&1; logmd "SMOKE r15 rc=$? $(tail -1 $L/logs/smoke_r15.log | cut -c1-150) rows=$(wc -l < $SM/r15.jsonl 2>/dev/null)"
UTIL=0.42 $PY_VLLM $L/code/smoke/r17_code.py $SM/r17.jsonl 40 > $L/logs/smoke_r17.log 2>&1; logmd "SMOKE r17 rc=$? $(tail -1 $L/logs/smoke_r17.log | cut -c1-150)"
UTIL=0.42 $PY_VLLM $L/code/smoke/r18_style.py $SM/r18.jsonl > $L/logs/smoke_r18.log 2>&1; logmd "SMOKE r18 rc=$? $(tail -1 $L/logs/smoke_r18.log | cut -c1-150)"
UTIL=0.42 $PY_VLLM $L/code/smoke/r19_long.py $SM/r19.jsonl > $L/logs/smoke_r19.log 2>&1; logmd "SMOKE r19 rc=$? $(tail -1 $L/logs/smoke_r19.log | cut -c1-150)"
SEED=3 UTIL=0.30 env PYTHONPATH=$VP $PY_VLLM $L/code/rft_round.py $L/hfx/l2_64k $SM/rft.jsonl 60 > $L/logs/smoke_rft.log 2>&1; logmd "SMOKE rft rc=$? $(grep RFT_DATA $L/logs/smoke_rft.log | tail -1 | cut -c1-150)"
# early semantic RFT on the best model (L2): model's own verified-correct answers with a strict final-answer line
N=rft0; logmd "RFT_START $N from l2_64k"
SEED=11 UTIL=0.40 retry env PYTHONPATH=$VP $PY_VLLM $L/code/rft_round.py $L/hfx/l2_64k $L/data/big/$N.jsonl 9000 > $L/logs/${N}_gen.log 2>&1
logmd "RFT_DATA $N $(grep RFT_DATA $L/logs/${N}_gen.log | tail -1 | cut -c1-300)"
if [ -s $L/data/big/$N.jsonl ]; then
  python3 - <<'PY'
import json
s = [['rft0', '/opt/saga_loop/data/big/rft0.jsonl', 'chat', 999999, 1.0, False], ['r12_sft', '/opt/saga_loop/data/r12_sft.jsonl', 'chat', 99999, 0.4, False],
     ['r14', '/opt/saga_loop/data/big/r14_sft.jsonl', 'chat', 999999, 0.4, False], ['if_verified', '/opt/saga_loop/data/big/if_verified.jsonl', 'chat', 15000, 0.5, False],
     ['math_sft2', '/opt/saga_loop/data/r3/math_sft2.jsonl', 'chat', 6000, 0.5, False], ['lc32_mdqa', '/opt/saga_loop/data/lc32/lc_mdqa.jsonl', 'chat', 99999, 0.15, False]]
json.dump(s, open('/opt/saga_loop/code/src_rft0.json', 'w'), indent=0)
PY
  $PY_TRAIN $L/code/lpack3.py $L/code/src_rft0.json $L/data/pack_rft0_16k --seq 16384 --workers 32 > $L/logs/pack_rft0.log 2>&1
  logmd "RFT0_PACKED $(grep PACKED $L/logs/pack_rft0.log | head -1 | cut -c1-200)"
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  LC_THETA_G=4000000 LC_SEQ=16384 LC_CKPT=8 $PY_TRAIN $L/code/lc_train.py --kind saga7b --init $L/runs/l2_64k/step_001200.pt --data $L/data/pack_rft0_16k --out $L/runs/$N --steps 150 \
    --micro 1 --accum 16 --lr 5e-6 --emb-lr 3e-6 --warmup 15 --no-reinit-special --val-every 100 --save-every 100000 > $L/logs/train_$N.log 2>&1
  CK=$(ls -t $L/runs/$N/step_*.pt 2>/dev/null | head -1)
  if [ -n "$CK" ]; then logmd "TRAIN_DONE $N $CK"; EV_THETA_G=4000000 EV_MAXSEQ=131072 bash $L/code/ev4.sh $N $CK > $L/logs/ev_$N.log 2>&1; else logmd "TRAIN_FAIL $N"; fi
fi
logmd "R14_GEN_DONE"
