#!/bin/bash
# after BIG_SFT: 2 rounds of on-policy RFT (math/semantic/puzzles, verified) with replay; each round trained + fully evaluated; keep if better
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT; VP=/opt/saga_chat/vplug:$CHAT:$HERE
waitmark BIG_SFT_DONE
PREV=big_sft1
for RD in 1 2 3; do
  while pgrep -f "saga_loop/code/ev|lc_train.py" >/dev/null; do sleep 30; done
  N=rft$RD; logmd "RFT_START $N from $PREV"
  NK_MATH=20000 SEED=$RD UTIL=0.40 retry env PYTHONPATH=$VP $PY_VLLM $L/code/rft_round.py $L/hfx/$PREV $L/data/big/$N.jsonl 8000 > $L/logs/${N}_gen.log 2>&1
  logmd "RFT_DATA $N $(grep RFT_DATA $L/logs/${N}_gen.log | tail -1 | cut -c1-300)"
  python3 - <<PY
import json
s = [['$N', '/opt/saga_loop/data/big/$N.jsonl', 'chat', 999999, 1.0, False]] + [[n, p, k, c, w * 0.25, x] for n, p, k, c, w, x in json.load(open('/opt/saga_loop/code/src_big.json'))]
json.dump(s, open('/opt/saga_loop/code/src_$N.json', 'w'), indent=0)
PY
  $PY_TRAIN $L/code/lpack3.py $L/code/src_$N.json $L/data/pack_${N}_16k --seq 16384 --workers 32 > $L/logs/pack_$N.log 2>&1
  CK=$(ls -t $L/runs/$PREV/step_*.pt | head -1)
  TG=$(cat $L/theta_g.txt 2>/dev/null || echo 4000000)
  EV_THETA_G=$TG EV_MAXSEQ=131072 LC_THETA_G=$TG LC_SEQ=16384 LC_CKPT=8 ACCUM=16 bash $L/code/train_eval4.sh $N lc16k $CK $L/data/pack_${N}_16k 150 5e-6
  B=$(python3 $L/code/best.py $PREV $N | head -1 | cut -d' ' -f1); logmd "RFT_ROUND_DONE $N best_so_far=$B"; PREV=$B
done
logmd "RFT_DONE best=$PREV"
