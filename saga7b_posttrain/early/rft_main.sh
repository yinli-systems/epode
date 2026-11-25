#!/bin/bash
# Main-line RFT (2026-11-25): rft_driver.sh adapted to the short-context main line. After main_sft1 (from x24q, native theta, 4k):
# 3 rounds of on-policy RFT (the model answers math / semantic / puzzle items, only verified-correct answers are kept) with a
# 1/4-weight replay of the main SFT mix; each round trained 150 steps at 5e-6 and fully evaluated; kept only if best.py prefers it
# AND nonreg.py finds no evaluated metric worse than the previous model beyond noise.
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT; VP=/opt/saga_chat/vplug:$CHAT:$HERE
waitmark SFT_MAIN_DONE
PREV=main_sft1
for RD in 1 2 3; do
  while pgrep -f "saga_loop/code/ev|lc_train.py" >/dev/null; do sleep 30; done
  N=mrft$RD; logmd "RFT_START $N from $PREV"
  NK_MATH=20000 SEED=$RD UTIL=0.40 retry env PYTHONPATH=$VP $PY_VLLM $L/code/rft_round.py $L/hfx/$PREV $L/data/big/$N.jsonl 8000 > $L/logs/${N}_gen.log 2>&1
  logmd "RFT_DATA $N $(grep RFT_DATA $L/logs/${N}_gen.log | tail -1 | cut -c1-300)"
  python3 - <<PY
import json
s = [['$N', '/opt/saga_loop/data/big/$N.jsonl', 'chat', 999999, 1.0, False]] + [[n, p, k, c, w * 0.25, x] for n, p, k, c, w, x in json.load(open('/opt/saga_loop/code/src_main.json'))]
json.dump(s, open('/opt/saga_loop/code/src_$N.json', 'w'), indent=0)
PY
  $PY_TRAIN $L/code/lpack3.py $L/code/src_$N.json $L/data/pack_${N}_4k --seq 4096 --workers 32 > $L/logs/pack_$N.log 2>&1
  CK=$(ls -t $L/runs/$PREV/step_*.pt | head -1)
  EV_THETA_G=0 EV_MAXSEQ=8192 NIAH_LENS=4000 LC_THETA_G=0 LC_SEQ=4096 LC_CKPT=0 ACCUM=16 bash $L/code/train_eval4.sh $N lc16k $CK $L/data/pack_${N}_4k 150 5e-6
  B=$(python3 $L/code/best.py $PREV $N | head -1 | cut -d' ' -f1)
  # keep a round only if it wins on the composite AND no evaluated metric regressed against the previous model (nonreg.py)
  if [ "$B" = "$N" ] && python3 $L/code/nonreg.py $N $PREV > $L/logs/nonreg_$N.log 2>&1; then KEEP=$N; else KEEP=$PREV; fi
  logmd "RFT_ROUND_DONE $N best_so_far=$KEEP composite_pick=$B $(tail -1 $L/logs/nonreg_$N.log | cut -c1-250)"; PREV=$KEEP
done
logmd "RFT_MAIN_DONE best=$PREV"
