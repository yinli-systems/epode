#!/bin/bash
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT
until grep -q EV_DONE $L/logs/ev_r4_dpo.log 2>/dev/null || grep -q "TRAIN_FAIL r4" /workspace/saga_loop/LOG.md; do sleep 30; done
until grep -q EV_DONE $L/logs/ev_m1.log 2>/dev/null; do sleep 20; done
for N in r1_lc r23_sft r4_dpo m1; do [ -f $L/eval/$N/loopstress.json ] || (retry env PYTHONPATH=/opt/saga_chat/vplug:$CHAT:$HERE $PY_VLLM $L/code/loopstress.py $L/hfx/$N $L/eval/$N/loopstress.json > $L/eval/$N/loopstress.log 2>&1; python3 $L/code/summ.py $N > /dev/null) & sleep 100; done; wait
for N in r1_lc r23_sft r4_dpo m1; do logmd "STRESS $N $(tail -1 $L/eval/$N/loopstress.log | cut -c1-400)"; done
python3 $L/code/best.py deep_frontier_v2 r1_lc r23_sft r4_dpo m1 > $L/logs/best_r5.txt; logmd "RANKING $(tr '\n' ';' < $L/logs/best_r5.txt)"
read BN BCK BS < $L/logs/best_r5.txt; logmd "R5 base = $BN ($BS)"
W=$L/data/r5; mkdir -p $W
[ -s $L/data/r3/code_gen.jsonl ] || (UTIL=0.30 CODE_N=1 retry $PY_VLLM $L/code/r3_code.py gen $L/data/r3 2500 > $L/logs/r3_code_gen.log 2>&1) &
sleep 200
[ -s $W/rft_samples.jsonl ] || (UTIL=0.15 retry env PYTHONPATH=/opt/saga_chat/vplug:$CHAT:$HERE $PY_VLLM $L/code/r5_rft.py sample $L/hfx/$BN $W 9000 > $L/logs/r5_rft.log 2>&1) &
wait
$PY_VLLM $L/code/r3_code.py verify $L/data/r3 0 > $L/logs/r3_code_verify.log 2>&1
$PY_VLLM $L/code/r5_rft.py filter $W >> $L/logs/r5_rft.log 2>&1
logmd "R5_DATA $(tail -1 $L/logs/r3_code_verify.log) | $(tail -1 $L/logs/r5_rft.log)"
$PY_TRAIN $L/code/lpack.py $L/code/src_r5.json $L/data/pack_r5_16k --seq 16384 --workers 96 > $L/logs/pack_r5.log 2>&1
logmd "R5_PACKED $(grep PACKED $L/logs/pack_r5.log | head -1 | cut -c1-200)"
bash $L/code/train_eval2.sh r5_sft lc16k $BCK $L/data/pack_r5_16k 250 1.5e-5
