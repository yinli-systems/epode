#!/bin/bash
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT
until grep -q "R6_EVAL_DONE\|TRAIN_FAIL r6" /workspace/saga_loop/LOG.md; do sleep 30; done
python3 $L/code/best.py r1_lc r5_sft r6_dpo r23_sft r4_dpo > $L/logs/best_r7.txt; logmd "RANKING7 $(tr '\n' ';' < $L/logs/best_r7.txt)"
read BN BCK BS < $L/logs/best_r7.txt; logmd "R7 base = $BN"
until grep -q "WROTE lc_mtchain" $L/logs/lcdata3.log; do sleep 20; done
$PY_TRAIN $L/code/lpack.py $L/code/src_r7.json $L/data/pack_r7_16k --seq 16384 --workers 96 > $L/logs/pack_r7.log 2>&1
logmd "R7_PACKED $(grep PACKED $L/logs/pack_r7.log | head -1 | cut -c1-200)"
bash $L/code/train_eval2.sh r7_lc lc16k $BCK $L/data/pack_r7_16k 500 1.5e-5
retry env PYTHONPATH=/opt/saga_chat/vplug:$CHAT:$HERE $PY_VLLM $L/code/loopstress.py $L/hfx/r7_lc $L/eval/r7_lc/loopstress.json > $L/eval/r7_lc/loopstress.log 2>&1
python3 $L/code/summ.py r7_lc >> /workspace/saga_loop/LOG.md; logmd "R7_EVAL_DONE"
