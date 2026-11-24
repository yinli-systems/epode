#!/bin/bash
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT; VP=/opt/saga_chat/vplug:$CHAT:$HERE
until grep -q "R8_MTGEN_DONE" /workspace/saga_loop/LOG.md; do sleep 30; done
$PY_TRAIN $L/code/lpack.py $L/code/src_r8.json $L/data/pack_r8_16k --seq 16384 --workers 96 > $L/logs/pack_r8.log 2>&1
logmd "R8_PACKED $(grep PACKED $L/logs/pack_r8.log | head -1 | cut -c1-200)"
bash $L/code/train_eval2.sh r8_chat lc16k $L/runs/r1_lc/step_000300.pt $L/data/pack_r8_16k 200 1e-5
retry env PYTHONPATH=$VP $PY_VLLM $L/code/loopstress.py $L/hfx/r8_chat $L/eval/r8_chat/loopstress.json > $L/eval/r8_chat/loopstress.log 2>&1
python3 $L/code/summ.py r8_chat >> /workspace/saga_loop/LOG.md; logmd "R8_EVAL_DONE"
# R9: ABF long-context probe (theta_global 1e6) on the R7 long-context mix, from r1_lc
logmd "R9 ABF probe start"
LC_THETA_G=1000000 EV_THETA_G=1000000 bash $L/code/train_eval2.sh r9_abf lc16k $L/runs/r1_lc/step_000300.pt $L/data/pack_r7_16k 400 1.5e-5
