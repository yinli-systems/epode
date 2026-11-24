#!/bin/bash
# semantic regression baselines once L2 training has finished: best Saga ckpt + Qwen3 0.6B/1.7B/4B (same protocol, greedy)
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT; VP=/opt/saga_chat/vplug:$CHAT:$HERE
until grep -q "L2_DONE" /workspace/saga_loop/LOG.md; do sleep 60; done
run(){ N=$1; M=$2; X=${3:-}; [ -f $L/eval/$N/sem.json ] && return; waitvram 45
  retry env PYTHONPATH=$VP $PY_VLLM $L/code/sem_eval.py $N $M $X --util 0.10 > $L/logs/sem_$N.log 2>&1
  logmd "SEM $N $(grep SEM_DONE $L/logs/sem_$N.log | tail -1 | cut -d' ' -f3- | cut -c1-300)"; }
run r12_fix $L/hfx/r12_fix
run qwen3_1.7b /opt/saga_loop/models/qwen3-1.7b --hf
run qwen3_0.6b /opt/train-cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca --hf
run qwen3_4b_inst /opt/frame-studio/models/qwen3-4b-instruct --hf
logmd "SEM_BASE_DONE"
