#!/bin/bash
# R17 code + text-reasoning data (execution / gold verified); runs after R15 reasoning distillation, when no train/eval is running
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT
waitmark R15_REASON
while pgrep -f "saga_loop/code/ev|lc_train.py|r1[456]_[a-z]*\.py" >/dev/null; do sleep 30; done
logmd "R17_GEN_START (KodCode execution-verified code + FOLIO/ProofWriter/LogiQA2 gold-verified reasoning)"
[ -s $L/data/big/r17_code.jsonl ] || UTIL=0.42 retry $PY_VLLM $L/code/r17_code.py $L/data/big/r17_code.jsonl 24000 > $L/logs/r17_code.log 2>&1
logmd "R17_DATA $(grep R17_DATA $L/logs/r17_code.log | tail -1 | cut -c1-300)"
