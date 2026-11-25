#!/bin/bash
source /opt/saga_loop/code/env.sh; cd $CHAT
until [ -f $L/dl/qwen3_30b_thinking_fp8/.done ]; do sleep 60; done
true
logmd "R15_REASON_START (thinking teacher)"
[ -s $L/data/big/r15_reason.jsonl ] || UTIL=0.40 retry $PY_VLLM $L/code/r15_reason.py $L/data/big/r15_reason.jsonl 16000 > $L/logs/r15_reason.log 2>&1
logmd "R15_REASON $(grep R15_REASON $L/logs/r15_reason.log | tail -1)"
