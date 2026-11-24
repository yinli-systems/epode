#!/bin/bash
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT
logmd "R3_CODE2_START"
[ -s $L/data/r3/code_gen.jsonl ] || UTIL=0.45 retry $PY_VLLM $L/code/r3_code.py gen $L/data/r3 2500 > $L/logs/r3_code_gen.log 2>&1
$PY_VLLM $L/code/r3_code.py verify $L/data/r3 0 > $L/logs/r3_code_verify.log 2>&1
logmd "R3_CODE2_DONE $(tail -1 $L/logs/r3_code_verify.log)"
