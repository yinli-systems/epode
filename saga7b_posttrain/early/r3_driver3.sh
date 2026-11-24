#!/bin/bash
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT
until grep -q "R2_GEN_DONE" /workspace/saga_loop/LOG.md; do sleep 20; done
while pgrep -f "saga_loop/code/judge.py" >/dev/null; do sleep 20; done
logmd "R3_CODE2_START"
[ -s $L/data/r3/code_gen.jsonl ] || retry $PY_VLLM $L/code/r3_code.py gen $L/data/r3 6000 > $L/logs/r3_code_gen.log 2>&1
$PY_VLLM $L/code/r3_code.py verify $L/data/r3 0 > $L/logs/r3_code_verify.log 2>&1
logmd "R3_CODE2_DONE $(tail -1 $L/logs/r3_code_verify.log)"
