#!/bin/bash
# R18 hard-math part started now beside the resident R15 (2026-11-25): R18's style part is done, so ~120 GB was idle until R15
# ends. Same command as r18_driver3.sh's last step (math_hard.jsonl and r18_mathhard.py were already produced by it), UTIL 0.42.
source /opt/saga_loop/code/env.sh; cd $CHAT
[ -s $L/data/big/math_hard.jsonl ] && [ -s $L/code/r18_mathhard.py ] || { logmd "R18 hard-math inputs missing"; exit 1; }
[ -s $L/data/big/r18_mathhard.jsonl ] || UTIL=0.42 retry $PY_VLLM $L/code/r18_mathhard.py $L/data/big/r18_mathhard.jsonl 16000 > $L/logs/r18_mathhard.log 2>&1
logmd "R18_MATHHARD $(grep R18_MATHHARD $L/logs/r18_mathhard.log | tail -1 | cut -c1-300)"
logmd "R18_GEN_DONE"
