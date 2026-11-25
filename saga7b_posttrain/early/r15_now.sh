#!/bin/bash
# R15 restarted alone (2026-11-25): started at the same moment as R17, its vLLM memory profile counted R17's loading as its own
# overhead and left only 8.4 GiB of KV cache (91k tokens, ~4.6 x 20k) -- far too little for 8k-token thinking traces. Same command
# as r15_par.sh with a larger budget now that R17 is already resident (R17 ~45 GB + R15 0.55 x 275 GB fit).
source /opt/saga_loop/code/env.sh; cd $CHAT
logmd "R15_REASON_START (thinking teacher, restarted alone with UTIL 0.55)"
[ -s $L/data/big/r15_reason.jsonl ] || UTIL=0.55 retry $PY_VLLM $L/code/r15_reason.py $L/data/big/r15_reason.jsonl 16000 > $L/logs/r15_reason.log 2>&1
logmd "R15_REASON $(grep R15_REASON $L/logs/r15_reason.log | tail -1)"
