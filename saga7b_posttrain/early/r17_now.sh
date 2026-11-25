#!/bin/bash
# R17 started right away beside R15 (2026-11-25: the K stage was stopped by the user, so the whole GPU is free for data
# generation; R15 UTIL 0.40 + R17 UTIL 0.42 fit together). Same command and marker as r17_driver.sh, without its waits.
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT
logmd "R17_GEN_START (KodCode execution-verified code + FOLIO/ProofWriter/LogiQA2 gold-verified reasoning, beside R15)"
[ -s $L/data/big/r17_code.jsonl ] || UTIL=0.42 retry $PY_VLLM $L/code/r17_code.py $L/data/big/r17_code.jsonl 24000 > $L/logs/r17_code.log 2>&1
logmd "R17_DATA $(grep R17_DATA $L/logs/r17_code.log | tail -1 | cut -c1-300)"
