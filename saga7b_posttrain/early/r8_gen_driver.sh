#!/bin/bash
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT
until grep -q "JUDGE_NOISE" /workspace/saga_loop/LOG.md; do sleep 30; done
logmd "R8_MTGEN_START"
retry $PY_VLLM $L/code/r8_mtgen.py $L/data/r8_mtgen.jsonl 5000 > $L/logs/r8_mtgen.log 2>&1
logmd "R8_MTGEN_DONE $(tail -1 $L/logs/r8_mtgen.log)"
