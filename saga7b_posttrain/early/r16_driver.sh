#!/bin/bash
# R16 semantic data generation: runs right after L2 training ends (GPU shared with L2 eval at low util), before R14/R15 gen
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT
until grep -q "L2_DONE\|TRAIN_DONE l2_64k" /workspace/saga_loop/LOG.md; do sleep 60; done
while pgrep -f "lc_train.py" >/dev/null; do sleep 30; done
logmd "R16_GEN_START (semantic: datasets+puzzles2+ambiguity, gold-verified)"
[ -s $L/data/big/r16_sem.jsonl ] || UTIL=0.30 retry $PY_VLLM $L/code/r16_sem.py $L/data/big/r16_sem.jsonl > $L/logs/r16_sem.log 2>&1
logmd "R16_DATA $(grep R16_DATA $L/logs/r16_sem.log | tail -1 | cut -c1-300)"
logmd "R16_GEN_DONE"
