#!/bin/bash
source /opt/saga_loop/code/env.sh; cd $L
until grep -q DL_ALL_DONE $L/logs/dl.log 2>/dev/null; do sleep 60; done
until grep -q "PREP knowledge" /workspace/saga_loop/LOG.md; do sleep 60; done
logmd "DL $(grep -E '^DONE|LIST_FAIL' $L/logs/dl.log | tr '\n' ';' | cut -c1-900)"
$PY_VLLM $L/code/kcpt2.py $L/data/kcpt2 > $L/logs/kcpt2.log 2>&1
logmd "KCPT2 $(tail -1 $L/logs/kcpt2.log)"
