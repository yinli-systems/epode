#!/bin/bash
# runs all CPU data-prep stages sequentially (memory-guarded), logs to LOG.md
source /opt/saga_loop/code/env.sh; D=$L/data/big; mkdir -p $D
for st in puzzles math ifprompts l3 knowledge; do
  $PY_VLLM $L/code/prep_big.py $st $D > $L/logs/prep_$st.log 2>&1
  logmd "PREP $st: $(tail -1 $L/logs/prep_$st.log | cut -c1-200)"
done
logmd "PREP_BIG_DONE $(du -sh $D | cut -f1)"
