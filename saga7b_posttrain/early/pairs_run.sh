#!/bin/bash
source /opt/saga_loop/code/env.sh; cd $CHAT; W=$L/data/r2
$PY_VLLM $L/code/r2_gen.py pairs $W > $L/logs/r2_pairs.log 2>&1
logmd "R2_GEN_DONE $(tail -1 $L/logs/r2_pairs.log)"
