#!/bin/bash
# fast_mc (avg8 + 5-shot MMLU) of one model, the x24q protocol (saga_fastmc2 lq job), unchanged fast_mc.py via run_expanded.py.
# usage: eval_fastmc.sh NAME CKPT(.pt | virtual .json)    -> $W/results/fastmc_NAME.json, log $W/logs/fastmc_NAME.log
source /opt/pretrain_next/saga_expand20b/code/env.sh fastmc "$@"
cd $R && $PY $W/code/run_expanded.py fastmc fast_mc.py --ckpt "$2" --out $W/results/fastmc_$1.json \
  --tasks hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq,mmlu --fewshot mmlu:5 > $W/logs/fastmc_$1.log 2>&1
echo "FASTMC_EXIT $1 $?" >> $W/logs/fastmc_$1.log
