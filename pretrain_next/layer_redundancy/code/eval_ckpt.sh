#!/bin/bash
# fast_mc (avg8 + 5-shot MMLU) + held-out BPB of one compressed / healed checkpoint, same protocol as the ablations.
# usage: eval_ckpt.sh NAME CKPT.pt  -> one line in $W/results/heal_evals.jsonl
source /opt/pretrain_next/layer_redundancy/code/env.sh evalckpt "$@"
cd $R
echo "[{\"name\": \"$1\", \"spec\": {}}]" > $W/code/variants/self_$1.json
lockrun $PY $W/code/fast_mc_multi.py --ckpt $2 --variants $W/code/variants/self_$1.json --out $W/results/heal_evals.jsonl \
  --tasks hellaswag,arc_challenge,arc_easy,piqa,winogrande,boolq,openbookqa,sciq,mmlu --fewshot mmlu:5 > $W/logs/evalckpt_$1.log 2>&1
echo "EVALCKPT_EXIT $1 $?" >> $W/logs/evalckpt_$1.log
grep -E "FASTMC_MULTI |EVALCKPT_EXIT|Traceback" $W/logs/evalckpt_$1.log
