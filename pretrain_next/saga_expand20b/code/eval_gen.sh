#!/bin/bash
# GSM8K (8-shot CoT) + HumanEval (0-shot) with the unchanged fulleval7b.py (the pod-M copy that scored x24q:
# /opt/epode_data2/oldeval/fulleval7b.py), specs gsm8k_cot:8:64 and humaneval:0:64 as in /opt/saga_loop/eval/base_x24q_ref.
# usage: eval_gen.sh NAME CKPT [specs...]
source /opt/pretrain_next/saga_expand20b/code/env.sh gen "$@"
N=$1; C=$2; shift 2; SPECS=${@:-gsm8k_cot:8:64 humaneval:0:64}
export HF_ALLOW_CODE_EVAL=1 KF_EVALCACHE=0
cd $R && $PY $W/code/run_expanded.py fulleval /opt/epode_data2/oldeval/fulleval7b.py --ckpt "$C" --out $W/results/gen_$N --specs $SPECS > $W/logs/gen_$N.log 2>&1
echo "GEN_EXIT $N $?" >> $W/logs/gen_$N.log
