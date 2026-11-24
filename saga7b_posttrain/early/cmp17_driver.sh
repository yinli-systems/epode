#!/bin/bash
set -u; source /opt/saga_loop/code/env.sh; cd $L
until grep -q "CMP phase1 done" /workspace/saga_loop/LOG.md; do sleep 30; done
bash $L/code/cmp_one.sh qwen3_1.7b /opt/saga_loop/models/qwen3-1.7b hf 0.06 33792 > $L/logs/cmp_q17.log 2>&1
logmd "CMP qwen3_1.7b core done"
until grep -q "CMP_DONE" /workspace/saga_loop/LOG.md; do sleep 30; done
retry $PY_VLLM $L/code/judge.py cmp_qwen3_1.7b 0.30 > $L/cmp/qwen3_1.7b/judge2.log 2>&1
retry $PY_VLLM $L/code/judge3.py cmp_qwen3_1.7b 0.30 > $L/cmp/qwen3_1.7b/judge3.log 2>&1
python3 $L/code/cmp_summ.py > $L/cmp/summary.txt; logmd "CMP_FINAL $(tr '\n' ' ' < $L/cmp/summary.txt | cut -c1-2000)"
