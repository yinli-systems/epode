#!/bin/bash
# mmlupro_chain.sh. Runs through run_step_eval.sh
# (usual GPU claim / reserve / shards / OOM halving):
#   1 step 7000: MMLU-Pro letters + cloze (fast path, EVAL_FAST default)          -> REASON line (summarize_reason.py)
#   2 Saga x24q: MMLU-Pro letters + cloze (torch path EVAL_FAST=0: the np2 port is validated on the flagship config only)
#   3 step 7000: BBH 3-shot CoT (the reasoning stage that was paused for the fast path)
#   4 Saga x24q: BBH 3-shot CoT (torch path)
# Each stage appends one REASON line to results/REASON_SUMMARY.log; log results/mmlupro_chain.log.
set -u; D=/opt/flag_eval; L=$D/results/mmlupro_chain.log; RS=$D/results/REASON_SUMMARY.log; PY=/opt/omni-tide-20261102/.venv/bin/python
say(){ echo "$(date -u +%T) $*" >> $L; }
SAGA="CKPT=$D/ckpt/saga_x24q.f16.pt EVAL_CFG=$D/saga_kf7b65.json EVAL_FAST=0"
say "stage 1: step 7000 MMLU-Pro"; bash $D/run_step_eval.sh 7000 mmlupro5,mmluproc5 > $D/results/mmlupro_s1.out 2>&1
$PY $D/summarize_reason.py $D/results/step_0007000 step7000 >> $RS 2>&1; say "stage 1 done: $(tail -1 $RS | grep -o '"mmlupro[^,]*,[^,]*' | tr '\n' ' ')"
say "stage 2: Saga MMLU-Pro"; env CKPT=$D/ckpt/saga_x24q.f16.pt EVAL_CFG=$D/saga_kf7b65.json EVAL_FAST=0 bash $D/run_step_eval.sh saga_x24q mmlupro5,mmluproc5 > $D/results/mmlupro_s2.out 2>&1
$PY $D/summarize_reason.py $D/results/step_saga_x24q saga_x24q >> $RS 2>&1; say "stage 2 done: $(tail -1 $RS | grep -o '"mmlupro[^,]*,[^,]*' | tr '\n' ' ')"
say "stage 3: step 7000 BBH CoT"; bash $D/run_step_eval.sh 7000 rbbh_cot3 > $D/results/mmlupro_s3.out 2>&1
$PY $D/summarize_reason.py $D/results/step_0007000 step7000 >> $RS 2>&1; say "stage 3 done: $(tail -1 $RS | cut -c1-200)"
say "stage 4: Saga BBH CoT"; env CKPT=$D/ckpt/saga_x24q.f16.pt EVAL_CFG=$D/saga_kf7b65.json EVAL_FAST=0 bash $D/run_step_eval.sh saga_x24q rbbh_cot3 > $D/results/mmlupro_s4.out 2>&1
$PY $D/summarize_reason.py $D/results/step_saga_x24q saga_x24q >> $RS 2>&1; say "stage 4 done: $(tail -1 $RS | cut -c1-200)"
say MMLUPRO_CHAIN_DONE
