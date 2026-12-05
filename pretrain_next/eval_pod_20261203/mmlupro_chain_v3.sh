#!/bin/bash
# mmlupro_chain_v3.sh (eval pod; 2026-12-05 01:00 Dubai): the rest of mmlupro_chain_v2.sh (stages 1, 2 and the MCQ generation diagnosis are
# done): BBH 3-shot CoT for step 7000 and Saga, after the step-8000 eval AND the avg678 eval.
set -u; D=/opt/flag_eval; L=$D/results/mmlupro_chain.log; RS=$D/results/REASON_SUMMARY.log; PY=/opt/omni-tide-20261102/.venv/bin/python
say(){ echo "$(date -u +%T) $*" >> $L; }
say "chain v3: waits for EVAL_DONE 0008000 and AVG_EVAL_DONE (avg678)"
until grep -q "EVAL_DONE step 0008000" $D/results/step_0008000/progress.log 2>/dev/null && grep -q -E "AVG_EVAL_DONE|AVG_FAILED" $D/ckpt_avg/avg678.log 2>/dev/null; do sleep 60; done
say "stage 3: step 7000 BBH CoT"; bash $D/run_step_eval.sh 7000 rbbh_cot3 > $D/results/mmlupro_s3.out 2>&1
$PY $D/summarize_reason.py $D/results/step_0007000 step7000 >> $RS 2>&1; say "stage 3 done: $(tail -1 $RS | cut -c1-200)"
say "stage 4: Saga BBH CoT"; env CKPT=$D/ckpt/saga_x24q.f16.pt EVAL_CFG=$D/saga_kf7b65.json EVAL_FAST=0 bash $D/run_step_eval.sh saga_x24q rbbh_cot3 > $D/results/mmlupro_s4.out 2>&1
$PY $D/summarize_reason.py $D/results/step_saga_x24q saga_x24q >> $RS 2>&1; say "stage 4 done: $(tail -1 $RS | cut -c1-200)"
say MMLUPRO_CHAIN_DONE
