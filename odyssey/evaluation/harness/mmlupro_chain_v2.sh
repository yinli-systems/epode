#!/bin/bash
# mmlupro_chain_v2.sh STAGE1_PID (eval pod; 2026-12-04 21:25 Dubai). Replaces mmlupro_chain.sh (its orchestrator was stopped by exact
# PID, results/KILL_LOG.txt) so the MCQ generation diagnosis runs right after
# stage 1, and the long BBH CoT stages wait for the step-8000 eval (only GPU 2 is ours now; every new ckpt is evaluated first).
#   wait for stage 1 (run_step_eval 7000 mmlupro5,mmluproc5, PID $1) -> summarize -> run_mcq_gen_diag.sh (step 7000 + Saga)
#   -> stage 2 Saga MMLU-Pro (torch path) -> wait for EVAL_DONE step 0008000 -> stage 3/4 BBH CoT step 7000 / Saga.
set -u; D=/opt/flag_eval; L=$D/results/mmlupro_chain.log; RS=$D/results/REASON_SUMMARY.log; PY=/opt/omni-tide-20261102/.venv/bin/python
say(){ echo "$(date -u +%T) $*" >> $L; }
say "chain v2 started (waits for stage 1 PID $1)"; while kill -0 $1 2>/dev/null; do sleep 5; done
$PY $D/summarize_reason.py $D/results/step_0007000 step7000 >> $RS 2>&1; say "stage 1 done: $(tail -1 $RS | grep -o '"mmlupro[^,]*,[^,]*' | tr '\n' ' ')"
say "mcq gen diag"; bash $D/run_mcq_gen_diag.sh; say "mcq gen diag done"
say "stage 2: Saga MMLU-Pro"; env CKPT=$D/ckpt/saga_x24q.f16.pt EVAL_CFG=$D/saga_kf7b65.json EVAL_FAST=0 bash $D/run_step_eval.sh saga_x24q mmlupro5,mmluproc5 > $D/results/mmlupro_s2.out 2>&1
$PY $D/summarize_reason.py $D/results/step_saga_x24q saga_x24q >> $RS 2>&1; say "stage 2 done: $(tail -1 $RS | grep -o '"mmlupro[^,]*,[^,]*' | tr '\n' ' ')"
say "waiting for EVAL_DONE step 0008000 before the BBH CoT stages"
until grep -q "EVAL_DONE step 0008000" $D/results/step_0008000/progress.log 2>/dev/null; do sleep 60; done
say "stage 3: step 7000 BBH CoT"; bash $D/run_step_eval.sh 7000 rbbh_cot3 > $D/results/mmlupro_s3.out 2>&1
$PY $D/summarize_reason.py $D/results/step_0007000 step7000 >> $RS 2>&1; say "stage 3 done: $(tail -1 $RS | cut -c1-200)"
say "stage 4: Saga BBH CoT"; env CKPT=$D/ckpt/saga_x24q.f16.pt EVAL_CFG=$D/saga_kf7b65.json EVAL_FAST=0 bash $D/run_step_eval.sh saga_x24q rbbh_cot3 > $D/results/mmlupro_s4.out 2>&1
$PY $D/summarize_reason.py $D/results/step_saga_x24q saga_x24q >> $RS 2>&1; say "stage 4 done: $(tail -1 $RS | cut -c1-200)"
say MMLUPRO_CHAIN_DONE
