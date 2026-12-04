#!/bin/bash
# reason_chain.sh. Runs the logical-reasoning units
# (make_reason_tasks.py configs, make_units.py groups rbbh_fs3 / ragi_logic0 / ranli0 / rbbh_cot3) through run_step_eval.sh, so the GPU claim,
# reserve, sharding and OOM rules are the usual ones:
#   1 after the smoke test passed (test_reason_units.sh: every rc=0): step 6000, the three cheap groups (BBH direct, AGIEval logic, ANLI)
#   2 after step 7000's regular eval (EVAL_DONE): step 7000, all four groups incl. BBH 3-shot CoT
#   3 Saga x24q (its own config) on all four groups, for the comparison
# Each stage appends one REASON line (summarize_reason.py) to results/REASON_SUMMARY.log.
set -u; D=/opt/flag_eval; L=$D/results/reason_chain.log; RS=$D/results/REASON_SUMMARY.log; PY=/opt/omni-tide-20261102/.venv/bin/python
say(){ echo "$(date -u +%T) $*" >> $L; }
until grep -q REASON_TEST_DONE $D/results/reason_test/test.log 2>/dev/null; do sleep 15; done
if [ "$(grep -c 'rc=0' $D/results/reason_test/test.log)" -lt 4 ]; then say "REASON_CHAIN_ABORT smoke test failed: $(grep rc= $D/results/reason_test/test.log | tr '\n' ' ')"; exit 1; fi
say "smoke test ok; stage 1: step 6000 rbbh_fs3,ragi_logic0,ranli0"
bash $D/run_step_eval.sh 6000 rbbh_fs3,ragi_logic0,ranli0 > $D/results/reason_stage1.out 2>&1
$PY $D/summarize_reason.py $D/results/step_0006000 step6000 >> $RS 2>&1; say "stage 1 done: $(tail -1 $RS | cut -c1-300)"
until grep -q "EVAL_DONE step 0007000" $D/results/step_0007000/progress.log 2>/dev/null; do sleep 30; done
say "stage 2: step 7000 rbbh_cot3,rbbh_fs3,ragi_logic0,ranli0"
bash $D/run_step_eval.sh 7000 rbbh_cot3,rbbh_fs3,ragi_logic0,ranli0 > $D/results/reason_stage2.out 2>&1
$PY $D/summarize_reason.py $D/results/step_0007000 step7000 >> $RS 2>&1; say "stage 2 done: $(tail -1 $RS | cut -c1-300)"
say "stage 3: Saga x24q all four groups"
CKPT=$D/ckpt/saga_x24q.f16.pt EVAL_CFG=$D/saga_kf7b65.json bash $D/run_step_eval.sh saga_x24q rbbh_cot3,rbbh_fs3,ragi_logic0,ranli0 > $D/results/reason_stage3.out 2>&1
$PY $D/summarize_reason.py $D/results/step_saga_x24q saga_x24q >> $RS 2>&1; say "stage 3 done: $(tail -1 $RS | cut -c1-300)"
say "REASON_CHAIN_DONE"
