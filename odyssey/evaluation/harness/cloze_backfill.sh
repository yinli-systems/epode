#!/bin/bash
# cloze_backfill.sh (EVAL pod; 2026-12-03 10:25Z): add MMLU cloze 5-shot to the already evaluated steps 1000 and 2000.
# Step 1000 now; step 2000 once its MBPP rerun (run_step_eval.sh 2000 mbpp_lf3) has finished, so the two runs never share units.tsv.
D=/opt/flag_eval; L=$D/results/cloze_backfill.log
echo "$(date -u +%T) step 1000 cloze start" >> $L
bash $D/run_step_eval.sh 1000 mmlu_cloze5; echo "$(date -u +%T) step 1000 cloze done: $(grep '^1000' $D/results/SUMMARY.tsv | tail -1)" >> $L
while ps -eo args | grep -v grep | grep -q "run_step_eval.sh 2000"; do sleep 20; done
echo "$(date -u +%T) step 2000 cloze start" >> $L
bash $D/run_step_eval.sh 2000 mmlu_cloze5; echo "$(date -u +%T) step 2000 cloze done: $(grep '^2000' $D/results/SUMMARY.tsv | tail -1)" >> $L
echo CLOZE_BACKFILL_DONE >> $L
