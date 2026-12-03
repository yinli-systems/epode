#!/bin/bash
# cloze5_step2000.sh: once the 0-shot backfill is done, run MMLU cloze
# 5-shot for step 2000 with the stock scorer (4 shards), then also file step 1000's kept-aside 5-shot units so both rows carry 5-shot.
D=/opt/flag_eval; L=$D/results/cloze_backfill.log
until grep -q CLOZE0_DONE $L; do sleep 15; done
cp -n $D/results/step_0001000/units_cloze5/mmlu_cloze5_*.json $D/results/step_0001000/units/ 2>/dev/null
python3 $D/summarize_step.py $D/results/step_0001000 1000 | tail -1 >> $D/results/SUMMARY.tsv
echo "$(date -u +%T) step 1000 with 5-shot cloze: $(tail -1 $D/results/SUMMARY.tsv)" >> $L
bash $D/run_step_eval.sh 2000 mmlu_cloze5; echo "$(date -u +%T) step 2000 with 5-shot cloze: $(grep '^2000' $D/results/SUMMARY.tsv | tail -1)" >> $L
echo CLOZE5_DONE >> $L
