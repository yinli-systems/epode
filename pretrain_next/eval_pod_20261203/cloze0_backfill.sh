#!/bin/bash
# cloze0_backfill.sh: MMLU cloze moves to 0-shot (5-shot cost ~70 GPU-min).
# 1 stop the old backfill driver (cloze_backfill.sh, ours, exact PID from ps) so it never starts the 5-shot step-2000 run; its running
#   step-1000 5-shot child finishes and is kept aside in units_cloze5/ (reference only, not merged into SUMMARY)
# 2 run 0-shot cloze for steps 1000 and 2000 (the column mmlu_cloze in SUMMARY.tsv is 0-shot from now on)
D=/opt/flag_eval; L=$D/results/cloze_backfill.log
for p in $(ps -eo pid=,args= | awk '$0 ~ /bash \/opt\/flag_eval\/cloze_backfill\.sh/ && $0 !~ /awk/ {print $1}'); do
  echo "$(date -u +%FT%TZ) kill $p $(ps -o args= -p $p)" >> $D/kills.log; kill $p; done
while ps -eo args | grep -v grep | grep -q "run_step_eval.sh 1000 mmlu_cloze5"; do sleep 20; done
mkdir -p $D/results/step_0001000/units_cloze5 && mv $D/results/step_0001000/units/mmlu_cloze5_* $D/results/step_0001000/units_cloze5/ 2>/dev/null
echo "$(date -u +%T) 5-shot step 1000 kept aside: $(grep -h FLAGEVAL $D/results/step_0001000/units_cloze5/*.log | grep '"mmlu_continuation"' | cut -c1-200)" >> $L
for st in 1000 2000; do bash $D/run_step_eval.sh $st mmlu_cloze0; echo "$(date -u +%T) 0-shot step $st: $(grep "^$st" $D/results/SUMMARY.tsv | tail -1)" >> $L; done
echo CLOZE0_DONE >> $L
