#!/bin/bash
# lang_paloma_10000.sh: after the ref_bpb backfill releases
# the GPU, step 10000: (1) Paloma + main_v2 BPB (run_suite_bpb.sh, same protocol as step 6000 / Saga / Qwen), (2) BLiMP + LAMBADA through
# run_step_eval.sh under the label lang10000 (rows go to SUMMARY_extra.tsv, SUMMARY.tsv untouched), then summarize_lang.py.
set -u; D=/opt/flag_eval; L=$D/results/lang_paloma_10000.log; PY=/opt/omni-tide-20261102/.venv/bin/python
say(){ echo "$(date -u +%T) $*" >> $L; }
until [ $(grep -c "backfill done" $D/results/ref_bpb.log) -ge 2 ]; do sleep 10; done
say "start suite bpb 10000"; bash $D/run_suite_bpb.sh 10000; say "suite done: $(grep SUITEBPB $D/results/suite_bpb/suite_step0010000.log | tr '\n' ' ' | cut -c1-500)"
say "start BLiMP+LAMBADA 10000"
CKPT=$D/ckpt/step_0010000.pt bash $D/run_step_eval.sh lang10000 lblimp0,lambada0 > $D/results/lang_10000.out 2>&1
$PY $D/summarize_lang.py $D/results/step_lang10000 step10000 >> $D/results/LANG_SUMMARY.log 2>&1
say "LANG_PALOMA_DONE $(tail -1 $D/results/LANG_SUMMARY.log | cut -c1-300)"
