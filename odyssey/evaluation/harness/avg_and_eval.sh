#!/bin/bash
# avg_and_eval.sh TAG STEP1 STEP2 [...].
# Averages the eval exports of the given steps on CPU (nice 19) into /opt/flag_eval/ckpt_avg/TAG.pt, then runs the full eval on it as a
# tagged run (results/step_TAG, row in results/SUMMARY_extra.tsv, no pruning). The eval waits for our GPUs like any step eval.
D=/opt/flag_eval; TAG=$1; shift; mkdir -p $D/ckpt_avg; OUT=$D/ckpt_avg/$TAG.pt; L=$D/ckpt_avg/$TAG.log
ins=""; for s in "$@"; do f=$D/ckpt/step_$(printf %07d $s).pt; [ -f $f ] || { echo "missing $f" >> $L; exit 1; }; ins="$ins $f"; done
echo "$(date -u +%T) averaging $*" >> $L
nice -n 19 /opt/omni-tide-20261102/.venv/bin/python $D/avg_ckpts.py $OUT $ins >> $L 2>&1 || { echo "AVG_FAILED" >> $L; exit 1; }
echo "$(date -u +%T) eval start" >> $L
CKPT=$OUT bash $D/run_step_eval.sh $TAG >> $L 2>&1
echo "$(date -u +%T) AVG_EVAL_DONE $(tail -1 $D/results/SUMMARY_extra.tsv)" >> $L
