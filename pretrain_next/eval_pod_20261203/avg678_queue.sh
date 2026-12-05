#!/bin/bash
# avg678_queue.sh. Uniform weight average of the flagship
# eval exports 6000 / 7000 / 8000 (avg_ckpts.py, CPU, nice 19) right now - before the step-8000 eval prunes step_0006000.pt - into
# ckpt_avg/avg678.pt, then the full eval on it (run_step_eval.sh avg678, own results dir, row in SUMMARY_extra.tsv, never pruned). Its eval
# waits for the step-8000 eval and the routing-tie backfill, so it gets GPU 2 before the BBH CoT stages (mmlupro_chain_v3.sh waits for it).
set -u; D=/opt/flag_eval; L=$D/ckpt_avg/avg678.log; mkdir -p $D/ckpt_avg
echo "$(date -u +%T) averaging 6000 7000 8000" >> $L
nice -n 19 /opt/omni-tide-20261102/.venv/bin/python $D/avg_ckpts.py $D/ckpt_avg/avg678.pt $D/ckpt/step_0006000.pt $D/ckpt/step_0007000.pt $D/ckpt/step_0008000.pt >> $L 2>&1 \
  || { echo "AVG_FAILED" >> $L; exit 1; }
echo "$(date -u +%T) averaged; waiting for EVAL_DONE step 0008000 and ROUTER_TIE_BACKFILL_DONE" >> $L
until grep -q "EVAL_DONE step 0008000" $D/results/step_0008000/progress.log 2>/dev/null && grep -q ROUTER_TIE_BACKFILL_DONE $D/results/router_tie.log 2>/dev/null; do sleep 20; done
echo "$(date -u +%T) eval start" >> $L
CKPT=$D/ckpt_avg/avg678.pt bash $D/run_step_eval.sh avg678 >> $L 2>&1
echo "$(date -u +%T) AVG_EVAL_DONE $(tail -1 $D/results/SUMMARY_extra.tsv)" >> $L
