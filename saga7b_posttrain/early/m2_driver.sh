#!/bin/bash
# after R8 eval: m2 = 0.75 r11_chat + 0.25 r1_lc (WiSE-style merge vs forgetting), eval with ABF theta, re-rank everything.
set -u; source /opt/saga_loop/code/env.sh; cd $CHAT
until grep -q "| r8_chat" /workspace/saga_loop/LOG.md; do sleep 30; done
until [ -f $L/logs/best_final.txt ]; do sleep 15; done
mkdir -p $L/runs/m2
$PY_TRAIN $L/code/merge.py $L/runs/m2/step_000001.pt $(ls -t $L/runs/r11_chat/step_*.pt | head -1):0.75 $L/runs/r1_lc/step_000300.pt:0.25 > $L/logs/merge_m2.log 2>&1
logmd "M2 merged: $(tail -1 $L/logs/merge_m2.log | cut -c1-200)"
EV_THETA_G=1000000 bash $L/code/ev3.sh m2 $L/runs/m2/step_000001.pt > $L/logs/ev_m2.log 2>&1
python3 $L/code/summ.py m2 >> /workspace/saga_loop/LOG.md
python3 $L/code/best.py r1_lc r5_sft r6_dpo r10_cpt32 r11_chat r8_chat m2 > $L/logs/best_final2.txt; logmd "RANKING_FINAL2 $(tr '\n' ';' < $L/logs/best_final2.txt)"
