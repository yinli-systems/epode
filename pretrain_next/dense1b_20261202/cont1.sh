#!/bin/bash
# 1B continuation segment 1: init from the final step-8600 weights (fresh
# optimizers), re-warm 300 steps to LR 6e-4 (half the original peak), then constant (no decay: a short anneal is added before the run stops).
# Data: verified chunks only, hard-linked snapshot reels_cont1, flagship make_mix shares. New seed -> different document order.
D=/opt/pretrain_next/dense1b_20261202; OUT=$D/runs/main1b_cont
( while true; do ls $OUT/step_*.pt 2>/dev/null | head -n -2 | while read f; do rm -f "$f" && echo "$(date -u +%FT%TZ) retain: removed $f" >> $D/ckpt_retain.log; done; sleep 120; done ) & RP=$!
setsid nohup bash $D/auto_eval_cont.sh main1b_cont > $D/auto_eval_cont.out 2>&1 < /dev/null &
flock -n /opt/pretrain_next/.gpu_lock bash $D/run_dense1b.sh main1b_cont 60000 32 4 REELS=$D/reels_cont1 MIXFILE=$D/mix_cont1.txt \
  INIT=$D/eval_ckpts/step_0008600.pt SEED=20261203 LR=6e-4 WARMUP=300 DECAY=0 KF_OPT17=2 KF_GUARD=4 SAVE_EVERY=500
kill $RP
