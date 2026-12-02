#!/bin/bash
# cont_resume.sh TAG: resume the 1B continuation (same run dir, optimizer/data state kept) with the data snapshot reels_TAG / mix_TAG.
D=/opt/pretrain_next/dense1b_20261202; OUT=$D/runs/main1b_cont; TAG=$1
( while true; do ls $OUT/step_*.pt 2>/dev/null | head -n -2 | while read f; do rm -f "$f" && echo "$(date -u +%FT%TZ) retain: removed $f" >> $D/ckpt_retain.log; done; sleep 120; done ) & RP=$!
pgrep -f "auto_eval_cont.sh main1b_cont" > /dev/null || setsid nohup bash $D/auto_eval_cont.sh main1b_cont >> $D/auto_eval_cont.out 2>&1 < /dev/null &
flock -n /opt/pretrain_next/.gpu_lock bash $D/run_dense1b.sh main1b_cont 60000 32 4 REELS=$D/reels_$TAG MIXFILE=$D/mix_$TAG.txt \
  SEED=20261203 LR=6e-4 WARMUP=300 DECAY=0 KF_OPT17=2 KF_GUARD=4 SAVE_EVERY=250 RESUME=1
kill $RP
