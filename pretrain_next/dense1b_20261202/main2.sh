#!/bin/bash
# main1b 续跑（同一 OUT、同一超参），额外 KEY=VAL 传给 run_dense1b.sh（如 KF_PROFILE_AT=510 KF_PDL=1）。
D=/opt/pretrain_next/dense1b_20261202; OUT=$D/runs/main1b
( while true; do ls $OUT/step_*.pt 2>/dev/null | head -n -2 | while read f; do rm -f "$f" && echo "$(date -u +%FT%TZ) retain: removed $f" >> $D/ckpt_retain.log; done; sleep 120; done ) & RP=$!
flock -n /opt/pretrain_next/.gpu_lock bash $D/run_dense1b.sh main1b 8600 32 4 REELS=$D/reels KF_OPT17=2 KF_GUARD=4 KF_VAL_EVERY=1000 SAVE_EVERY=500 RESUME=1 $(cat $D/main2.extra 2>/dev/null)
kill $RP
