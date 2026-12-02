#!/bin/bash
# main1b 续跑，额外开关读自 main3.extra；若这次以非 0 退出（例如新开关编译失败），自动去掉开关再续跑一次（不会停机）。
D=/opt/pretrain_next/dense1b_20261202; OUT=$D/runs/main1b; EXTRA=$(cat $D/main3.extra 2>/dev/null)
( while true; do ls $OUT/step_*.pt 2>/dev/null | head -n -2 | while read f; do rm -f "$f" && echo "$(date -u +%FT%TZ) retain: removed $f" >> $D/ckpt_retain.log; done; sleep 120; done ) & RP=$!
run() { flock -n /opt/pretrain_next/.gpu_lock bash $D/run_dense1b.sh main1b 8600 32 4 REELS=$D/reels KF_OPT17=2 KF_GUARD=4 KF_VAL_EVERY=1000 SAVE_EVERY=500 RESUME=1 "$@"; }
run $EXTRA
if ! tail -1 $OUT/train.log | grep -q "^RC=0"; then
  echo "$(date -u +%FT%TZ) main3: run with extra [$EXTRA] ended $(tail -1 $OUT/train.log); fallback relaunch without extra" >> $D/KILL_LOG.txt
  sleep 10; run
fi
kill $RP
