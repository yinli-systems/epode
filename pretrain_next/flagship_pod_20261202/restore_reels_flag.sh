#!/bin/bash
# restore_reels_flag.sh WORKER_ID (2026-12-02 ~18:10Z): training data for the flagship pod from the /workspace backup
# (RESTORE_AFTER_RESTART_zh.md §6). Two of these run (worker 1 and 2) = 2 READ streams; writers on /workspace are untouched (rr's 2 slots).
# A chunk is copied only when the backup marks it final and md5-verified ($W/reels_state/<c>.ok starts with "final", or "meta" for
# heldout/heldout_v1/_used), then md5-checked here against the backup's own list. Re-copies a chunk whose backup signature changes.
# Waits for the stack restore to finish first (one /workspace stream at a time until then). Health probe before every chunk.
export TMPDIR=/opt/tmp HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache/xdg
ID=${1:-1}; W=/workspace/newpod_backup_20261201; SRC=/workspace/flagship_data_1t_20261130/reels_s1; R=/opt/fd1t/reels_s1
D=/opt/flag_setup; DONE=$D/reels_done; LK=$D/reels_lock; mkdir -p $R $DONE $LK; L=$D/reels.log
say(){ echo "$(date -u +%T) w$ID $*" >> $L; }
probe(){ local t0=$(date +%s%N); timeout 10 head -c 1M /workspace/AGENTS.md > /dev/null || return 1; [ $(( ($(date +%s%N) - t0) / 1000000 )) -lt 5000 ]; }
until grep -q "restore_stack done" $D/restore.log 2>/dev/null; do sleep 20; done
[ $ID = 2 ] && sleep 30
while [ ! -f $D/REELS_STOP ]; do
  probe || { say "WS_PROBE_SLOW - pause 5 min"; sleep 300; continue; }
  timeout 60 rsync -rt --include='*.ok' --include='*.local.md5' --exclude='*' $W/reels_state/ $D/reels_state_ws/ 2>/dev/null
  todo=0; did=0
  for okf in $D/reels_state_ws/*.ok; do
    c=$(basename $okf .ok); sig=$(cat $okf)
    case "$sig" in final*|meta*) ;; *) todo=$((todo+1)); continue;; esac
    [ -f $DONE/$c.ok ] && [ "$(cat $DONE/$c.ok)" = "$sig" ] && continue
    [ -f $D/reels_state_ws/$c.local.md5 ] || { todo=$((todo+1)); continue; }
    mkdir $LK/$c 2>/dev/null || continue
    probe || { rmdir $LK/$c; say "WS_PROBE_SLOW before $c"; break; }
    t0=$(date +%s); mkdir -p $R/$c
    nice -n 19 ionice -c3 timeout 21600 rsync -rt --whole-file --inplace $SRC/$c/ $R/$c/ >> $D/rsync_reels_w$ID.log 2>&1; rc=$?
    if [ $rc = 0 ] && (cd $R && nice -n 19 md5sum -c --quiet $D/reels_state_ws/$c.local.md5 > $D/md5_$c.txt 2>&1); then
      echo "$sig" > $DONE/$c.ok; say "OK $c $(du -sm $R/$c | cut -f1) MB $(( $(date +%s) - t0 )) s"; did=$((did+1))
    else say "FAIL $c rsync=$rc md5_failed=$(grep -c FAILED $D/md5_$c.txt 2>/dev/null)"; todo=$((todo+1)); fi
    rmdir $LK/$c
  done
  [ $did = 0 ] && sleep 300
done
say "stopped"
