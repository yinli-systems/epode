#!/bin/bash
# backup_then_delete_norm.sh SRC_DIR... - ~14:00 UTC via main (option A "back up, then delete"): free /opt on the
# new pod for 1T checkpoints by moving norm shards that s1 does not need to the persistent volume.
# For every norm shard (part-*.jsonl.zst) under the given norm/<g>/<s> dirs:
#   skipped if claimed by a filter (.tlock), already filtered (clean/<g>/<s>/<shard>.fdone: cleanup.py removes it anyway) or shipped to Epode;
#   copied with the existing sync path (rsync over the xfer key -> Epode:/workspace/flagship_data_1t_20261130/norm/<g>/<s>/), in batches;
#   VERIFIED from Epode (stat size of the /workspace copy == local size), and only then deleted locally;
#   every deletion -> /opt/fd1t/logs/delete_norm_backedup_20261201.log  (utc, path, bytes, backup path).
# /workspace rules: probe Epode's /workspace first (as sync_ws2: 1 MB read must take <= 5 s, else back off 10 min); never more than 2 rsync
# writers to Epode at once (sync_ws.sh + sync_ws2.sh count: wait while >= 2 others run); never touches the new pod's /workspace.
# Stop: touch /opt/fd1t/fix_blockers/backup_norm.stop
cd /opt/fd1t
K="ssh -i /opt/fd1t/.ssh/xfer_ed25519 -o StrictHostKeyChecking=no -o BatchMode=yes -o ServerAliveInterval=30 -p ${POD_PORT}"
H=root@${POD_IP}; D=/workspace/flagship_data_1t_20261130
L=/opt/fd1t/fix_blockers/logs/backup_norm.log; DL=/opt/fd1t/logs/delete_norm_backedup_20261201.log; STOP=/opt/fd1t/fix_blockers/backup_norm.stop
BATCH=${BATCH:-40}
say() { echo "$(date -u +%FT%TZ) $*" >> $L; }
others() { ps -eo args | grep -E '^rsync .*157\.157\.221\.177:/workspace' | grep -vc 'fix_blockers/tmp/bk_' ; }   # /workspace writer streams (not mine)
for SRC in "$@"; do
  g=$(echo $SRC | cut -d/ -f2); s=$(echo $SRC | cut -d/ -f3)
  while [ ! -f $STOP ]; do
    # next batch of eligible shards (sorted; stable across rounds)
    mkdir -p /opt/fd1t/fix_blockers/tmp; LIST=/opt/fd1t/fix_blockers/tmp/bk_${g}_${s}.txt; : > $LIST
    for f in $(ls $SRC/part-*.jsonl.zst 2>/dev/null); do
      b=$(basename $f)
      [ -e $f.tlock ] || [ -e $f.shipped ] || [ -e clean/$g/$s/$b.fdone ] && continue
      echo "norm/$g/$s/$b" >> $LIST; [ $(wc -l < $LIST) -ge $BATCH ] && break
    done
    [ -s $LIST ] || { say "DONE_SRC $SRC"; break; }
    t0=$(date +%s); $K $H "timeout 10 head -c 1M /workspace/AGENTS.md > /dev/null"; dt=$(( $(date +%s) - t0 ))
    if [ $dt -gt 5 ]; then say "probe slow ${dt}s, backoff"; sleep 600; continue; fi
    while [ "$(others)" -ge 2 ]; do sleep 60; done
    t0=$(date +%s); bytes=$(cat $LIST | xargs stat -c %s | awk '{s+=$1} END {print s}')
    timeout 7200 nice -n 19 ionice -c3 rsync --files-from=$LIST --size-only --no-perms --no-owner --no-group --inplace -e "$K" /opt/fd1t/ $H:$D/ >> /opt/fd1t/fix_blockers/logs/backup_norm.rsync.log 2>&1 &
    RP=$!; yielded=0
    while kill -0 $RP 2>/dev/null; do      # strict <= 2 /workspace writers: if 2 others are writing, yield (stop my rsync, retry later)
      sleep 20; if [ "$(others)" -ge 2 ]; then pkill -P $RP; kill $RP 2>/dev/null; yielded=1; fi
    done
    wait $RP; rc=$?
    if [ $yielded = 1 ]; then say "YIELD (2 other /workspace writers) $SRC"; sleep 120; continue; fi
    [ $rc = 0 ] || { say "RSYNC_FAIL rc=$rc $SRC (batch kept locally)"; sleep 300; continue; }
    dt=$(( $(date +%s) - t0 + 1 )); say "COPIED $(wc -l < $LIST) files $((bytes / 1048576)) MB in ${dt}s ($((bytes / 1048576 / dt)) MB/s) $SRC"
    # verify sizes on Epode, delete only exact-size matches
    $K $H "cd $D && xargs stat -c '%s %n'" < $LIST > /opt/fd1t/fix_blockers/tmp/bk_remote.txt 2>/dev/null
    n=0
    while read sz rel; do
      [ -f /opt/fd1t/$rel ] || continue
      lsz=$(stat -c %s /opt/fd1t/$rel)
      if [ "$sz" = "$lsz" ] && [ ! -e /opt/fd1t/$rel.tlock ]; then
        rm -f /opt/fd1t/$rel && echo "$(date -u +%FT%TZ) /opt/fd1t/$rel $lsz $D/$rel" >> $DL && n=$((n + 1))
      else
        say "SIZE_MISMATCH_OR_CLAIMED $rel local=$lsz remote=$sz (kept)"
      fi
    done < /opt/fd1t/fix_blockers/tmp/bk_remote.txt
    say "DELETED $n verified files from $SRC; free $(df -BG --output=avail /opt | tail -1 | tr -d ' ')"
  done
done
say "ALL_DONE"
