#!/bin/bash
# p2p_push_reels.sh (runs on the DATA pod; 2026-12-02 18:40Z): second route for the flagship pod's training data. The flagship pod pulls
# chunks from /workspace alphabetically (restore_reels_flag.sh, 2 streams, avg ~66 MB/s); this lane pushes VERIFIED final chunks directly
# pod-to-pod in REVERSE order with 4 parallel rsync streams (~37 MB/s total measured), no /workspace involved. Same protocol as the pull side:
# lock dir on the flagship pod (/opt/flag_setup/reels_lock/<c>), md5 check there against the data pod's own list, then reels_done/<c>.ok with
# bk_reels.sh's signature ("final <md5 of CHUNK.json>"), which is exactly what the pull side expects, so neither side copies a chunk twice.
K="ssh -i /opt/fd1t/.ssh/xfer_ed25519 -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -c aes128-gcm@openssh.com -p ${POD_PORT}"
H=root@${POD_IP}; R=/opt/fd1t/reels_s1; V=/opt/fd1t/fix_blockers/verified; S=/opt/backup_20261201/reels_state; W=/opt/pretrain_next/checks/p2p_push
mkdir -p $W; L=$W/push.log; say(){ echo "$(date -u +%T) $*" >> $L; }
while [ ! -f $W/STOP ]; do
  did=0
  for d in $(ls -d $R/*_c[0-9][0-9][0-9] | sort -r); do
    c=$(basename $d); [ -f $V/$c.ok ] && [ -f $d/CHUNK.json ] || continue
    sig="final $(md5sum < $d/CHUNK.json | cut -c1-32)"
    rs=$($K $H "cat /opt/flag_setup/reels_done/$c.ok 2>/dev/null"); [ "$rs" = "$sig" ] && continue
    $K $H "mkdir -p /opt/flag_setup/reels_lock && mkdir /opt/flag_setup/reels_lock/$c" 2>/dev/null || continue
    t0=$(date +%s); (cd $R && find $c -type f ! -name '*.tmp' | sort) > $W/$c.files
    if [ -f $S/$c.ok ] && [ "$(cat $S/$c.ok)" = "$sig" ] && [ -f $S/$c.local.md5 ]; then cp $S/$c.local.md5 $W/$c.md5
    else (cd $R && xargs -a $W/$c.files -d '\n' nice -n 19 md5sum) > $W/$c.md5; fi
    $K $H "mkdir -p $R/$c"; split -n r/4 -d $W/$c.files $W/$c.part.
    for f in $W/$c.part.0*; do nice -n 10 rsync -rt --whole-file --inplace --no-perms --no-owner --no-group --files-from=$f -e "$K" $R/ $H:$R/ >> $W/rsync.log 2>&1 & done; wait
    if $K $H "cd $R && nice -n 19 md5sum -c --quiet" < $W/$c.md5 > $W/$c.check 2>&1; then
      $K $H "mkdir -p /opt/flag_setup/reels_done && echo '$sig' > /opt/flag_setup/reels_done/$c.ok"; say "OK $c $(du -sm $d | cut -f1) MB $(( $(date +%s) - t0 )) s"; did=1
    else say "MD5_FAIL $c ($(grep -c FAILED $W/$c.check))"; fi
    $K $H "rmdir /opt/flag_setup/reels_lock/$c"; rm -f $W/$c.part.0*
  done
  [ $did = 0 ] && sleep 300
done
