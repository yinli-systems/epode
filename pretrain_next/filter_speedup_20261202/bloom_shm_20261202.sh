#!/bin/bash
# 2026-12-02 13:20Z: build_reels packing is I/O-bound. Every worker sets random bits in an 8 GB file-backed MAP_SHARED Bloom
# (text_clean.ParaDedup, dedup_para/<G>.bloom). Each touched 4 KB page is dirtied and written back, over and over: about 114 GB written
# per worker per hour, PSI io full ~46%, workers stuck in balance_dirty_pages.
# Fix with identical semantics: the same bytes live on tmpfs (/dev/shm/fd1t_para/<G>.bloom), so mmap writes never reach the disk, and
# dedup_para/<G>.bloom becomes a symlink to it. ParaDedup opens the path, so it follows the link; no code change.
# The swap happens only while holding dedup_g/<G>.reels.lock (the lane loop holds it for dedup_group + every build of the group) and
# while no process maps the bloom. Durability: snapshot to dedup_para/<G>.bloom.snap every 30 min (regular file, so the backup picks it up).
# The original disk file is kept as dedup_para/<G>.bloom.disk_20261202 (nothing deleted).
# Restore after a restart: cp dedup_para/<G>.bloom.snap /dev/shm/fd1t_para/<G>.bloom && ln -sfn /dev/shm/fd1t_para/<G>.bloom dedup_para/<G>.bloom
# usage: bloom_shm_20261202.sh G
G=$1; cd /opt/fd1t; L=logs/bloom_shm.log; say(){ echo "$(date -u +%T) [$G] $*" >> $L; }
B=dedup_para/$G.bloom; S=/dev/shm/fd1t_para/$G.bloom; mkdir -p /dev/shm/fd1t_para
if [ ! -L $B ]; then
  say "waiting for dedup_g/$G.reels.lock"
  exec 9> dedup_g/$G.reels.lock; flock 9
  say "lock held"
  while :; do
    users=$(grep -l "dedup_para/$G.bloom" /proc/[0-9]*/maps 2>/dev/null | cut -d/ -f3 | tr '\n' ' ')
    [ -z "$users" ] && break
    say "bloom still mapped by: $users; waiting"; sleep 20
  done
  cp --sparse=always $B $S.tmp && cmp -s $B $S.tmp || { say "copy/cmp FAILED; leaving disk bloom in place"; rm -f $S.tmp; exit 1; }
  mv $S.tmp $S && mv $B $B.disk_20261202 && ln -s $S $B && say "swapped: $B -> $S (disk original kept as $B.disk_20261202)"
  flock -u 9; exec 9>&-
fi
while :; do
  sleep 1800
  cp --sparse=always $S $B.snap.tmp && mv $B.snap.tmp $B.snap && say "snapshot -> $B.snap"
done
