#!/bin/bash
# heldout_auto_refresh_loop.sh - standing loop (fix_blockers 2026-12-01): whenever a finished reels chunk (CHUNK.json, no build_reels running)
# is not yet covered by the installed reels_s1/heldout_v1 (no dockeys, or dockeys newer than the install), run heldout_refresh_install.sh.
# Every 30 min. Stop: touch /opt/fd1t/fix_blockers/heldout_refresh.stop
cd /opt/fd1t; L=/opt/fd1t/fix_blockers/logs/heldout_refresh.log
while [ ! -f fix_blockers/heldout_refresh.stop ]; do
  if true; then   # held-out lines appended later by running builds are covered by the next refresh
    need=0
    for d in reels_s1/*_c[0-9][0-9][0-9]; do
      [ -f $d/CHUNK.json ] || continue; k=fix_blockers/dockeys/$(basename $d).npz
      if [ ! -f $k ] || [ ! -d reels_s1/heldout_v1 ] || [ $k -nt reels_s1/heldout_v1 ]; then need=1; fi
    done
    if [ $need = 1 ]; then echo "$(date -u +%FT%TZ) REFRESH start" >> $L; bash code/fix_blockers/heldout_refresh_install.sh; echo "$(date -u +%FT%TZ) REFRESH rc=$?" >> $L; fi
  fi
  sleep 1800
done
