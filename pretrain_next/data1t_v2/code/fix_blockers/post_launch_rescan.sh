#!/bin/bash
# post_launch_rescan.sh - READ-ONLY audit after launch (fix_blockers 2026-12-01): full v2 13-gram re-scan of every compacted chunk
# (the pre-launch check was the exact key check). Expected: 0 dropped docs per chunk. Writes /opt/fd1t/fix_blockers/decon_v2_post/<chunk>/SUMMARY.json
# and one line per chunk to logs/POST_LAUNCH_RESCAN.jsonl. Never modifies reels (the trainer mmaps them). Low priority: PROCS (default 4), nice 19.
# If a chunk unexpectedly shows hits, its docs go to the decon list of the NEXT data chunk review, not into the live chunk.
cd /opt/fd1t; source code/env.sh; export TMPDIR=/opt/tmp; O=/opt/fd1t/fix_blockers; P=${PROCS:-4}
for d in reels_s1/*_c[0-9][0-9][0-9]; do
  c=$(basename $d); [ -f $d/CHUNK.pre_compaction.json ] || continue; [ -f $O/decon_v2_post/$c/SUMMARY.json ] && continue
  nice -n 19 ionice -c3 $PY code/fix_blockers/decon_v2_scan_reels.py --chunk $c --procs $P --out $O/decon_v2_post >> $O/logs/post_launch_rescan.log 2>&1
  $PY -c "import json,time;d=json.load(open('$O/decon_v2_post/$c/SUMMARY.json'));print(json.dumps(dict(utc=time.strftime('%FT%TZ',time.gmtime()),chunk='$c',docs=d['docs'],dropped=d['dropped'])))" >> $O/logs/POST_LAUNCH_RESCAN.jsonl
done
