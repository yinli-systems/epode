#!/bin/bash
# stop verify loop v1 (stop file, exact PID wait), archive non-code FLAG markers, start v2
O=/opt/fd1t/fix_blockers; cd /opt/fd1t
touch $O/reels_verify_loop.stop
for i in $(seq 1 100); do kill -0 2801345 2>/dev/null || break; sleep 3; done
kill -0 2801345 2>/dev/null && { echo STILL_RUNNING; exit 1; }
python3 /opt/tmp/mk_verify_v2.py || exit 2
mkdir -p $O/FLAG_archive_20261202
for f in $O/FLAG_*; do b=$(basename $f); [ "$b" = FLAG_code_src_c000 ] && continue; [ -f "$f" ] && mv $f $O/FLAG_archive_20261202/ && echo "$(date -u +%FT%TZ) moved $b to FLAG_archive_20261202 (shard_used_twice false-fail)" >> $O/logs/flag_archive.log; done
rm -f $O/reels_verify_loop.stop
setsid nohup bash code/fix_blockers/reels_verify_loop_v2.sh >> $O/logs/reels_verify_loop_v2.out 2>&1 < /dev/null &
echo started $!
