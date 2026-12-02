#!/bin/bash
# qa_loop_20261202.sh: every 2 min, run the content-quality gate (chunk_qa.py) on every finished chunk that has no QA result yet or whose
# CHUNK.json is newer than its result (rebuilt / compacted). Results in fix_blockers/qa/. Stop: touch logs/qa_loop.stop
cd /opt/fd1t; L=logs/qa_loop.log
while [ ! -f logs/qa_loop.stop ]; do
  todo=""
  for f in reels_s1/*_c[0-9][0-9][0-9]/CHUNK.json; do c=$(basename $(dirname $f)); q=fix_blockers/qa/$c.json
    { [ -f $q ] && [ ! $f -nt $q ]; } || todo="$todo $c"; done
  [ -n "$todo" ] && nice -n 15 /opt/fd1t/venv/bin/python code/fix_blockers/chunk_qa.py $todo 2>&1 | sed "s/^/$(date -u +%T) /" | cut -c1-400 >> $L
  sleep 120
done
