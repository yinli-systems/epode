#!/bin/bash
# queue_runner.sh: re-reads code/ingest_queue.txt before every source (edit the txt, never this script); one source at a time,
# 4 procs (<=4 downloads), cores 158-161, nice 19; stops when /opt free < 800 GB.
cd /opt/fd1t; source code/env.sh
while pgrep -f "ingest_hf.py run dclm_hq" > /dev/null; do sleep 60; done
while true; do
  next=""; while read S E; do [ -z "$S" ] && continue; [ -f logs/qnew_$S.done ] || [ -f logs/qnew_$S.failed ] && continue; next="$S $E"; break; done < code/ingest_queue.txt
  [ -z "$next" ] && { echo QUEUE_EMPTY; break; }; set -- $next
  df -B1 --output=avail /opt | tail -1 | awk '{ exit ($1 < 800e9) }' || { echo "$(date -u +%T) LOW DISK before $1"; sleep 1800; continue; }
  echo "$(date -u +%T) start $1 every $2"
  if nice -n 19 taskset -c 158-161 $PY code/ingest_hf.py run $1 --procs 4 --every $2 > logs/ingest_$1.log 2>&1; then touch logs/qnew_$1.done; else touch logs/qnew_$1.failed; echo "FAILED $1"; fi
done
