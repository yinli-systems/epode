#!/bin/bash
# queue_runner2.sh: same queue semantics as queue_runner.sh (re-reads code/ingest_queue.txt
# before every source, one source at a time, 4 procs on cores 158-161, nice 19, .done/.failed markers) but the disk rule is: start a
# source only if /opt free >= 150 GB + the source's selected download size (list size / every); a watchdog pauses (SIGSTOP) the running
# ingest if free drops below 150 GB and resumes it (SIGCONT) above 200 GB.
cd /opt/fd1t; source code/env.sh
FLOOR=150; L=logs/queue_runner2.log
free_gb() { df -B1G --output=avail /opt | tail -1 | tr -d " "; }
while true; do
  next=""; while read S E; do [ -z "$S" ] && continue; [ -f logs/qnew_$S.done ] || [ -f logs/qnew_$S.failed ] && continue; next="$S $E"; break; done < code/ingest_queue.txt
  [ -z "$next" ] && { echo "$(date -u +%T) QUEUE_EMPTY" >> $L; break; }; set -- $next
  need=$(timeout 600 $PY code/ingest_hf.py list $1 2>/dev/null | tail -1 | awk -v e=$2 '{ printf "%d", $3 / e + 1 }')
  [ -z "$need" ] && need=100
  if [ $(free_gb) -lt $((FLOOR + need)) ]; then echo "$(date -u +%T) wait: $1 needs ~${need} GB + ${FLOOR} floor, free $(free_gb)" >> $L; sleep 900; continue; fi
  echo "$(date -u +%T) start $1 every $2 (~${need} GB)" >> $L
  nice -n 19 taskset -c 158-161 $PY code/ingest_hf.py run $1 --procs 4 --every $2 > logs/ingest_$1.log 2>&1 &
  P=$!; paused=0
  while kill -0 $P 2>/dev/null; do
    f=$(free_gb)
    if [ $paused = 0 ] && [ $f -lt $FLOOR ]; then pkill -STOP -P $P; kill -STOP $P; paused=1; echo "$(date -u +%T) PAUSE $1 free ${f} GB" >> $L; fi
    if [ $paused = 1 ] && [ $f -gt 200 ]; then kill -CONT $P; pkill -CONT -P $P; paused=0; echo "$(date -u +%T) RESUME $1 free ${f} GB" >> $L; fi
    sleep 60
  done
  wait $P && { touch logs/qnew_$1.done; echo "$(date -u +%T) done $1" >> $L; } || { touch logs/qnew_$1.failed; echo "$(date -u +%T) FAILED $1" >> $L; }
done
