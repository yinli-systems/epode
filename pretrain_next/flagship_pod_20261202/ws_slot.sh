#!/bin/bash
# /opt/ws_slot.sh CMD... (FLAGSHIP pod; 2026-12-03 00:58Z): same protocol as the rr gateway's /opt/ws_slot.sh (backup agent 2026-12-01):
# run CMD while holding one of the TWO /workspace writer slots (flock on /dev/shm/ws_slot1.lock / ws_slot2.lock); blocks until a slot is free.
# After the data pod and the rr gateway are shut down, this pod is the only one of ours writing to /workspace, so the slots live here.
while true; do
  for i in 1 2; do
    exec 9>>/dev/shm/ws_slot$i.lock
    if flock -n 9; then
      echo "pid=$$ since=$(date -u +%FT%TZ) cmd=$*" | cut -c1-300 > /dev/shm/ws_slot$i.owner
      "$@"; rc=$?
      : > /dev/shm/ws_slot$i.owner; exec 9>&-; exit $rc
    fi
    exec 9>&-
  done
  sleep 3
done
