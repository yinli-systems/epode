#!/bin/bash
# Keep page cache below the cgroup limit so /workspace reads never enter direct reclaim. Evicts only files training does not use.
while pgrep -f train_text13.py >/dev/null || sleep 300; do
  m=$(( $(cat /sys/fs/cgroup/memory.current) >> 30 ))
  if [ "$m" -gt 420 ]; then echo "$(date -u +%H:%M:%S) trigger ${m}G"; nice -n 19 python3 /tmp/kf_evict.py 200 | tail -1; fi
  sleep 300
done
