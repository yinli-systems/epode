#!/bin/bash
# kills data-build / pack jobs if the container cgroup memory exceeds LIMIT_GB (default 380 of 468)
LIM=${1:-380}
while true; do
  m=$(( $(cat /sys/fs/cgroup/memory.current) / 1073741824 ))
  if [ $m -gt $LIM ]; then pkill -9 -f "cpt2_stream.py|lpack3.py|lpack2.py|cpt2_data.py"; echo "$(date -u) MEMGUARD killed data jobs at ${m}GiB" >> /opt/saga_loop/logs/memguard.log; fi
  sleep 10
done
