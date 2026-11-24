#!/bin/bash
# kills data-build jobs when REAL (anonymous) memory in the container exceeds LIM GiB (page cache is reclaimable and ignored)
LIM=${1:-300}
while true; do
  a=$(( $(grep -E '^anon ' /sys/fs/cgroup/memory.stat | awk '{print $2}') / 1073741824 ))
  if [ $a -gt $LIM ]; then pkill -9 -f "cpt2_stream.py|lpack3.py|lpack2.py|prep_big.py|kcpt2.py|cpt2_data.py"; echo "$(date -u) MEMGUARD_ANON killed data jobs at anon=${a}GiB" >> /opt/saga_loop/logs/memguard.log; fi
  sleep 10
done
