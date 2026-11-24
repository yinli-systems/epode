#!/bin/bash
while true; do m=$(( $(cat /sys/fs/cgroup/memory.current) / 1073741824 ))
  if [ $m -gt 380 ]; then pkill -9 -f "prep_big.py|kcpt2.py"; echo "$(date -u) MEMGUARD2 killed prep_big at ${m}GiB" >> /opt/saga_loop/logs/memguard.log; fi; sleep 10; done
