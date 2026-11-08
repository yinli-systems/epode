#!/bin/bash
# Keep the container's memory (mostly page cache of the training reels) well below the 503 GB cgroup limit, so
# /workspace (FUSE) reads and writes during DiLoCo syncs never wait on direct reclaim. Reclaims only cache via the
# cgroup v2 memory.reclaim interface (cold pages first); no file is deleted. Checks every 60 s.
C=/sys/fs/cgroup; HI=${MG_HI:-400}; LO=${MG_LO:-370}
while true; do
  m=$(( $(cat $C/memory.current) >> 30 ))
  if [ "$m" -gt "$HI" ]; then
    echo "$(( m - LO ))G" > $C/memory.reclaim 2>/dev/null
    echo "$(date -u +%H:%M:%S) reclaim ${m}G -> $(( $(cat $C/memory.current) >> 30 ))G"
  fi
  sleep 60
done
