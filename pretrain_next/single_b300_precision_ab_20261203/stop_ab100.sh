#!/bin/bash
# stop_ab100.sh: stop MY 100-step precision comparison (the NVFP4 run is the
# last one; lossless and MXFP8 are already finished). Exact PIDs only, listed and verified first, logged. The other session's files and any
# process not started by ab100_precision.sh are not touched.
L=/opt/ab100_20261203/kills.log
mapfile -t P < <(ps -eo pid=,args= | awk -v me=$$ '$1 != me && ($0 ~ /ab100_precision\.sh/ || $0 ~ /ab100_nvfp4_sm103/) && $0 !~ /stop_ab100/ {print $1}')
echo "candidates: ${P[*]}"; for p in "${P[@]}"; do echo "  $p $(ps -o args= -p $p | cut -c1-140)"; done
for p in "${P[@]}"; do
  ps -o args= -p $p | grep -q -E "ab100_precision\.sh|ab100_nvfp4_sm103" || continue
  kill $p 2>/dev/null && echo "$(date -u +%FT%TZ) KILL $p $(ps -o args= -p $p 2>/dev/null | cut -c1-80)" >> $L
done
sleep 5; echo "left: $(ps -eo args= | grep -c -E "ab100_precision\.sh|ab100_nvfp4_sm103" ) (includes this grep)"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; echo "$(date -u +%FT%TZ) stopped manually" >> /opt/ab100_20261203/ab100.log
