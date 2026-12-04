#!/bin/bash
# stop_find.sh (pod vm9; 2026-12-04): stop MY accidental "find / -name kf17_opt.py" (it would walk the /workspace network mount). Exact PIDs, listed first, logged.
ps -eo pid=,args= | awk '$2=="find" && $3=="/" && /kf17_opt.py/ {print $1}' > /tmp/find_pids.txt
cat /tmp/find_pids.txt | while read p; do echo "$p $(ps -o args= -p $p | cut -c1-80)"; kill $p && echo "$(date -u +%FT%TZ) KILL $p accidental find / (would scan /workspace)" >> /opt/ab100_20261203/kills.log; done
sleep 1; ps -eo pid,args | grep "find /" | grep -v grep | wc -l
