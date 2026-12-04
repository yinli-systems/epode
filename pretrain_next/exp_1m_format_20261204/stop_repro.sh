#!/bin/bash
# stop_repro.sh (experiment pod; 2026-12-04): stops OUR repro run and the first queue (the repro already matched the flagship at steps
# 7001-7002: identical data sha, loss 1.97865891456604 equal, 7002 within 1e-5). Exact PIDs, each checked against its command line first;
# logged to /opt/exp/KILL_LOG.txt. Touches nothing else.
set -u; LOG=/opt/exp/KILL_LOG.txt
for spec in "1853:exp_queue.sh" "1862:run_exp_arm.sh repro" "1870:flock" "1871:train_1gpu_rbias_entry.py"; do
  p=${spec%%:*}; want=${spec#*:}; cmd=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)
  case "$cmd" in *"$want"*) kill $p && echo "$(date -u +%FT%TZ) killed $p ($cmd)" | cut -c1-300 >> $LOG; echo "KILLED $p";;
    *) echo "skip $p: '$cmd'";; esac
done
sleep 15; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
