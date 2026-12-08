#!/bin/bash
# switch_fastq2.sh QF (experiment pod; 2026-12-05 01:45 Dubai): stops OUR exp_queue_fast.sh (exact PID, cmdline checked; its child
# run_exp_arm_r.sh R2 keeps running) and starts exp_queue_fast2.sh (decisiveness arms D1/D2 before the K arms). Logged in KILL_LOG.txt.
set -u; K=/opt/exp/KILL_LOG.txt; c=$(ps -o args= -p $1 2>/dev/null); echo "PID $1: $c"
case "$c" in "bash exp_queue_fast.sh"*) ;; *) echo "not exp_queue_fast.sh -> nothing done"; exit 1;; esac
kill $1; sleep 1; echo "$(date -u +%FT%TZ) kill $1 (exp_queue_fast.sh; R2 trainer left running): replaced by exp_queue_fast2.sh (router LR arms D1/D2 first)" >> $K
cd /opt/exp && (setsid nohup bash exp_queue_fast2.sh > queue_fast2.out 2>&1 < /dev/null &)
sleep 2; ps -eo pid,args | grep -E "[e]xp_queue|[r]un_exp_arm" | cut -c1-100
