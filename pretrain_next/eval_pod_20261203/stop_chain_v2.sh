#!/bin/bash
# stop_chain_v2.sh PID (eval pod; 2026-12-05 01:00 Dubai): stops OUR waiting mmlupro_chain_v2.sh (exact PID, cmdline checked; it is only
# sleeping in its wait for EVAL_DONE 0008000) and starts mmlupro_chain_v3.sh (same BBH CoT stages, after the avg678 eval). Logged.
set -u; K=/opt/flag_eval/results/KILL_LOG.txt; c=$(ps -o args= -p $1 2>/dev/null); echo "PID $1: $c"
case "$c" in "bash mmlupro_chain_v2.sh"*) ;; *) echo "not mmlupro_chain_v2.sh -> nothing done"; exit 1;; esac
kill $1; sleep 1; echo "$(date -u +%FT%TZ) kill $1 ($c, waiting for EVAL_DONE 8000): replaced by mmlupro_chain_v3.sh so the avg678 eval goes first" >> $K
cd /opt/flag_eval && (setsid nohup bash avg678_queue.sh > results/avg678_queue.out 2>&1 < /dev/null &) && (setsid nohup bash mmlupro_chain_v3.sh > results/mmlupro_chain_v3.out 2>&1 < /dev/null &)
sleep 2; ps -eo pid,args | grep -E "[a]vg678_queue|[m]mlupro_chain_v3|[a]vg_ckpts" | cut -c1-90
