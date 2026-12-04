#!/bin/bash
# switch_router_first.sh QK. Stops the waiting exp_queue_k.sh (exact PID, cmdline
# checked) and starts exp_queue_r.sh (router A/B after arm C's evals) and exp_queue_k2.sh (K arms after QUEUE_R_DONE). Logged in KILL_LOG.txt.
set -u; K=/opt/exp/KILL_LOG.txt; c=$(ps -o args= -p $1 2>/dev/null); echo "PID $1: $c"
case "$c" in "bash exp_queue_k.sh"*) ;; *) echo "not exp_queue_k.sh -> nothing done"; exit 1;; esac
kill $1; sleep 1; echo "$(date -u +%FT%TZ) kill $1 (exp_queue_k.sh, waiting): router A/B first (exp_queue_r.sh), K arms after it (exp_queue_k2.sh)" >> $K
cd /opt/exp && (setsid nohup bash exp_queue_r.sh > queue_r.out 2>&1 < /dev/null &) && (setsid nohup bash exp_queue_k2.sh > queue_k2.out 2>&1 < /dev/null &)
sleep 2; ps -eo pid,args | grep -E "[e]xp_queue|[e]val_fast" | cut -c1-100
