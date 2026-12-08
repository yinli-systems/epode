#!/bin/bash
# pause_evals_run_C.sh EV EG PY (experiment pod; 2026-12-04 22:55 Dubai): stop OUR eval scripts (exact PIDs, cmdlines checked) and the eval
# probe they started, so the GPU is free for arm C; then start exp_queue_c.sh (arm C, then the evals again). Logged in /opt/exp/KILL_LOG.txt.
set -u; K=/opt/exp/KILL_LOG.txt
chk(){ local p=$1 pat=$2 c; c=$(ps -o args= -p $p 2>/dev/null); echo "PID $p: ${c:0:150}"; case "$c" in *"$pat"*) return 0;; *) echo "PID $p does not match '$pat' -> nothing done"; exit 1;; esac; }
chk $1 "eval_arms_v2.sh"; chk $2 "eval_arms_gen.sh"; [ "$3" = none ] || chk $3 "python"
kill $1 $2; sleep 1; [ "$3" = none ] || { kill $3; for i in $(seq 1 30); do kill -0 $3 2>/dev/null || break; sleep 1; done; }
echo "$(date -u +%FT%TZ) kill $1 (eval_arms_v2.sh) $2 (eval_arms_gen.sh) $3 (its running probe): pause evals so arm C (rerun, exp_entry v2) gets the GPU; exp_queue_c.sh restarts them after C" >> $K
mv /opt/exp/eval.log /opt/exp/eval_partial_before_C.log 2>/dev/null
cd /opt/exp && (setsid nohup bash exp_queue_c.sh > queue_c.out 2>&1 < /dev/null &)
sleep 75; tail -12 /opt/exp/runs/armC.log | cut -c1-220; nvidia-smi --query-gpu=memory.used --format=csv,noheader
