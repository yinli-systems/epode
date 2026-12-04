#!/bin/bash
# stop_mmlupro_chain.sh PID (eval pod; 2026-12-04 21:15 Dubai). Stops ONLY the orchestrating bash of OUR mmlupro_chain.sh (exact PID,
# cmdline checked first) so mmlupro_chain_v2.sh can run the MCQ generation diagnosis
# before the Saga stage. The running stage-1 run_step_eval (its child) is NOT touched and finishes on its own. Logged in results/KILL_LOG.txt.
set -u; P=$1; K=/opt/flag_eval/results/KILL_LOG.txt
c=$(ps -o args= -p $P 2>/dev/null)
echo "before: $P = $c"; ps -o pid,ppid,etime,args --ppid $P | cut -c1-140
case "$c" in "bash mmlupro_chain.sh"*) ;; *) echo "PID $P is not mmlupro_chain.sh -> nothing done"; exit 1;; esac
kill $P; sleep 1
echo "$(date -u +%FT%TZ) kill $P ($c): replaced by mmlupro_chain_v2.sh to run mcq_gen_diag before the Saga MMLU-Pro stage; child run_step_eval left running" >> $K
ps -p $P >/dev/null && echo "still alive" || echo "stopped $P"; ps -o pid,ppid,args -p $(pgrep -d, -f "run_step_eval.sh 7000 mmlupro5" | head -c 200) 2>/dev/null | head -3
