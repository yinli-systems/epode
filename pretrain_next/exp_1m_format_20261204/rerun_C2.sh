#!/bin/bash
# rerun_C2.sh (experiment pod; 2026-12-04 23:00 Dubai): exp_queue_c.sh's first try found /opt/exp/runs/armC left by the contract failure
# (only a symlink to the step-7000 ckpt + quack_counts) and run_exp_arm.sh refused to reuse it; the queue then restarted the evals. This stops
# those evals again (exact PIDs, cmdlines checked), renames the old armC dir (nothing deleted) and starts exp_queue_c.sh again.
set -u; K=/opt/exp/KILL_LOG.txt
chk(){ local p=$1 pat=$2 c; c=$(ps -o args= -p $p 2>/dev/null); echo "PID $p: ${c:0:140}"; case "$c" in *"$pat"*) return 0;; *) echo "PID $p does not match '$pat' -> nothing done"; exit 1;; esac; }
chk $1 "eval_arms_v2.sh"; chk $2 "eval_arms_gen.sh"; [ "$3" = none ] || chk $3 "python"
kill $1 $2; sleep 1; [ "$3" = none ] || { kill $3; for i in $(seq 1 30); do kill -0 $3 2>/dev/null || break; sleep 1; done; }
echo "$(date -u +%FT%TZ) kill $1 $2 $3 (evals restarted by exp_queue_c.sh after its armC start was refused: OUT dir exists); rerun C" >> $K
mv /opt/exp/runs/armC /opt/exp/runs/armC_fail1_contract_dir && echo "$(date -u +%FT%TZ) renamed runs/armC -> runs/armC_fail1_contract_dir (symlink + quack_counts only)" >> $K
mv /opt/exp/eval.log /opt/exp/eval_partial2_before_C.log 2>/dev/null
cd /opt/exp && (setsid nohup bash exp_queue_c.sh > queue_c.out 2>&1 < /dev/null &)
sleep 90; tail -8 /opt/exp/runs/armC.log | cut -c1-240; nvidia-smi --query-gpu=memory.used --format=csv,noheader
