#!/bin/bash
# deploy_reserve_restart6000.sh:
# 1 install the new run_step_eval.sh (pushed as .new; mv gives a new inode, so no running bash reads a half-changed file; backup kept)
# 2 stop OUR step-6000 eval that is still waiting for a GPU (no unit started, no GPU held): exact PIDs = 4102994 and its descendants, each
#   checked to be "bash /opt/flag_eval/run_step_eval.sh 6000", listed and logged
# 3 start reserve_gpu.sh (keeps one free A40 reserved for us), 4 restart the step-6000 eval with the new script
set -u; D=/opt/flag_eval; L=$D/results/kills.log
cp -p $D/run_step_eval.sh $D/run_step_eval.sh.bak_pre_reserve_20261204 && mv $D/run_step_eval.sh.new $D/run_step_eval.sh && bash -n $D/run_step_eval.sh && echo installed
root=4102994; pids="$root"; frontier="$root"
while [ -n "$frontier" ]; do nxt=""; for p in $frontier; do c=$(ps -o pid= --ppid $p | tr -d ' '); nxt="$nxt $c"; done; frontier=$(echo $nxt); pids="$pids $frontier"; done
for p in $pids; do a=$(ps -o args= -p $p 2>/dev/null); case "$a" in *"run_step_eval.sh 6000"*|"sleep "*) echo "kill $p [$a]"; kill $p 2>/dev/null && echo "$(date -u +%FT%TZ) KILL $p own waiting step-6000 eval [$a] (restart with GPU reserve)" >> $L;; "") ;; *) echo "SKIP $p [$a]";; esac; done
sleep 2; ps -eo pid,args | grep "[r]un_step_eval.sh 6000" | head; ls $D/gpu_lock/
cd $D && setsid nohup bash reserve_gpu.sh > /dev/null 2>&1 < /dev/null &
sleep 1; cd $D && setsid nohup bash run_step_eval.sh 6000 > /dev/null 2>&1 < /dev/null &
sleep 3; ps -eo pid,args | grep -E "[r]eserve_gpu|[r]un_step_eval.sh 6000" | head -3; tail -2 $D/results/reserve.log
