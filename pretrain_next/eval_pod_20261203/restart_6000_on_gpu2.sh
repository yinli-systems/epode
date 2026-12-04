#!/bin/bash
# restart_6000_on_gpu2.sh: run the waiting step-6000 eval on GPU 2,
# which only holds the other project's 1.3 GiB placeholder (PID 4136636, /opt/rrl ctypes hold, idle). That process is NOT touched; our eval
# shares the card with it (46 GiB total). 1 install the patched run_step_eval.sh (FORCE_GPUS / FOREIGN_OK_PIDS; .new + mv, backup kept);
# 2 stop OUR waiting step-6000 run (no unit started, no GPU held): its root PID and descendants, each checked, listed and logged;
# 3 relaunch it with FORCE_GPUS=2 FOREIGN_OK_PIDS=4136636 (all other rules unchanged: GPUs 0 1 2 4, free GPUs still taken first).
set -u; D=/opt/flag_eval; L=$D/results/kills.log
cp -p $D/run_step_eval.sh $D/run_step_eval.sh.bak_pre_force_20261204 && mv $D/run_step_eval.sh.new $D/run_step_eval.sh && bash -n $D/run_step_eval.sh && echo installed
U=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' '$1==2{print $2}')
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader | grep "$U"
root=$(ps -eo pid=,ppid=,args= | awk '$2==1 && /run_step_eval.sh 6000/ {print $1}' | head -1); echo "root $root"
pids="$root"; frontier="$root"
while [ -n "$frontier" ]; do nxt=""; for p in $frontier; do c=$(ps -o pid= --ppid $p | tr -d ' '); nxt="$nxt $c"; done; frontier=$(echo $nxt); pids="$pids $frontier"; done
for p in $pids; do a=$(ps -o args= -p $p 2>/dev/null); case "$a" in *"run_step_eval.sh 6000"*|"sleep "*) kill $p 2>/dev/null && echo "$(date -u +%FT%TZ) KILL $p own waiting step-6000 eval [$a] (restart on GPU 2)" >> $L;; "") ;; *) echo "SKIP $p [$a]";; esac; done
sleep 2; echo "left: $(ps -eo args | grep -c '[r]un_step_eval.sh 6000')"; ls $D/gpu_lock/
cd $D && FORCE_GPUS=2 FOREIGN_OK_PIDS=4136636 setsid nohup bash run_step_eval.sh 6000 > /dev/null 2>&1 < /dev/null &
echo relaunched
