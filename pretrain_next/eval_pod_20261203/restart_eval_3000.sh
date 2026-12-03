#!/bin/bash
# restart_eval_3000.sh. The step-3000 eval started at 15:26Z with the OLD
# run_step_eval.sh (30 s polling, no GPU hold), a minute before v5 was swapped in; it is still waiting for a GPU (all 4 taken by the
# other project) and has run nothing. Stop ONLY our own run_step_eval.sh 3000 processes (exact PIDs, listed first, logged), then relaunch
# step 3000 with v5 exactly as the watcher does. Nothing of the other project is touched.
D=/opt/flag_eval; KL=$D/kills.log
mapfile -t P < <(ps -eo pid=,args= | awk -v me=$$ '$1 != me && $2 == "bash" && $3 == "/opt/flag_eval/run_step_eval.sh" && $4 == "3000" && NF == 4 {print $1}')
echo "found ${#P[@]} pids: ${P[*]}"
ps -o pid,ppid,etime,args -p "$(IFS=,; echo "${P[*]}")" 2>/dev/null
ls $D/gpu_lock/; nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' '; echo
for p in "${P[@]}"; do
  if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -x "$p")" ]; then echo "SKIP $p (on a GPU?)"; continue; fi
  kill $p 2>/dev/null && echo "$(date -u +%FT%TZ) KILL $p bash run_step_eval.sh 3000 (old v4, waiting for a GPU, ran nothing; restart with v5)" >> $KL
done
sleep 2
left=$(ps -eo pid=,args= | awk '$2 == "bash" && $3 == "/opt/flag_eval/run_step_eval.sh" && $4 == "3000"' | wc -l); echo "left after kill: $left"
[ "$left" = 0 ] || { echo "NOT RELAUNCHING - old processes still alive"; exit 1; }
rmdir $D/gpu_lock/* 2>/dev/null; ls $D/gpu_lock/
setsid nohup bash $D/run_step_eval.sh 3000 > /dev/null 2>&1 < /dev/null &
echo "relaunched v5 pid $!"; sleep 8; tail -3 $D/results/step_0003000/progress.log
