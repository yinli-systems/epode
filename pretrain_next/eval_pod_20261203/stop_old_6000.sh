#!/bin/bash
# stop_old_6000.sh (eval pod; 2026-12-04 14:00 Dubai): restart_6000_on_gpu2.sh did not find the old waiting step-6000 run (its root's
# parent is not PID 1), so it still waits next to the new run on GPU 2. Stop ONLY the old tree: root 4122561 and its descendants, each
# checked to be our "run_step_eval.sh 6000" (or its sleep) and older than 10 min (the new run is < 2 min old); listed and logged.
L=/opt/flag_eval/results/kills.log; root=4122561; pids="$root"; frontier="$root"
while [ -n "$frontier" ]; do nxt=""; for p in $frontier; do c=$(ps -o pid= --ppid $p | tr -d ' '); nxt="$nxt $c"; done; frontier=$(echo $nxt); pids="$pids $frontier"; done
for p in $pids; do a=$(ps -o args= -p $p 2>/dev/null); e=$(ps -o etimes= -p $p 2>/dev/null | tr -d ' ')
  case "$a" in *"run_step_eval.sh 6000"*|"sleep "*)
    if [ "${e:-0}" -gt 600 ] || [ "$a" != "${a#sleep}" ]; then kill $p 2>/dev/null && echo "$(date -u +%FT%TZ) KILL $p old waiting step-6000 eval [$a] age ${e}s (duplicate of the GPU-2 run)" >> $L; echo "killed $p [$a] ${e}s"
    else echo "SKIP young $p [$a] ${e}s"; fi;;
  "") ;; *) echo "SKIP $p [$a]";; esac; done
sleep 2; ps -eo pid,etimes,args | grep "[r]un_step_eval.sh 6000" | cut -c1-80
