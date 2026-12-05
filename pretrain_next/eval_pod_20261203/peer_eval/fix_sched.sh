#!/bin/bash
# fix_sched.sh (peer-eval pod; 2026-12-05 15:18Z): correct the 15:16:45Z restart. PID 856002 was MiniCPM-MoE's model subshell (its
# scheduler had already been replaced), not the scheduler; the real old scheduler 859061 kept running next to the new one (1089361).
# 1) stop 859061 (exact PID, cmdline + parent checked); 2) watch MiniCPM-MoE's orphaned run_one.sh (856004) and, when it exits, write the
# end line the killed subshell would have written and remove its run_share marker.
L=/opt/peer_eval/KILL_LOG.txt; Q=/opt/peer_eval/logs/run_all.log
echo "$(date -u +%FT%TZ) CORRECTION: PID 856002 killed at 15:16:45Z was MiniCPM-MoE's model subshell, not the scheduler; its run_one.sh 856004 keeps running" >> $L
c=$(tr '\0' ' ' < /proc/859061/cmdline 2>/dev/null); pc=$(tr '\0' ' ' < /proc/$(ps -o ppid= -p 859061 | tr -d ' ')/cmdline 2>/dev/null)
if [ "$c" = "bash run_all_fast.sh " ] && [ "${pc#bash staging_1315/restart_sched.sh}" != "$pc" ]; then
  kill 859061 && echo "$(date -u +%FT%TZ) killed old scheduler PID 859061 (bash run_all_fast.sh, parent: $pc); new scheduler 1089361 (budget 62) stays" >> $L
else echo "859061 not the old scheduler: '$c' parent '$pc'"; fi
( while kill -0 856004 2>/dev/null; do sleep 15; done
  m=openbmb__MiniCPM-MoE-8x2B; R=/opt/peer_eval/results/$m
  echo "$(date -u +%T) end $m rc=? groups $(ls $R/*.json 2>/dev/null | grep -v bpb.json | wc -l)/23 bpb $([ -s $R/bpb.json ] && echo yes || echo no) (orphan run, end line written by fix_sched.sh)" >> $Q
  rm -f /opt/peer_eval/run_share/$m ) > /dev/null 2>&1 &
echo started watcher
