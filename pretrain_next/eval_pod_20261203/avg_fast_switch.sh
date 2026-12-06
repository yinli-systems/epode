#!/bin/bash
# avg_fast_switch.sh: the running b300_step_eval.sh 9912000 waits 20 s per job even for
# finished units (48 jobs, only 10 units + 3 probes missing; GPU idle). Stop avg_first_20261206.sh and its b300_step_eval.sh (plus any
# flag_eval child it started) by exact PID, then run b300_fill_missing.sh 9912000 with NPAR=6. Logged.
cd /opt/flag_eval; L=results/avg_and_bases.log; K=/opt/peer_eval/KILL_LOG.txt
kids(){ for c in $(cat /proc/$1/task/*/children 2>/dev/null); do echo $c; kids $c; done; }
for p in $(ps -eo pid,args | awk '/bash \/opt\/flag_eval\/avg_first_20261206.sh/ && !/awk/ {print $1}'); do
  for q in $(kids $p | sort -rn) $p; do c=$(tr "\0" " " < /proc/$q/cmdline 2>/dev/null); [ -n "$c" ] || continue
    kill $q 2>/dev/null && echo "$(date -u +%FT%TZ) kill $q (slow avg re-run, replaced by b300_fill_missing.sh): $(echo $c | cut -c1-100)" >> $K; done; done
sleep 5; echo "$(date -u +%T) AVG_FILL start (only missing units/probes, NPAR=6)" >> $L
NPAR=6 bash b300_fill_missing.sh 9912000 >> $L 2>&1; echo "$(date -u +%T) AVG_FILL_DONE" >> $L
