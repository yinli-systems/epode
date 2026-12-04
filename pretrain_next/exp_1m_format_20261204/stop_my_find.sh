#!/bin/bash
# stop_my_find.sh (experiment pod; 2026-12-04 22:57 Dubai): stops MY OWN leftover "find / -name kf12_model.py" (and its bash/head) that an
# earlier ssh command left running after its client-side timeout. It could walk /workspace (geesefs) -> must not keep running. Exact PIDs,
# cmdline checked; logged in /opt/exp/KILL_LOG.txt.
set -u; K=/opt/exp/KILL_LOG.txt
c=$(ps -o args= -p $1 2>/dev/null); echo "PID $1: $c"
case "$c" in "find / -name kf12_model.py"*) ;; *) echo "not my find -> nothing done"; exit 1;; esac
kill $1 $2 $3 2>/dev/null; sleep 1; ps -p $1,$2,$3 -o pid,args 2>/dev/null | tail -n +2
echo "$(date -u +%FT%TZ) kill $1 (my leftover 'find / -name kf12_model.py', could touch /workspace) + $2 $3 (its bash/head)" >> $K; echo stopped
