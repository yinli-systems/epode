#!/bin/bash
# stop_pid.sh PID PATTERN REASON (experiment pod; 2026-12-04): kills ONE of our own processes by exact PID after checking that its command
# line contains PATTERN; logged to /opt/exp/KILL_LOG.txt.
set -u; P=$1; PAT=$2; WHY=$3; LOG=/opt/exp/KILL_LOG.txt
cmd=$(tr '\0' ' ' < /proc/$P/cmdline 2>/dev/null)
case "$cmd" in *"$PAT"*) kill $P && echo "$(date -u +%FT%TZ) killed $P ($cmd): $WHY" | cut -c1-400 >> $LOG && echo "KILLED $P";; *) echo "NOT KILLED $P: '$cmd'"; exit 1;; esac
