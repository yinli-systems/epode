#!/bin/bash
# Keeps my own baseline loop (base7b_vllm.sh main pid 141442) paused until the soup eval AND the weight-edit screen are
# done (or 4 h at most), so those get the GPU first; replaces prio.sh. Other sessions' jobs are never signalled.
P=141442; D=/opt/t18/soup2728; t0=$(date +%s)
ps -o args= -p $P | grep -q base7b_vllm.sh || { echo "$(date -u +%T) pid $P is not base7b_vllm.sh"; exit 1; }
kill -STOP $P; echo "$(date -u +%T) paused $P (prio2)"
until { [ -e $D/res_avg_27500/DONE ] || ! pgrep -f soup2728.sh > /dev/null; } && ! pgrep -f soup2728/screen.sh > /dev/null; do
  [ $(( $(date +%s) - t0 )) -gt 14400 ] && break; sleep 60; done
kill -CONT $P; echo "$(date -u +%T) resumed $P (prio2)"
