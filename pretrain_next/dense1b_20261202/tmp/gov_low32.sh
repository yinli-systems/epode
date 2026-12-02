#!/bin/bash
# 2026-12-02: the 1B proxy run makes GPUs "busy", so cpu_governor (GOV_LOW_MAX=4) squeezed every
# filter/decon/sig onto 4 CPUs and nf5 got 0 English slots since ~05:00 while the pod used only ~21-28 of 54 cores. The 1B trainer needs
# ~2 cores, so restart the governor with GOV_LOW_MAX=32 (budget unchanged: 46 cores while a GPU is busy).
# RESTORE GOV_LOW_MAX=4 BEFORE THE FLAGSHIP LAUNCH (bash code/speedup/gov_restore_low4.sh).
cd /opt/fd1t; L=logs/speedup_switch.log; P=824602
cmd=$(tr "\0" " " < /proc/$P/cmdline); echo "$(date -u +%T) gov_low32: stopping governor PID $P [$cmd]" >> $L
echo "$(date -u +%FT%TZ) cpu_governor PID $P [$cmd] stopped by exact PID (restart with GOV_LOW_MAX=32 for the 1B run)" >> /opt/pretrain_next/dense1b_20261202/KILL_LOG.txt
case "$cmd" in *speedup/cpu_governor.py*) kill $P ;; *) echo "PID $P is not the governor; abort" >> $L; exit 1 ;; esac
for i in $(seq 1 30); do kill -0 $P 2>/dev/null || break; sleep 1; done
source code/env.sh
GOV_START_K=44 GOV_LOW_MAX=32 setsid nohup nice -n -5 $PY code/speedup/cpu_governor.py > /dev/null 2>&1 < /dev/null &
sleep 2; echo "$(date -u +%T) gov_low32: governor restarted pid $(pgrep -f speedup/cpu_governor.py | tr '\n' ' ') GOV_LOW_MAX=32" >> $L
tail -2 $L
