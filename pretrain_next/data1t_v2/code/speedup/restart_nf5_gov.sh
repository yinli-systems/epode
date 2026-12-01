#!/bin/bash
# speedup agent 2026-12-01 14:25 (main: GPU jobs starving): start cpu_governor.py, then graceful restart nf5 -> v5b (reads logs/nf5_maxi).
cd /opt/fd1t; L=logs/speedup_switch.log; source code/env.sh
echo 16 > logs/nf5_maxi
setsid nohup nice -n -5 $PY code/speedup/cpu_governor.py > /dev/null 2>&1 < /dev/null &
echo "$(date -u +%T) cpu_governor started pid $(pgrep -f speedup/cpu_governor.py | tr '\n' ' ')" >> $L
touch logs/nf5_stop
for i in $(seq 1 120); do pgrep -f "bash code/speedup/newpod_filter_loop5.sh" > /dev/null || break; sleep 5; done
pgrep -f "bash code/speedup/newpod_filter_loop5.sh" > /dev/null && { echo "$(date -u +%T) nf5 still alive; v5b NOT started" >> $L; exit 1; }
rm -f logs/nf5_stop
setsid nohup bash code/speedup/newpod_filter_loop5.sh > /dev/null 2>&1 < /dev/null &
sleep 2; echo "$(date -u +%T) nf5 v5b started pid $(pgrep -f "bash code/speedup/newpod_filter_loop5.sh" | tr '\n' ' ') (MAXI from logs/nf5_maxi)" >> $L
