#!/bin/bash
# Restore the launch-first governor (GOV_LOW_MAX=4) before the flagship launch. Stops the running governor by its exact PID.
cd /opt/fd1t; L=logs/speedup_switch.log; P=$(pgrep -f "code/speedup/cpu_governor.py" | head -1)
[ -n "$P" ] && { echo "$(date -u +%T) gov_restore_low4: stopping governor PID $P" >> $L; kill $P; for i in $(seq 1 30); do kill -0 $P 2>/dev/null || break; sleep 1; done; }
source code/env.sh
GOV_START_K=44 GOV_LOW_MAX=4 setsid nohup nice -n -5 $PY code/speedup/cpu_governor.py > /dev/null 2>&1 < /dev/null &
sleep 2; echo "$(date -u +%T) gov_restore_low4: governor pid $(pgrep -f speedup/cpu_governor.py | tr '\n' ' ') GOV_LOW_MAX=4" >> $L; tail -1 $L
