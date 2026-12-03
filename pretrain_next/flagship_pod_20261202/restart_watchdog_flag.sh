#!/bin/bash
# restart_watchdog_flag.sh (2026-12-02 22:25Z): restart only the watchdog after the dead-expert rule change; exact PID, listed first, logged
cd /opt/flag_setup
P=$(pgrep -f '^/usr/bin/python3 /opt/flag_setup/watchdog_flag.py|python3 /opt/flag_setup/watchdog_flag.py$' | head -5)
ps -o pid,etime,args -p ${P:-0} 2>/dev/null | cut -c1-120
N=$(echo "$P" | grep -c .)
if [ "$N" = 1 ] && ps -o args= -p "$P" | grep -q 'watchdog_flag.py'; then
  echo "$(date -u +%FT%TZ) kill $P watchdog_flag.py (12-03: whitelist the reels_s1 backup copies to /workspace)" >> /opt/flag_setup/KILL_LOG.txt
  kill "$P"; sleep 2
else echo "watchdog PIDs not exactly one: '$P' -> not killing"; fi
setsid nohup python3 /opt/flag_setup/watchdog_flag.py > /opt/flag_setup/watchdog.out 2>&1 < /dev/null &
sleep 3; pgrep -af watchdog_flag.py | grep -v pgrep | cut -c1-100; tail -2 /opt/flag_setup/watchdog.log | cut -c1-160
