#!/bin/bash
# speedup agent 2026-12-01: graceful nf4 -> nf5. touch nf4_stop, wait for the nf4 loop process to exit (its running filter instances keep
# going and finish), remove nf4_stop (state as before), start nf5. Logged to logs/speedup_switch.log.
cd /opt/fd1t; L=logs/speedup_switch.log; P=$(pgrep -f "bash code/newpod_filter_loop4.sh" | tr "\n" " ")
echo "$(date -u +%T) nf4 loop pids [$P]; stop requested" >> $L; touch logs/nf4_stop
for i in $(seq 1 360); do pgrep -f "bash code/newpod_filter_loop4.sh" > /dev/null || break; sleep 10; done
pgrep -f "bash code/newpod_filter_loop4.sh" > /dev/null && { echo "$(date -u +%T) nf4 still alive after 1 h; nf5 NOT started" >> $L; exit 1; }
rm -f logs/nf4_stop
setsid nohup bash code/speedup/newpod_filter_loop5.sh > /dev/null 2>&1 < /dev/null &
sleep 2; echo "$(date -u +%T) nf5 started pid $(pgrep -f "bash code/speedup/newpod_filter_loop5.sh" | tr "\n" " ") CORES=128-167 MAXI=24 FIRST=en_web" >> $L
