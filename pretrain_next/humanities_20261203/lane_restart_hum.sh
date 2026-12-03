#!/bin/bash
# lane_restart_hum.sh (FLAGSHIP pod; 2026-12-03 01:30Z): the data lane reads its domain map once at start; to add the humanities domains
# (hum_en / hum_ref / zh_hum) stop it gracefully (stop file: it exits before its next build; running filters are separate processes and keep
# going), install the new script, add the new domains to logs/next_chunk_index.txt (start at 0), relaunch. Log: logs/flag_data_lane.log
cd /opt/fd1t; S=/opt/flag_setup
touch logs/flag_data_lane.stop; echo "$(date -u +%T) graceful stop requested (adding humanities domains)" >> logs/flag_data_lane.log
while pgrep -f '^bash /opt/flag_setup/flag_data_lane.sh$' > /dev/null; do sleep 20; done
cp -p $S/flag_data_lane.sh $S/flag_data_lane.sh.bak_pre_hum_20261203; cp $S/flag_data_lane.sh.new $S/flag_data_lane.sh
for d in hum_en hum_ref zh_hum; do grep -q "^$d " logs/next_chunk_index.txt || echo "$d 0" >> logs/next_chunk_index.txt; done
rm -f logs/flag_data_lane.stop
setsid nohup bash $S/flag_data_lane.sh >> logs/flag_data_lane.out 2>&1 < /dev/null &
echo "$(date -u +%T) lane relaunched with humanities domains (pid $!)" >> logs/flag_data_lane.log
