#!/bin/bash
cd /opt/keyframe-v12-20261106
ps -eo args | grep -q "[a]vg8_watch4.sh $1" && { echo "already running"; exit 0; }
setsid nohup bash runs17/avg8_watch4.sh $1 1000 15500 5000 10800 >> runs17/avg8/watch4_$1.log 2>&1 < /dev/null &
sleep 2; ps -eo pid,args | grep "[a]vg8_watch4" | cut -c1-80
