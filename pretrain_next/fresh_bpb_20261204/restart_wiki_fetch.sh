#!/bin/bash
# restart_wiki_fetch.sh (eval pod; 2026-12-04 04:40 Dubai): stop MY wiki fetch (exact PID, listed first, logged) that was being throttled
# (86 x HTTP 429 in 10 min) and restart it at 1 request / 3 s with retry-on-429.
P=3971243; D=/opt/flag_eval/fresh_src
ps -o pid=,args= -p $P | grep -q "fetch_fresh.py raw_v1 150 en,zh" && { kill $P; echo "$(date -u +%FT%TZ) KILL $P own fetch_fresh.py wiki (throttled), restart slower" >> $D/kills.log; }
sleep 2; cd $D && setsid nohup nice -n 19 python3 fetch_fresh.py raw_v1 150 en,zh > fetch_wiki.log 2>&1 < /dev/null &
sleep 1; ps -eo pid,args | grep "fetch_fresh.py raw_v1" | grep -v grep | cut -c1-80
