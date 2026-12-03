#!/bin/bash
# list_old2000.sh (EVAL pod; 2026-12-03 09:50Z): list OUR processes of the slow v3 step-2000 eval (run_step_eval.sh 2000 shells and
# flag_eval.py writing to results/step_0002000/) -> /opt/flag_eval/old2000.pids. Lists only; never matches /opt/rrl or the speed tests.
ps -eo pid=,args= | awk '($0 ~ /\/opt\/flag_eval\/run_step_eval\.sh 2000/ || $0 ~ /flag_eval\.py .*\/results\/step_0002000\//) && $0 !~ /awk|rrl|speedtest/ {print $1}' > /opt/flag_eval/old2000.pids
for p in $(cat /opt/flag_eval/old2000.pids); do ps -o pid=,etime=,args= -p $p | cut -c1-170; done
