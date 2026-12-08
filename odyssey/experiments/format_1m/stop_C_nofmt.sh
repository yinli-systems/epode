#!/bin/bash
# stop_C_nofmt.sh QUEUE TRAINER (experiment pod; 2026-12-04 23:05 Dubai): arm C (exp_entry v2) trains, but its loss at 7001/7002 equals arm A
# to all digits -> no format row was substituted (the wrapped MixedReels.next is not what the trainer calls). Stop the queue script first (so
# it does not start the evals), then the trainer. Exact PIDs, cmdlines checked; logged in /opt/exp/KILL_LOG.txt.
set -u; K=/opt/exp/KILL_LOG.txt
chk(){ local p=$1 pat=$2 c; c=$(ps -o args= -p $p 2>/dev/null); echo "PID $p: ${c:0:140}"; case "$c" in *"$pat"*) return 0;; *) echo "PID $p does not match '$pat' -> nothing done"; exit 1;; esac; }
chk $1 "exp_queue_c.sh"; chk $2 "exp_entry.py --out /opt/exp/runs/armC"
kill $1; sleep 1; kill $2; for i in $(seq 1 60); do kill -0 $2 2>/dev/null || break; sleep 1; done
kill -0 $2 2>/dev/null && { kill -9 $2; sleep 2; }
echo "$(date -u +%FT%TZ) kill $1 (exp_queue_c.sh) + $2 (armC trainer): loss == armA at 7001/7002, format rows not substituted; fix exp_entry hook" >> $K
mv /opt/exp/runs/armC /opt/exp/runs/armC_fail2_nofmt_dir; mv /opt/exp/runs/armC.log /opt/exp/runs/armC_fail2_nofmt.log
echo "$(date -u +%FT%TZ) renamed runs/armC(.log) -> armC_fail2_nofmt*(nothing deleted)" >> $K
ps -eo pid,args | grep -E "[t]rain_1gpu|[e]xp_entry|[e]xp_queue|[e]val_arms" | cut -c1-100; nvidia-smi --query-gpu=memory.used --format=csv,noheader
