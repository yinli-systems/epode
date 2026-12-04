#!/bin/bash
# switch_fastq.sh EV QR QK: stops the three WAITING scripts
# (eval_fast.sh main, exp_queue_r.sh, exp_queue_k2.sh; exact PIDs, cmdlines checked; none has started any job) and starts exp_queue_fast.sh.
set -u; K=/opt/exp/KILL_LOG.txt
chk(){ local p=$1 pat=$2 c; c=$(ps -o args= -p $p 2>/dev/null); echo "PID $p: ${c:0:90}"; case "$c" in *"$pat"*) return 0;; *) echo "PID $p does not match '$pat' -> nothing done"; exit 1;; esac; }
chk $1 "eval_fast.sh armC"; chk $2 "exp_queue_r.sh"; chk $3 "exp_queue_k2.sh"
kill $1 $2 $3; sleep 1
echo "$(date -u +%FT%TZ) kill $1 $2 $3 (waiting eval_fast main / queue_r / queue_k2): replaced by exp_queue_fast.sh" >> $K
cd /opt/exp && (setsid nohup bash exp_queue_fast.sh > queue_fast.out 2>&1 < /dev/null &)
sleep 2; ps -eo pid,args | grep -E "[e]xp_queue|[e]val_fast|[r]un_exp_arm" | cut -c1-100
