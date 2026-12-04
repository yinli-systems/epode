#!/bin/bash
# switch_to_fast_eval.sh QC QK. Stops the
# two waiting queue scripts (exact PIDs, cmdlines checked; arm C's trainer, their child, keeps running) and starts eval_fast.sh (waits for
# ARM_DONE armC) and the new exp_queue_k.sh (K arms with eval_fast.sh). Logged in /opt/exp/KILL_LOG.txt.
set -u; K=/opt/exp/KILL_LOG.txt
chk(){ local p=$1 pat=$2 c; c=$(ps -o args= -p $p 2>/dev/null); echo "PID $p: ${c:0:100}"; case "$c" in *"$pat"*) return 0;; *) echo "PID $p does not match '$pat' -> nothing done"; exit 1;; esac; }
chk $1 "exp_queue_c.sh"; chk $2 "exp_queue_k.sh"
kill $1 $2; sleep 1
echo "$(date -u +%FT%TZ) kill $1 (exp_queue_c.sh, waiting on armC; trainer left running) + $2 (exp_queue_k.sh, waiting): replaced by eval_fast.sh + new exp_queue_k.sh" >> $K
cd /opt/exp && (TAG=main NW=4 setsid nohup bash eval_fast.sh armC "armC:full armA:full base7000:base" > eval_fast_main.out 2>&1 < /dev/null &)
cd /opt/exp && (setsid nohup bash exp_queue_k.sh > queue_k.out 2>&1 < /dev/null &)
sleep 2; ps -eo pid,args | grep -E "[e]val_fast|[e]xp_queue|[e]xp_entry" | cut -c1-110
