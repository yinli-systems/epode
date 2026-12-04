#!/bin/bash
# stop_armB_start_C.sh (experiment pod; 2026-12-04 22:45 Dubai, after B (1M, same LR) was worse than A on the same rows
# by +0.005 -> +0.037 and growing). Stops ONLY arm B's trainer (exact PID, cmdline checked first) so exp_queue_v2.sh moves on to arm C at once;
# restarts the two waiting eval scripts (exact PIDs, they are only sleeping in their wait loops) with ARMS="base7000 armA armC" because arm B
# leaves no checkpoint. Everything logged in /opt/exp/KILL_LOG.txt.
set -u; K=/opt/exp/KILL_LOG.txt; TP=$1; EV=$2; EG=$3
chk(){ local p=$1 pat=$2 c; c=$(ps -o args= -p $p 2>/dev/null); echo "PID $p: ${c:0:160}"; case "$c" in *"$pat"*) return 0;; *) echo "PID $p does not match '$pat' -> nothing done"; exit 1;; esac; }
chk $TP "--out /opt/exp/runs/armB"; chk $EV "eval_arms_v2.sh"; chk $EG "eval_arms_gen.sh"
kill $TP; for i in $(seq 1 60); do kill -0 $TP 2>/dev/null || break; sleep 1; done
kill -0 $TP 2>/dev/null && { kill -9 $TP; sleep 2; echo "trainer needed SIGKILL"; }
echo "$(date -u +%FT%TZ) kill $TP (armB trainer, 1M same LR): stop B early, B-A loss +0.037 and growing at A-step 7040; queue goes on to armC" >> $K
kill $EV $EG; sleep 1
echo "$(date -u +%FT%TZ) kill $EV (eval_arms_v2.sh, waiting) + $EG (eval_arms_gen.sh, waiting): restarted with ARMS='base7000 armA armC' (armB has no checkpoint)" >> $K
cd /opt/exp && (ARMS="base7000 armA armC" setsid nohup bash eval_arms_v2.sh >> eval_v2.out 2>&1 < /dev/null &) && (ARMS="base7000 armA armC" setsid nohup bash eval_arms_gen.sh >> eval_gen.out 2>&1 < /dev/null &)
sleep 20; ps -eo pid,etime,args | grep -E "[e]xp_queue|[r]un_exp_arm|[e]val_arms|[t]rain_1gpu" | cut -c1-150; tail -3 /opt/exp/queue.log | cut -c1-200
