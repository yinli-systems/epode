#!/bin/bash
# 2026-12-02: lane B must also build the new en_ref domain fwedu5. reels_loop9.sh = reels_loop8.sh with
# fwedu5 added to DOMS[en_ref]. Stop lane B's parent loop by exact PID (its running group subshell finishes normally), then start loop9 lane B
# with the same arguments (WAIT pid dropped - that pid has long exited).
cd /opt/fd1t; L=logs/speedup_switch.log; P=1051856; S=2163073
sed 's/\[en_ref\]="wiki sci ref_long se bench_train"/[en_ref]="wiki sci ref_long se bench_train fwedu5"/' code/speedup/reels_loop8.sh > code/speedup/reels_loop9.sh
grep -q 'bench_train fwedu5' code/speedup/reels_loop9.sh || { echo "$(date -u +%T) laneB_v9: sed failed" >> $L; exit 1; }
case "$(tr '\0' ' ' < /proc/$P/cmdline)" in *"reels_loop8.sh B "*) kill $P; echo "$(date -u +%T) laneB_v9: stopped lane B parent PID $P" >> $L
  echo "$(date -u +%FT%TZ) reels_loop8 lane B parent PID $P stopped (restart as reels_loop9 with fwedu5)" >> /opt/pretrain_next/dense1b_20261202/KILL_LOG.txt ;;
  *) echo "$(date -u +%T) laneB_v9: PID $P is not lane B; abort" >> $L; exit 1 ;; esac
while kill -0 $S 2>/dev/null; do sleep 20; done
setsid nohup bash code/speedup/reels_loop9.sh B "zh code math en_ref chat synth" > /dev/null 2>&1 < /dev/null &
sleep 2; echo "$(date -u +%T) laneB_v9: lane B restarted as reels_loop9 pid $!" >> $L
