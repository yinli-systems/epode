#!/bin/bash
# 2026-12-02 14:20Z: give en_ref its own packing lane. Lane B cycles zh -> code -> math -> en_ref -> chat -> synth; the new English
# education shards (FinePDFs-Edu >=3.5 -> sci, StackExchange -> se, FineWeb-Edu score 5 -> fwedu5) would wait behind full zh/code/math
# rounds. After lane B's current en_ref round ends (the en_ref Bloom watcher then swaps to tmpfs): stop lane B's parent loop by exact PID
# (its running group subshell finishes normally), restart lane B without en_ref, and start lane C = en_ref only. Per-group flocks keep
# every group strictly serial, so the overlap with the old subshell is safe.
cd /opt/fd1t; L=logs/speedup_switch.log; K=/opt/pretrain_next/dense1b_20261202/KILL_LOG.txt; P=2199199
until grep -q "\[en_ref\] swapped" logs/bloom_shm.log; do sleep 30; done
case "$(tr '\0' ' ' < /proc/$P/cmdline 2>/dev/null)" in
  *"reels_loop9.sh B zh code math en_ref chat synth"*) kill $P; echo "$(date -u +%T) laneC: stopped lane B parent PID $P" >> $L
     echo "$(date -u +%FT%TZ) killed $P (reels_loop9 lane B parent) - restart without en_ref; en_ref gets lane C" >> $K ;;
  *) echo "$(date -u +%T) laneC: PID $P is not lane B; abort" >> $L; exit 1 ;;
esac
setsid nohup bash code/speedup/reels_loop9.sh B "zh code math chat synth" > /dev/null 2>&1 < /dev/null &
echo "$(date -u +%T) laneC: lane B restarted without en_ref pid $!" >> $L
RP=16 setsid nohup bash code/speedup/reels_loop9.sh C "en_ref" > /dev/null 2>&1 < /dev/null &
echo "$(date -u +%T) laneC: lane C (en_ref, RP 16) started pid $!" >> $L
