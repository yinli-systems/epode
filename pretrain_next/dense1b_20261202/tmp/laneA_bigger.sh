#!/bin/bash
# English packing is now the bottleneck (filtering ~20B/h, packing ~6.5B/h: each 140-shard nemohq chunk = ~75 min build with 12 procs
# + ~35 min en_web dedup_group). After nemohq_c010 is done: stop lane A's parent loop by exact PID (its running subshell finishes the
# current round normally), then restart lane A with CAPS nemohq=300 (half as many dedup rounds per token) and RP=20 (cores 214-235 = 22 CPUs).
cd /opt/fd1t; L=logs/speedup_switch.log; P=1051855; S=1951194
until grep -q "done nemohq_c010" logs/reels_loop8_A.log; do sleep 30; done
case "$(tr '\0' ' ' < /proc/$P/cmdline)" in *"reels_loop8.sh A en_web"*) kill $P; echo "$(date -u +%T) laneA_bigger: stopped lane A parent PID $P after nemohq_c010" >> $L ;; *) echo "$(date -u +%T) laneA_bigger: PID $P is not lane A; abort" >> $L; exit 1 ;; esac
echo "$(date -u +%FT%TZ) reels_loop8 lane A parent PID $P stopped (restart with CAPS nemohq=300 RP=20)" >> /opt/pretrain_next/dense1b_20261202/KILL_LOG.txt
while kill -0 $S 2>/dev/null; do sleep 20; done          # let the current round (dclm/fwedu4/... builds) finish
echo "$(date -u +%T) laneA_bigger: old round subshell $S finished" >> $L
CAPS="nemohq=300 fwedu4=250 dclm=3000" RP=20 setsid nohup bash code/speedup/reels_loop8.sh A en_web > /dev/null 2>&1 < /dev/null &
sleep 2; echo "$(date -u +%T) laneA_bigger: lane A restarted pid $! CAPS nemohq=300 RP=20" >> $L; tail -1 $L
