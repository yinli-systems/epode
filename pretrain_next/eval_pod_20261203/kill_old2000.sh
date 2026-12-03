#!/bin/bash
# kill_old2000.sh: stop the slow v3 step-2000 eval by the exact PIDs
# listed by list_old2000.sh (shells first so they start nothing new, then the flag_eval.py workers), log it, free GPU locks 0,1,2,4
# (GPU 3's lock belongs to the running speed test), and keep the partial results aside (renamed, not deleted).
D=/opt/flag_eval; L=$D/kills.log
for p in $(cat $D/old2000.pids); do a=$(ps -o args= -p $p | cut -c1-80); [ -n "$a" ] && echo "$(date -u +%FT%TZ) kill $p $a" >> $L; done
kill $(for p in $(cat $D/old2000.pids); do ps -o pid=,args= -p $p | awk '$2 == "bash" {print $1}'; done) 2>/dev/null; sleep 1
kill $(cat $D/old2000.pids) 2>/dev/null; sleep 5
for p in $(cat $D/old2000.pids); do [ -e /proc/$p ] && echo "still alive $p"; done
for g in 0 1 2 4; do rmdir $D/gpu_lock/$g 2>/dev/null; done
mv $D/results/step_0002000 $D/results/step_0002000.v3_aborted_$(date -u +%H%M)
echo KILL_DONE; ls $D/gpu_lock; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr "\n" " "
