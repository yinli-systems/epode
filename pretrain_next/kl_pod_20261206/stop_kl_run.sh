#!/bin/bash
# stop_kl_run.sh: stop the single-GPU long run
# (started 20:16Z, ~12 steps past 16000, no checkpoint yet; an exact slower duplicate of the flagship) to free the GPU for profiling.
P=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | head -1)
[ -n "$P" ] && ps -o args= -p $P | grep -q "kl_entry.py --out /opt/kl/run_run" || { echo "no kl run on the GPU ($P)"; exit 1; }
kill -TERM $P; echo "$(date -u +%FT%TZ) SIGTERM $P kl_entry.py run_run (stopped for the lossless throughput optimisation; restart from 16000 later)" >> /opt/kl/KILL_LOG.txt
for i in $(seq 1 30); do kill -0 $P 2>/dev/null || break; sleep 2; done
kill -0 $P 2>/dev/null && { kill -KILL $P; echo "$(date -u +%FT%TZ) SIGKILL $P" >> /opt/kl/KILL_LOG.txt; }
sleep 3; mv /opt/kl/run_run /opt/kl/run_run_stopped1; mv /opt/kl/run_run.log /opt/kl/run_run_stopped1.log; nvidia-smi --query-gpu=memory.used --format=csv,noheader; tail -1 /opt/kl/KILL_LOG.txt
