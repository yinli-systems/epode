#!/bin/bash
# runs ON Epode: graceful restart of the offload workers (stop file -> each finishes its current shard -> start N with new env).
cd /opt/fd1t_e/spd; echo "$(date -u +%T) restart requested ($*)" >> logs/restart.log
touch stop
for i in $(seq 1 240); do pgrep -f "spd/code/epode_spd_worker.py" > /dev/null || break; sleep 10; done
pgrep -f "spd/code/epode_spd_worker.py" > /dev/null && { echo "$(date -u +%T) workers still alive after 40 min; not restarting" >> logs/restart.log; exit 1; }
rm -f stop; rm -rf claim/*; for d in work/*; do rm -rf "$d"; done     # claims of finished shards only (inbox shards still present are re-claimed)
env "$@" bash code/epode_spd_start.sh >> logs/restart.log 2>&1
echo "$(date -u +%T) restarted: $(pgrep -fc spd/code/epode_spd_worker.py) workers" >> logs/restart.log
