#!/bin/bash
# Run locally: wait until both pods stopped after step 15500, wait for stale heartbeats, start N, then M once N beats.
NS="ssh -o BatchMode=yes -o ConnectTimeout=20 -i $HOME/.ssh/id_ed25519 -p $N_PORT $N_HOST"
MS="ssh -o BatchMode=yes -o ConnectTimeout=20 -i $HOME/.ssh/id_ed25519 -p $M_PORT $M_HOST"
until $NS 'grep -q STOPPED /opt/t18/stop_at.log' && $MS 'grep -q STOPPED /opt/t18/stop_at.log'; do sleep 20; done
echo "N: $($NS 'tail -2 /opt/t18/stop_at.log')"; echo "M: $($MS 'tail -2 /opt/t18/stop_at.log')"
age() { $NS "python3 -c \"import json,time,glob; print(min(time.time()-json.load(open(f))['time'] for f in glob.glob('/opt/outer18/hb_w*.json')))\""; }
until [ "$(age | cut -d. -f1)" -gt 450 ]; do sleep 15; done
echo "$(date -u +%T) heartbeats stale: starting N"; $NS 'bash /opt/t18/start_v4.sh 0'
for i in $(seq 120); do b=$($NS "python3 -c \"import json,time; d=json.load(open('/opt/outer18/hb_w0.json')); print(int(time.time()-d['time'] < 60))\""); [ "$b" = 1 ] && break; sleep 15; done
echo "$(date -u +%T) N beats: starting M"; $MS 'bash /opt/t18/start_v4.sh 1'
echo RESTART_V4_ISSUED
