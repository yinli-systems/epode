#!/bin/bash
# Run locally: wait until both pods stopped after step 16500, wait for stale heartbeats, start N, then M once N beats, then the avg8 watchers.
NS="ssh -o BatchMode=yes -o ConnectTimeout=20 -i $HOME/.ssh/id_ed25519 -p $N_PORT $N_HOST"
MS="ssh -o BatchMode=yes -o ConnectTimeout=20 -i $HOME/.ssh/id_ed25519 -p $M_PORT $M_HOST"
until $NS 'grep -q STOPPED /opt/t18/stop_at2.log' 2>/dev/null && $MS 'grep -q STOPPED /opt/t18/stop_at2.log' 2>/dev/null; do sleep 20; done
echo "N: $($NS 'tail -1 /opt/t18/stop_at2.log')"; echo "M: $($MS 'tail -1 /opt/t18/stop_at2.log')"
age() { $NS "python3 -c \"import json,time,glob; print(int(min(time.time()-json.load(open(f))['time'] for f in glob.glob('/opt/outer18/hb_w*.json'))))\"" 2>/dev/null; }
while :; do a=$(age); [ -n "$a" ] && [ "$a" -gt 450 ] && break; sleep 15; done
echo "$(date -u +%T) heartbeats stale ($a s): starting N"; $NS 'bash /opt/t18/start_v5.sh 0'
for i in $(seq 160); do b=$($NS "python3 -c \"import json,time; d=json.load(open('/opt/outer18/hb_w0.json')); print(int(time.time()-d['time'] < 60))\"" 2>/dev/null); [ "$b" = 1 ] && break; sleep 15; done
echo "$(date -u +%T) N beats: starting M"; $MS 'bash /opt/t18/start_v5.sh 1'
$NS 'bash /opt/t18/start_w4.sh N' ; $MS 'bash /opt/t18/start_w4.sh M'
echo RESTART_V5_ISSUED
