#!/bin/bash
# Operator-side restart of the 7B pair from the averaged checkpoint with outer momentum 0.5. RUN ONLY AFTER THE USER'S GO-AHEAD.
# Needs an ssh agent with the pod key (the averaged weights go from the eval pod to worker 0 over a forwarded agent).
# Order: stop both -> (while the heartbeats go stale) copy the averaged weights to N and build the start checkpoint ->
# stage N and M -> start N -> start M when N beats -> start the avg8 watchers and the copier for the new branch.
# usage: N_HOST= N_PORT= M_HOST= M_PORT= E_HOST= E_PORT= WEIGHTS=<file in the eval pod's /opt/t18/xw> BASE_STEP=<step> restart_v6_local.sh
set -u
O="-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -i $HOME/.ssh/id_ed25519"
NS="ssh $O -p $N_PORT root@$N_HOST"; MS="ssh $O -p $M_PORT root@$M_HOST"; ES="ssh -A $O -p $E_PORT root@$E_HOST"
D=$(cd "$(dirname "$0")" && pwd); P7=$(printf %07d $BASE_STEP)
for S in "$NS" "$MS"; do $S 'mkdir -p /opt/t18/stage_v6 /opt/t18/xw6'; done
scp -q $O -P $N_PORT $D/make_start21.py $D/stop_now.sh $D/stage_v6.sh $D/start_v6.sh $D/avg8_watch5.sh $D/xw_send.sh $D/../../train_text13.py root@$N_HOST:/opt/t18/stage_v6/ || exit 1
scp -q $O -P $M_PORT $D/stop_now.sh $D/stage_v6.sh $D/start_v6.sh $D/avg8_watch5.sh $D/xw_send.sh $D/../../train_text13.py root@$M_HOST:/opt/t18/stage_v6/ || exit 1
$NS "[ -s /opt/keyframe-v12-20261106/runs7b/main/step_$P7.pt ]" || { echo "N has no step $BASE_STEP checkpoint: nothing stopped"; exit 1; }
$ES "[ -s /opt/t18/xw/$WEIGHTS ]" || { echo "eval pod has no $WEIGHTS: nothing stopped"; exit 1; }
echo "== stop"; $NS 'bash /opt/t18/stage_v6/stop_now.sh' | tail -1; $MS 'bash /opt/t18/stage_v6/stop_now.sh' | tail -1
echo "== averaged weights -> N"; $ES "bash /opt/t18/xw_send.sh $WEIGHTS $N_HOST $N_PORT 8" | tail -1
$NS "cd /opt/keyframe-v12-20261106 && mkdir -p /opt/t18/start_v6 && nice -n 5 /opt/omni-tide-20261102/.venv/bin/python /opt/t18/stage_v6/make_start21.py runs7b/main/step_$P7.pt /opt/t18/xw/$WEIGHTS /opt/t18/start_v6/step_$P7.pt 2>&1 | grep MAKE_START21" || { echo "start checkpoint failed: trainers are stopped, nothing else changed"; exit 1; }
echo "== stage"; $NS "bash /opt/t18/stage_v6/stage_v6.sh 0 /opt/t18/start_v6/step_$P7.pt" | tail -2 | grep -q "STAGE_V6_DONE" || { echo "staging N failed"; exit 1; }
$MS 'bash /opt/t18/stage_v6/stage_v6.sh 1' | tail -1 | grep -q STAGE_V6_DONE || { echo "staging M failed"; exit 1; }
age() { $NS "python3 -c \"import json,time,glob; print(int(min(time.time()-json.load(open(f))['time'] for f in glob.glob('/opt/outer18/hb_w*.json'))))\"" 2>/dev/null; }
while :; do a=$(age); [ -n "$a" ] && [ "$a" -gt 450 ] && break; sleep 15; done
echo "== $(date -u +%T) heartbeats stale ($a s): start N"; $NS 'bash /opt/t18/stage_v6/start_v6.sh 0' | tail -1
for i in $(seq 160); do b=$($NS "python3 -c \"import json,time; d=json.load(open('/opt/outer18/hb_w0.json')); print(int(time.time()-d['time'] < 60))\"" 2>/dev/null); [ "$b" = 1 ] && break; sleep 15; done
echo "== $(date -u +%T) N beats: start M"; $MS 'bash /opt/t18/stage_v6/start_v6.sh 1' | tail -1
for s in N M; do [ $s = N ] && S="$NS" || S="$MS"; $S "cd /opt/keyframe-v12-20261106 && KF_AVG8_DIR=runs17/avg8_v6 KF_XW_DIR=/opt/t18/xw6 setsid nohup bash runs17/avg8_watch5.sh $s 1000 $BASE_STEP 5000 10800 >> /opt/t18/watch5_$s.log 2>&1 < /dev/null & echo watcher $s"; done
echo RESTART_V6_ISSUED "(start the copier: XW=/opt/t18/xw6 xw_relay_local.sh)"
