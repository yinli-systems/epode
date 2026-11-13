#!/bin/bash
# Operator-side restart of the 7B pair from the averaged checkpoint with outer momentum 0.5. RUN ONLY AFTER THE USER'S GO-AHEAD.
# Needs an ssh agent with the pod key (the averaged weights go from the eval pod to worker 0 over a forwarded agent).
# Two phases, so that nothing is stopped before everything the restart needs is in place and checked:
#   prepare  trainers keep running: copy the scripts, send the averaged weights eval pod -> N (/opt/t18/xw6, md5-checked),
#            build the start checkpoint in /opt/t18/start_v6/, check its step and size. Any failure here costs nothing.
#   switch   refuses unless prepare finished: stop both -> stage N and M -> wait for stale heartbeats -> start N ->
#            start M when N beats -> start the avg8 watchers of the new branch. If a step fails after the stop, the
#            script prints the rollback command (rollback_v6.sh puts the old branch and trainer back) and exits.
# usage: N_HOST= N_PORT= M_HOST= M_PORT= E_HOST= E_PORT= WEIGHTS=<file in the eval pod's /opt/t18/xw> BASE_STEP=<step> restart_v6_local.sh <prepare|switch>
set -u
MODE=${1:?prepare or switch}
O="-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -i $HOME/.ssh/id_ed25519"
NS="ssh $O -p $N_PORT root@$N_HOST"; MS="ssh $O -p $M_PORT root@$M_HOST"; ES="ssh -A $O -p $E_PORT root@$E_HOST"
D=$(cd "$(dirname "$0")" && pwd); P7=$(printf %07d $BASE_STEP); R=/opt/keyframe-v12-20261106
PY=/opt/omni-tide-20261102/.venv/bin/python
if [ "$MODE" = prepare ]; then
  ssh-add -l > /dev/null || { echo "no key in the ssh agent"; exit 1; }
  for S in "$NS" "$MS"; do $S 'mkdir -p /opt/t18/stage_v6 /opt/t18/xw6 /opt/t18/start_v6' || exit 1; done
  scp -q $O -P $N_PORT "$D/make_start21.py" "$D/stop_now.sh" "$D/stage_v6.sh" "$D/start_v6.sh" "$D/rollback_v6.sh" "$D/avg8_watch5.sh" "$D/xw_send.sh" "$D/../../train_text13.py" root@$N_HOST:/opt/t18/stage_v6/ || exit 1
  scp -q $O -P $M_PORT "$D/stop_now.sh" "$D/stage_v6.sh" "$D/start_v6.sh" "$D/rollback_v6.sh" "$D/avg8_watch5.sh" "$D/xw_send.sh" "$D/../../train_text13.py" root@$M_HOST:/opt/t18/stage_v6/ || exit 1
  scp -q $O -P $E_PORT "$D/xw_send.sh" root@$E_HOST:/opt/t18/xw_send6.sh || exit 1
  $NS "[ -s $R/runs7b/main/step_$P7.pt ]" || { echo "N has no step $BASE_STEP checkpoint"; exit 1; }
  $ES "[ -s /opt/t18/xw/$WEIGHTS ]" || { echo "eval pod has no $WEIGHTS"; exit 1; }
  for S in "$NS" "$MS"; do $S "python3 -c \"import ast; ast.parse(open('/opt/t18/stage_v6/train_text13.py').read())\" && grep -c KF_OUTER_MOM /opt/t18/stage_v6/train_text13.py > /dev/null && [ -s $R/runs17/run18_v5.sh ] && [ -s $R/mix7b65_v4.env ]" || { echo "staged trainer / run18_v5.sh / mix check failed"; exit 1; }; done
  FREE=$($NS "df -BG --output=avail $R | tail -1 | tr -dc 0-9"); [ "$FREE" -gt 250 ] || { echo "N has only $FREE GB free"; exit 1; }
  echo "== averaged weights -> N:/opt/t18/xw6"; $ES "bash /opt/t18/xw_send6.sh $WEIGHTS $N_HOST $N_PORT 8 /opt/t18/xw /opt/t18/xw6" | tail -1
  $NS "[ -s /opt/t18/xw6/$WEIGHTS ]" || { echo "transfer failed"; exit 1; }
  $NS "cd $R && OMP_NUM_THREADS=4 nice -n 10 $PY /opt/t18/stage_v6/make_start21.py runs7b/main/step_$P7.pt /opt/t18/xw6/$WEIGHTS /opt/t18/start_v6/step_$P7.pt 2>&1 | grep MAKE_START21" || { echo "start checkpoint failed"; exit 1; }
  A=$($NS "stat -c %s $R/runs7b/main/step_$P7.pt"); B=$($NS "stat -c %s /opt/t18/start_v6/step_$P7.pt")
  echo "base checkpoint $A bytes, start checkpoint $B bytes"; [ $((A > B ? A - B : B - A)) -lt $((A / 50)) ] || { echo "sizes differ by more than 2%: check before the switch"; exit 1; }
  $NS "touch /opt/t18/start_v6/PREPARED_$P7"; echo PREPARE_V6_OK
  exit 0
fi
[ "$MODE" = switch ] || { echo "unknown mode $MODE"; exit 1; }
$NS "[ -e /opt/t18/start_v6/PREPARED_$P7 ] && [ -s /opt/t18/start_v6/step_$P7.pt ]" || { echo "prepare has not finished: nothing stopped"; exit 1; }
$MS "[ -s /opt/t18/stage_v6/stage_v6.sh ] && [ -s /opt/t18/stage_v6/train_text13.py ]" || { echo "M is not prepared: nothing stopped"; exit 1; }
RB="rollback (old branch, old trainer): on each pod  bash /opt/t18/stage_v6/rollback_v6.sh <0 on N | 1 on M>, N first"
echo "== stop"; $NS 'bash /opt/t18/stage_v6/stop_now.sh' | tail -1; $MS 'bash /opt/t18/stage_v6/stop_now.sh' | tail -1
echo "== stage"; $NS "bash /opt/t18/stage_v6/stage_v6.sh 0 /opt/t18/start_v6/step_$P7.pt" | tail -2 | grep -q "STAGE_V6_DONE" || { echo "staging N failed. $RB"; exit 1; }
$MS 'bash /opt/t18/stage_v6/stage_v6.sh 1' | tail -1 | grep -q STAGE_V6_DONE || { echo "staging M failed. $RB"; exit 1; }
age() { $NS "python3 -c \"import json,time,glob; print(int(min(time.time()-json.load(open(f))['time'] for f in glob.glob('/opt/outer18/hb_w*.json'))))\"" 2>/dev/null; }
while :; do a=$(age); [ -n "$a" ] && [ "$a" -gt 450 ] && break; sleep 15; done
echo "== $(date -u +%T) heartbeats stale ($a s): start N"; $NS 'bash /opt/t18/stage_v6/start_v6.sh 0' | tail -1 | grep -q STARTED || { echo "N did not start. $RB"; exit 1; }
b=0; for i in $(seq 160); do b=$($NS "python3 -c \"import json,time; d=json.load(open('/opt/outer18/hb_w0.json')); print(int(time.time()-d['time'] < 60))\"" 2>/dev/null); [ "$b" = 1 ] && break; sleep 15; done
[ "$b" = 1 ] || { echo "N does not beat after 40 min: M not started. $RB"; exit 1; }
echo "== $(date -u +%T) N beats: start M"; $MS 'bash /opt/t18/stage_v6/start_v6.sh 1' | tail -1 | grep -q STARTED || { echo "M did not start (N runs alone). $RB"; exit 1; }
for s in N M; do [ $s = N ] && S="$NS" || S="$MS"; $S "cd $R && KF_AVG8_DIR=runs17/avg8_v6 KF_XW_DIR=/opt/t18/xw6 setsid nohup bash runs17/avg8_watch5.sh $s 1000 $BASE_STEP 5000 10800 >> /opt/t18/watch5_$s.log 2>&1 < /dev/null & echo watcher $s"; done
echo "outer settings in N's log: $($NS "grep -h outer_cfg $R/runs7b/main/*.jsonl 2>/dev/null | tail -1")"
echo RESTART_V6_ISSUED "(start the copier: XW=/opt/t18/xw6 xw_relay_local.sh)"
