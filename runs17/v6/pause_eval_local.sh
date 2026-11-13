#!/bin/bash
# Operator side: after both pods stopped at step 20000, score the two-worker mean on both free GPUs, then start N and M on
# run18_v9.sh (mix v6, sync 50/24). Evals are capped at CAP seconds; anything unfinished is stopped before the start.
STEP=20000; CAP=${CAP:-4500}
O="-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -i $HOME/.ssh/id_ed25519"
NH=$N_HOST; NP=$N_PORT; MH=$M_HOST; MP=$M_PORT   # set by the caller
NS="ssh $O -p $NP root@$NH"; MS="ssh $O -p $MP root@$MH"
say() { echo "== $(date -u +%T) $*"; }
ssh-add -l > /dev/null || { echo "no key in the agent"; exit 1; }
until $NS 'grep -q STOPPED /opt/t18/stopat_v9.log' 2>/dev/null < /dev/null && $MS 'grep -q STOPPED /opt/t18/stopat_v9.log' 2>/dev/null < /dev/null; do sleep 20; done
say "both stopped. N: $($NS 'tail -1 /opt/t18/stopat_v9.log' < /dev/null) | M: $($MS 'tail -1 /opt/t18/stopat_v9.log' < /dev/null)"
$NS "mkdir -p /opt/t18/ev23_$STEP; setsid nohup bash /opt/t18/ev23.sh N $STEP export > /opt/t18/ev23_$STEP/export.log 2>&1 < /dev/null &" < /dev/null
$MS "mkdir -p /opt/t18/ev23_$STEP; setsid nohup bash /opt/t18/ev23.sh M $STEP export > /opt/t18/ev23_$STEP/export.log 2>&1 < /dev/null &" < /dev/null
for i in $(seq 90); do $NS "grep -q EV23_EXPORTED /opt/t18/ev23_$STEP/export.log" 2>/dev/null < /dev/null && $MS "grep -q EV23_EXPORTED /opt/t18/ev23_$STEP/export.log" 2>/dev/null < /dev/null && break; sleep 10; done
say "exports: N $($NS "tail -1 /opt/t18/ev23_$STEP/export.log" < /dev/null) | M $($MS "tail -1 /opt/t18/ev23_$STEP/export.log" < /dev/null)"
send() { for t in 1 2 3; do r=$(ssh -A $O -p $2 root@$1 "bash /opt/t18/xw_send.sh $3 $4 $5 8 /opt/t18/xw23 /opt/t18/xw23" 2>&1 < /dev/null | tail -1); echo "   $3: $r"; case "$r" in *XW_SEND_OK*|*"already has it"*) return 0;; esac; sleep 15; done; return 1; }
send $NH $NP N_$STEP.f16.pt $MH $MP & send $MH $MP M_$STEP.f16.pt $NH $NP & wait
$NS "[ -s /opt/t18/xw23/M_$STEP.f16.pt ]" < /dev/null && $MS "[ -s /opt/t18/xw23/N_$STEP.f16.pt ]" < /dev/null || { say "TRANSFER FAILED: nothing started, trainers stay stopped"; exit 1; }
say "weights exchanged; evals start"; T0=$(date +%s)
$NS "setsid nohup bash /opt/t18/ev23.sh N $STEP eval > /opt/t18/ev23_$STEP/run.log 2>&1 < /dev/null &" < /dev/null
$MS "SOUP='19000 19500' setsid nohup bash /opt/t18/ev23.sh M $STEP eval > /opt/t18/ev23_$STEP/run.log 2>&1 < /dev/null &" < /dev/null
while :; do
  n=$($NS "grep -c '^..:..:.. EV23_DONE\|EV23 mean failed\|EV23 missing\|REFUSED' /opt/t18/ev23_$STEP/run.log" 2>/dev/null < /dev/null); m=$($MS "grep -c '^..:..:.. EV23_DONE\|EV23 mean failed\|EV23 missing\|REFUSED' /opt/t18/ev23_$STEP/run.log" 2>/dev/null < /dev/null)
  [ "${n:-0}" -ge 1 ] && [ "${m:-0}" -ge 1 ] && { say "both eval queues ended after $(( $(date +%s) - T0 )) s"; break; }
  [ $(( $(date +%s) - T0 )) -gt $CAP ] && { say "CAP reached: unfinished evals are stopped"; break; }
  sleep 30
done
echo "--- N run.log"; $NS "cat /opt/t18/ev23_$STEP/run.log | cut -c1-300; bash /opt/t18/ev23.sh N $STEP sum" < /dev/null
echo "--- M run.log"; $MS "cat /opt/t18/ev23_$STEP/run.log | cut -c1-300; bash /opt/t18/ev23.sh M $STEP sum" < /dev/null
say "left over eval processes: N $($NS "bash /opt/t18/ev23.sh N $STEP kill" < /dev/null) M $($MS "bash /opt/t18/ev23.sh M $STEP kill" < /dev/null)"
# the avg8 watchers would score step 20000 again beside the trainers (it is a 5000-step milestone: every item, 80 min on N):
# this pause already scored the same mean on every item, so mark the step as done for them.
$NS "cd /opt/keyframe-v12-20261106 && [ -s /opt/t18/ev23_$STEP/hs/summary.json ] && mkdir -p runs17/avg8_v6/step_${STEP}_xa && cp /opt/t18/ev23_$STEP/hs/summary.json runs17/avg8_v6/step_${STEP}_xa/summary.json && echo 'N: watcher marker written'" < /dev/null
$MS "cd /opt/keyframe-v12-20261106 && [ -s /opt/t18/ev23_$STEP/core/summary.json ] && mkdir -p runs17/avg8_v6/step_${STEP}_xb && cp /opt/t18/ev23_$STEP/core/summary.json runs17/avg8_v6/step_${STEP}_xb/summary.json && echo 'M: watcher marker written'" < /dev/null
sleep 20
age() { $NS "python3 -c \"import json,time; print(int(time.time()-json.load(open('/opt/outer18/hb_w$1.json'))['time']))\"" 2>/dev/null < /dev/null; }
while :; do a=$(age 1); b=$(age 0); [ -n "$a" ] && [ -n "$b" ] && [ "$a" -gt 450 ] && [ "$b" -gt 450 ] && break; sleep 20; done
say "heartbeats stale ($b s, $a s): start N"; $NS 'bash /opt/t18/stage_v6/start_v9.sh 0' < /dev/null | tail -2
ok=0; for i in $(seq 160); do x=$(age 0); [ -n "$x" ] && [ "$x" -lt 60 ] && { ok=1; break; }; sleep 15; done
[ "$ok" = 1 ] || { echo "N does not beat after 40 min: M not started"; exit 1; }
say "N beats: start M"; $MS 'bash /opt/t18/stage_v6/start_v9.sh 1' < /dev/null | tail -2
echo "N settings: $($NS "grep -h -E 'outer_cfg' /opt/keyframe-v12-20261106/runs7b/main/log.jsonl | tail -1 | cut -c30-200; tr '\0' '\n' < /proc/\$(pgrep -f '[t]rain_text13.py' | head -1)/environ | grep -E 'KF_MIX_ENV|KF_OUTER_OVERLAP' | tr '\n' ' '" < /dev/null)"
echo GO_V11_DONE
