#!/bin/bash
# Operator side of the step-26000 pause (2026-11-14): after both pods stopped at step 26000 (stopat_v10.sh), score the
# two-worker mean on both free GPUs (ev23.sh: 0-shot avg8 + CSQA, 5-shot MMLU / MMLU-Pro, GSM8K CoT, Minerva MATH,
# HumanEval(+), MBPP(+)), then start N and M on run18_v10.sh (data mix v7) when both pods are staged with the same
# mix7b65_v7.env; otherwise on run18_v9.sh (mix v6) so that training never waits. Evals are capped at CAP seconds.
STEP=26000; CAP=${CAP:-4500}; R=/opt/keyframe-v12-20261106
O="-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -i $HOME/.ssh/id_ed25519"
NH=$N_HOST; NP=$N_PORT; MH=$M_HOST; MP=$M_PORT   # set by the caller
NS="ssh $O -p $NP root@$NH"; MS="ssh $O -p $MP root@$MH"
say() { echo "== $(date -u +%T) $*"; }
ssh-add -l > /dev/null || { echo "no key in the agent"; exit 1; }
say "waiting for both pods to stop after step $STEP"
until $NS 'grep -q STOPPED /opt/t18/stopat_v10.log' 2>/dev/null < /dev/null && $MS 'grep -q STOPPED /opt/t18/stopat_v10.log' 2>/dev/null < /dev/null; do sleep 20; done
say "both stopped. N: $($NS 'tail -1 /opt/t18/stopat_v10.log' < /dev/null) | M: $($MS 'tail -1 /opt/t18/stopat_v10.log' < /dev/null)"
$NS "mkdir -p /opt/t18/ev23_$STEP; setsid nohup bash /opt/t18/ev23.sh N $STEP export > /opt/t18/ev23_$STEP/export.log 2>&1 < /dev/null &" < /dev/null
$MS "mkdir -p /opt/t18/ev23_$STEP; setsid nohup bash /opt/t18/ev23.sh M $STEP export > /opt/t18/ev23_$STEP/export.log 2>&1 < /dev/null &" < /dev/null
for i in $(seq 90); do $NS "grep -q EV23_EXPORTED /opt/t18/ev23_$STEP/export.log" 2>/dev/null < /dev/null && $MS "grep -q EV23_EXPORTED /opt/t18/ev23_$STEP/export.log" 2>/dev/null < /dev/null && break; sleep 10; done
say "exports: N $($NS "tail -1 /opt/t18/ev23_$STEP/export.log" < /dev/null) | M $($MS "tail -1 /opt/t18/ev23_$STEP/export.log" < /dev/null)"
send() { for t in 1 2 3; do r=$(ssh -A $O -p $2 root@$1 "bash /opt/t18/xw_send.sh $3 $4 $5 8 /opt/t18/xw23 /opt/t18/xw23" 2>&1 < /dev/null | tail -1); echo "   $3: $r"; case "$r" in *XW_SEND_OK*|*"already has it"*) return 0;; esac; sleep 15; done; return 1; }
send $NH $NP N_$STEP.f16.pt $MH $MP & send $MH $MP M_$STEP.f16.pt $NH $NP & wait
if $NS "[ -s /opt/t18/xw23/M_$STEP.f16.pt ]" < /dev/null && $MS "[ -s /opt/t18/xw23/N_$STEP.f16.pt ]" < /dev/null; then
  say "weights exchanged; evals start"; T0=$(date +%s)
  $NS "setsid nohup bash /opt/t18/ev23.sh N $STEP eval > /opt/t18/ev23_$STEP/run.log 2>&1 < /dev/null &" < /dev/null
  $MS "setsid nohup bash /opt/t18/ev23.sh M $STEP eval > /opt/t18/ev23_$STEP/run.log 2>&1 < /dev/null &" < /dev/null
  while :; do
    n=$($NS "grep -c '^..:..:.. EV23_DONE\|EV23 mean failed\|EV23 missing\|REFUSED' /opt/t18/ev23_$STEP/run.log" 2>/dev/null < /dev/null); m=$($MS "grep -c '^..:..:.. EV23_DONE\|EV23 mean failed\|EV23 missing\|REFUSED' /opt/t18/ev23_$STEP/run.log" 2>/dev/null < /dev/null)
    [ "${n:-0}" -ge 1 ] && [ "${m:-0}" -ge 1 ] && { say "both eval queues ended after $(( $(date +%s) - T0 )) s"; break; }
    [ $(( $(date +%s) - T0 )) -gt $CAP ] && { say "CAP reached: unfinished evals are stopped"; break; }
    sleep 30
  done
  echo "--- N run.log"; $NS "cut -c1-300 /opt/t18/ev23_$STEP/run.log; bash /opt/t18/ev23.sh N $STEP sum" < /dev/null
  echo "--- M run.log"; $MS "cut -c1-300 /opt/t18/ev23_$STEP/run.log; bash /opt/t18/ev23.sh M $STEP sum" < /dev/null
  say "left over eval processes: N $($NS "bash /opt/t18/ev23.sh N $STEP kill" < /dev/null) M $($MS "bash /opt/t18/ev23.sh M $STEP kill" < /dev/null)"
  # the avg8 watchers would score the same mean again beside the trainers: mark the step as done for them
  $NS "cd $R && [ -s /opt/t18/ev23_$STEP/hs/summary.json ] && mkdir -p runs17/avg8_v6/step_${STEP}_xa && cp /opt/t18/ev23_$STEP/hs/summary.json runs17/avg8_v6/step_${STEP}_xa/summary.json && echo 'N: watcher marker written'" < /dev/null
  $MS "cd $R && [ -s /opt/t18/ev23_$STEP/core/summary.json ] && mkdir -p runs17/avg8_v6/step_${STEP}_xb && cp /opt/t18/ev23_$STEP/core/summary.json runs17/avg8_v6/step_${STEP}_xb/summary.json && echo 'M: watcher marker written'" < /dev/null
else
  say "WEIGHT EXCHANGE FAILED: no pause eval; training resumes"
fi
# which run script: v10 (mix v7) only when both pods are staged with the identical mix file
a=$($NS "cd $R && [ -s runs17/run18_v10.sh ] && [ -e /opt/t18/stage_v7/STAGED_OK ] && md5sum mix7b65_v7.env | cut -c1-32" < /dev/null)
b=$($MS "cd $R && [ -s runs17/run18_v10.sh ] && [ -e /opt/t18/stage_v7/STAGED_OK ] && md5sum mix7b65_v7.env | cut -c1-32" < /dev/null)
if [ -n "$a" ] && [ "$a" = "$b" ]; then V=10; START="bash /opt/t18/stage_v7/start_v10.sh"; say "both pods staged for mix v7 (env md5 $a)"
else V=9; START="bash /opt/t18/stage_v6/start_v9.sh"; say "MIX V7 NOT STAGED ON BOTH PODS (N '$a', M '$b'): resuming on mix v6 (run18_v9.sh)"; fi
sleep 20
age() { $NS "python3 -c \"import json,time; print(int(time.time()-json.load(open('/opt/outer18/hb_w$1.json'))['time']))\"" 2>/dev/null < /dev/null; }
while :; do a=$(age 1); b=$(age 0); [ -n "$a" ] && [ -n "$b" ] && [ "$a" -gt 450 ] && [ "$b" -gt 450 ] && break; sleep 20; done
say "heartbeats stale ($b s, $a s): start N on run18_v$V"; $NS "$START 0" < /dev/null | tail -2
ok=0; for i in $(seq 160); do x=$(age 0); [ -n "$x" ] && [ "$x" -lt 60 ] && { ok=1; break; }; sleep 15; done
[ "$ok" = 1 ] || { echo "N does not beat after 40 min: M not started"; echo GO_V12_FAILED; exit 1; }
say "N beats: start M on run18_v$V"; $MS "$START 1" < /dev/null | tail -2
sleep 240
for S in "$NS" "$MS"; do echo "settings: $($S "grep -h -E 'outer_cfg' $R/runs7b/main/log.jsonl | tail -1 | cut -c30-200; tr '\0' '\n' < /proc/\$(pgrep -f '[t]rain_text13.py' | head -1)/environ | grep -E 'KF_MIX_ENV|KF_OUTER_OVERLAP' | tr '\n' ' '" < /dev/null)"; done
echo "GO_V12_DONE run18_v$V"
