#!/bin/bash
# Takes over from go_v12.sh at its eval wait (2026-11-14): the step-26000 pause also builds and scores the three-step
# average 25000 + 25500 + 26000 (two-worker means; /opt/t18/soup26.sh) on the free GPUs, then marks the avg8 step,
# checks the v7 staging and restarts N then M (run18_v10.sh, else run18_v9.sh). Everything ends by the deadline.
STEP=26000; END=$(( $(date +%s) + ${CAP:-4800} )); R=/opt/keyframe-v12-20261106
O="-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -i $HOME/.ssh/id_ed25519"
NH=$N_HOST; NP=$N_PORT; MH=$M_HOST; MP=$M_PORT
NS="ssh $O -p $NP root@$NH"; MS="ssh $O -p $MP root@$MH"
say() { echo "== $(date -u +%T) $*"; }
ssh-add -l > /dev/null || { echo "no key in the agent"; exit 1; }
send() { for t in 1 2 3; do r=$(ssh -A $O -p $2 root@$1 "bash /opt/t18/xw_send.sh $3 $4 $5 8 /opt/t18/xw23 /opt/t18/xw23" 2>&1 < /dev/null | tail -1); echo "   $3: $r"; case "$r" in *XW_SEND_OK*|*"already has it"*) return 0;; esac; sleep 15; done; return 1; }
done_main() { [ "$($1 "grep -c '^..:..:.. EV23_DONE\|EV23 mean failed\|EV23 missing\|REFUSED' /opt/t18/ev23_$STEP/run.log" 2>/dev/null < /dev/null)" -ge 1 ] 2>/dev/null; }
done_soup() { $1 "grep -q '^..:..:.. SOUP_DONE $2' /opt/t18/ev23_$STEP/soup/run$2.log" 2>/dev/null < /dev/null; }
start_soup() { $1 "setsid nohup bash /opt/t18/soup26.sh run $2 > /opt/t18/ev23_$STEP/soup/run$2.log 2>&1 < /dev/null & sleep 1" < /dev/null; say "soup set $2 started"; }

SOUP=1
for i in $(seq 60); do $NS 'grep -q EV23_EXPORTED /opt/t18/ev23_25500/export.log' 2>/dev/null < /dev/null && $MS 'grep -q EV23_EXPORTED /opt/t18/ev23_25500/export.log' 2>/dev/null < /dev/null && break; sleep 10; done
say "25500 exports: N $($NS 'tail -1 /opt/t18/ev23_25500/export.log' < /dev/null) | M $($MS 'tail -1 /opt/t18/ev23_25500/export.log' < /dev/null)"
send $NH $NP N_25500.f16.pt $MH $MP || { say "N_25500 transfer failed: no three-step average"; SOUP=0; }
if [ $SOUP = 1 ]; then
  r=$($MS "mkdir -p /opt/t18/ev23_$STEP/soup; bash /opt/t18/soup26.sh mean" < /dev/null 2>&1 | tail -3); echo "$r"
  echo "$r" | grep -q SOUP_READY || { say "three-step average failed: skipped"; SOUP=0; }
fi
A=0; B=0; C=0; NSOUP=0
if [ $SOUP = 1 ]; then
  start_soup "$MS" A; A=1
  $NS "mkdir -p /opt/t18/ev23_$STEP/soup" < /dev/null
  send $MH $MP soup_25000_25500_26000.f16.pt $NH $NP && NSOUP=1 || say "soup copy to N failed: set B runs on M after C"
fi
while :; do
  nd=0; md=0; done_main "$NS" && nd=1; done_main "$MS" && md=1
  if [ $SOUP = 1 ]; then
    [ $B = 0 ] && [ $NSOUP = 1 ] && [ $nd = 1 ] && { start_soup "$NS" B; B=1; }
    [ $C = 0 ] && [ $md = 1 ] && { start_soup "$MS" C; C=1; }
    [ $B = 0 ] && [ $NSOUP = 0 ] && [ $C = 1 ] && done_soup "$MS" C && { start_soup "$MS" B; B=2; }
  fi
  sd=1; if [ $SOUP = 1 ]; then for x in A C; do done_soup "$MS" $x || sd=0; done
    if [ $B = 1 ]; then done_soup "$NS" B || sd=0; elif [ $B = 2 ]; then done_soup "$MS" B || sd=0; else sd=0; fi; fi
  [ $nd = 1 ] && [ $md = 1 ] && [ $sd = 1 ] && { say "main and three-step-average queues ended"; break; }
  [ $(date +%s) -gt $END ] && { say "deadline reached: unfinished evals are stopped"; break; }
  sleep 30
done
echo "--- N"; $NS "cut -c1-300 /opt/t18/ev23_$STEP/run.log; cat /opt/t18/ev23_$STEP/soup/runB.log 2>/dev/null; bash /opt/t18/ev23.sh N $STEP sum" < /dev/null
echo "--- M"; $MS "cut -c1-300 /opt/t18/ev23_$STEP/run.log; cat /opt/t18/ev23_$STEP/soup/run[AC].log 2>/dev/null; bash /opt/t18/ev23.sh M $STEP sum" < /dev/null
say "left over eval processes: N $($NS "bash /opt/t18/ev23.sh N $STEP kill" < /dev/null) M $($MS "bash /opt/t18/ev23.sh M $STEP kill" < /dev/null)"
$NS "cd $R && [ -s /opt/t18/ev23_$STEP/hs/summary.json ] && mkdir -p runs17/avg8_v6/step_${STEP}_xa && cp /opt/t18/ev23_$STEP/hs/summary.json runs17/avg8_v6/step_${STEP}_xa/summary.json && echo 'N: watcher marker written'" < /dev/null
$MS "cd $R && [ -s /opt/t18/ev23_$STEP/core/summary.json ] && mkdir -p runs17/avg8_v6/step_${STEP}_xb && cp /opt/t18/ev23_$STEP/core/summary.json runs17/avg8_v6/step_${STEP}_xb/summary.json && echo 'M: watcher marker written'" < /dev/null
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
