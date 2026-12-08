#!/bin/bash
# Peak LR 2.4e-3 from step 13500 (2026-11-12; gradient-norm median had doubled at 3e-3). Only KF_LR differs from run18.sh.
# Keeps one worker of the 7B run going for days without anyone touching it (sync v6: outer_sync18 + relay18).
#   relay      started if it is not running (it mirrors the local exchange root through the shared store)
#   trainer    peer trainer alive (its heartbeat, mirrored by the relay, is under 7 minutes old) -> attach to it
#              (runs17/attach18.sh: the peer keeps training and hands over a checkpoint of its live weights)
#              otherwise -> resume from this worker's newest checkpoint and listen for the peer
#   restart    when the trainer exits without having finished, it is started again by the same rule, at most 6 times
#              an hour; then this script stops and says so in logs/run18.log (RUN18_GIVING_UP)
#   worker 1   alone and listening for 10 minutes while worker 0 is alive: it re-attaches, so the pair never stays two
#              separate runs (worker 0's line of weights is the one that continues)
# usage: run18.sh <worker> ["EXTRA=env ..."]        log: logs/run18.log
R=/opt/keyframe-v12-20261106; cd $R; W=$1; EXTRA=${2:-}; P=$((1 - W)); mkdir -p logs
ROOT=${KF18_ROOT:-/opt/outer18}; STORE=${KF18_STORE:-/workspace/keyframe_v12_20261106/outer18}; RUN=$R/runs7b/main; LOG=logs/run18.log
BASE="KF_SYNC18=1 KF_WORKER=$W KF_LR=2.4e-3 KF_MIX_ENV=$R/mix7b65.env KF_SAVE_EVERY=500 KF_OPT17=2 KF_VAL_EVERY=500 KF_VAL_DOCS=150 KF_OUTER_ROOT=$ROOT KF18_ROOT=$ROOT KF18_STORE=$STORE KF_SYNC18_STALE=600 $EXTRA"
FRESH=${KF18_FRESH:-420}   # a heartbeat this fresh means a live trainer (it beats every 10 steps, ~105 s, and pauses for saves and validation)
say() { echo "$(date -u +%FT%T) $*" >> $LOG; }
hb() {   # hb <worker> <field>: prints the field if the heartbeat is under $3 seconds old
  python3 -c "
import json, time, sys
try:
    d = json.load(open('$ROOT/hb_w$1.json'))
    print(d.get('$2')) if time.time() - d['time'] < $3 else None
except Exception:
    pass" 2>/dev/null
}
tpid() { ps -eo pid,comm,args | awk '$2 ~ /^python/ && /out runs7b\/main/ {print $1; exit}'; }
relay() { pgrep -f "[r]elay18.py --root $ROOT " >/dev/null || { nohup nice -n 15 python3 relay18.py --root $ROOT --store $STORE --me $W --run $RUN >> logs/relay18.log 2>&1 & say "relay started"; }; }
if [ "$W" = 1 ]; then      # watchdog: worker 1 must not stay a separate run beside a live worker 0
  ( lone=0
    while sleep 60; do
      mine=$(hb 1 attached $FRESH); peer=$(hb 0 step $FRESH)
      if [ "$mine" = False ] && [ -n "$peer" ]; then lone=$((lone + 1)); else lone=0; fi
      if [ $lone -ge 10 ]; then p=$(tpid); [ -n "$p" ] && { say "worker 1 alone beside a live worker 0 for 10 min: restarting it to attach"; kill $p; }; lone=0; fi
    done ) &
fi
starts=""
while true; do
  relay
  for i in $(seq 12); do [ -n "$(hb $P step $FRESH)" ] && break; sleep 5; done
  if [ -z "$(hb $P step $FRESH)" ] && ! ls $RUN/step_*.pt >/dev/null 2>&1; then   # nothing to resume and nobody to join: never start a second run from random weights
    [ -z "${waited:-}" ] && say "no live peer and no checkpoint of my own: waiting for the peer's heartbeat"; waited=1; sleep 30; continue
  fi
  waited=""
  now=$(date +%s); starts="$starts $now"; n=0; for t in $starts; do [ $((now - t)) -lt 3600 ] && n=$((n + 1)); done
  [ $n -gt 6 ] && { say "RUN18_GIVING_UP: $n trainer starts within an hour"; exit 1; }
  if [ -n "$(hb $P step $FRESH)" ]; then
    say "start $n: peer alive at step $(hb $P step $FRESH) -> attach"
    env $BASE bash runs17/attach18.sh $W >> logs/v17_7b.log 2>&1
  else
    say "start $n: no live peer -> resume from own newest checkpoint and listen"
    env $BASE bash launch_7b.sh stable >> logs/v17_7b.log 2>&1
  fi
  rc=$?
  if tail -n 3 runs7b/main/log.jsonl | grep -q '"event": "done"'; then say "trainer finished (rc $rc)"; break; fi
  say "trainer exited rc=$rc: $(tail -n 40 logs/v17_7b.log | grep -E 'Error|Traceback|SystemExit|Killed' | tail -1 | cut -c1-200)"
  sleep 30
done
