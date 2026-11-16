#!/bin/bash
# Supervisor for mid39 on pod M: runs launch_mid39.sh, resumes from the newest checkpoint after a crash, gives up after
# 4 starts within an hour (RUN_MID39_GIVING_UP), stops when the trainer logs "done".
R=/opt/keyframe-v12-20261106; cd $R; LOG=logs/run_mid39.log; starts=""
say() { echo "$(date -u +%FT%T) $*" >> $LOG; }
while true; do
  now=$(date +%s); starts="$starts $now"; n=0; for t in $starts; do [ $((now - t)) -lt 3600 ] && n=$((n + 1)); done
  [ $n -gt 4 ] && { say "RUN_MID39_GIVING_UP: $n starts within an hour"; exit 1; }
  say "start $n"; bash runs17/mid39/launch_mid39.sh >> logs/mid39.log 2>&1; rc=$?
  tail -n 3 runs7b/mid39/log.jsonl 2>/dev/null | grep -q '"event": "done"' && { say "trainer finished (rc $rc)"; break; }
  say "trainer exited rc=$rc: $(tail -n 40 logs/mid39.log | grep -E 'Error|Traceback|SystemExit|Killed' | tail -1 | cut -c1-200)"; sleep 30
done
