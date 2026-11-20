#!/bin/bash
# Supervisor for mid40: resumes after a crash, gives up after 4 starts within an hour, ends when step 1,500 is reached.
R=/opt/keyframe-v12-20261106; cd $R; LOG=logs/run_mid40.log; starts=""
say() { echo "$(date -u +%FT%T) MID40 $*" >> $LOG; }
last() { tail -n 50 runs7b/mid40/log.jsonl 2>/dev/null | grep -o '"step": [0-9]*' | tail -1 | grep -o '[0-9]*$'; }
while true; do
  now=$(date +%s); starts="$starts $now"; n=0; for t in $starts; do [ $((now - t)) -lt 3600 ] && n=$((n + 1)); done
  [ $n -gt 4 ] && { say "RUN_MID40_GIVING_UP"; exit 1; }
  say "start $n (last step $(last))"; bash runs17/mid40/launch_mid40.sh; rc=$?
  tail -n 3 runs7b/mid40/log.jsonl 2>/dev/null | grep -q '"event": "done"' && { say "MID40_DONE (rc $rc)"; break; }
  s=$(last); [ "${s:-0}" -ge 1499 ] && { say "MID40_DONE at $s (rc $rc)"; break; }
  say "trainer exited rc=$rc at step $s: $(tail -n 40 logs/mid40.log | grep -E 'Error|Traceback|SystemExit|Killed' | tail -1 | cut -c1-200)"; sleep 60
done
