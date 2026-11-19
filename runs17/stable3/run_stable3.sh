#!/bin/bash
# Supervisor for the continued pretraining on pod M: runs launch_stable3.sh, resumes from the newest checkpoint after a
# crash, gives up after 4 starts within an hour (RUN_STABLE3_GIVING_UP), ends when the stable phase reaches its stop step.
R=/opt/keyframe-v12-20261106; cd $R; LOG=logs/run_stable3.log; STOP=28800; starts=""
say() { echo "$(date -u +%FT%T) $*" >> $LOG; }
last() { tail -n 50 runs7b/stable3/log.jsonl 2>/dev/null | grep -o '"step": [0-9]*' | tail -1 | grep -o '[0-9]*$'; }
# Hold: while runs17/stable3/HOLD exists, do not start the trainer.
# Remove the file to allow training again.
[ -e runs17/stable3/HOLD ] && { say "held: runs17/stable3/HOLD exists ($(head -c 200 runs17/stable3/HOLD)); not starting (last step $(last))"; exit 0; }
while true; do
  now=$(date +%s); starts="$starts $now"; n=0; for t in $starts; do [ $((now - t)) -lt 3600 ] && n=$((n + 1)); done
  [ $n -gt 4 ] && { say "RUN_STABLE3_GIVING_UP: $n starts within an hour"; exit 1; }
  say "start $n (last step $(last))"; bash runs17/stable3/launch_stable3.sh; rc=$?
  s=$(last); [ "${s:-0}" -ge $STOP ] && { say "stable phase finished at step $s (rc $rc)"; break; }
  say "trainer exited rc=$rc at step $s: $(tail -n 40 logs/stable3.log | grep -E 'Error|Traceback|SystemExit|Killed|gpu_busy' | tail -1 | cut -c1-200)"; sleep 60
done
