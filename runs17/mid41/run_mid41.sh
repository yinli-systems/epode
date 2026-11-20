#!/bin/bash
# Supervisor for mid41 (MID41_FAST=1 -> launch_mid41_fast.sh, the final24_v3 speed release): resumes after a crash, gives up after 4 starts within an hour, ends at the last step.
R=/opt/keyframe-v12-20261106; cd $R; LOG=logs/run_mid41.log; starts=""; STOP=$((8000 + ${MID41_D:-19000}))
say() { echo "$(date -u +%FT%T) MID41 $*" >> $LOG; }
last() { tail -n 50 runs7b/mid41/log.jsonl 2>/dev/null | grep -o '"step": [0-9]*' | tail -1 | grep -o '[0-9]*$'; }
[ -e runs17/mid41/HOLD ] && { say "held: runs17/mid41/HOLD exists; not starting"; exit 0; }
while true; do
  now=$(date +%s); starts="$starts $now"; n=0; for t in $starts; do [ $((now - t)) -lt 3600 ] && n=$((n + 1)); done
  [ $n -gt 4 ] && { say "RUN_MID41_GIVING_UP"; exit 1; }
  say "start $n (last step $(last))"; if [ -n "${MID41_FAST:-}" ]; then bash runs17/mid41/launch_mid41_fast.sh; else bash runs17/mid41/launch_mid41.sh; fi; rc=$?
  s=$(last); [ "${s:-0}" -ge $((STOP - 1)) ] && { say "MID41_DONE at $s (rc $rc)"; break; }
  say "trainer exited rc=$rc at step $s: $(tail -n 40 logs/mid41.log | grep -E 'Error|Traceback|SystemExit|Killed|gpu_busy' | tail -1 | cut -c1-200)"; sleep 60
done
