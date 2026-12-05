#!/bin/bash
# stop_saga_full.sh: stop the single Saga GPQA+SuperGPQA flag_eval run (exact PID, cmdline
# checked) so Saga is re-run as GPQA first (small) and SuperGPQA after (run_gpqa_saga_split.sh). Logged to gpqa_local/KILL_LOG.txt.
PID=865776; L=/opt/flag_eval/gpqa_local/KILL_LOG.txt
CMD=$(tr '\0' ' ' < /proc/$PID/cmdline 2>/dev/null)
case "$CMD" in
  *flag_eval.py*saga_x24q.f16.pt*gpqa_local/saga_x24q.json*) kill $PID; echo "$(date -u +%FT%TZ) killed $PID ($CMD)" >> $L; echo killed;;
  *) echo "$(date -u +%FT%TZ) NOT killed $PID: cmdline mismatch ($CMD)" >> $L; echo mismatch;;
esac
