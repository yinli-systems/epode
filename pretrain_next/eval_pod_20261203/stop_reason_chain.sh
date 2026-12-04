#!/bin/bash
# stop_reason_chain.sh PID (eval pod; 2026-12-04): stops OUR reason_chain.sh (waiting for step 7000's EVAL_DONE) so that its stage 2/3
# (BBH CoT etc. on step 7000 and Saga) can be rerun on the fast np2 kernels once they pass validation. Exact PID only, after checking the
# command line is reason_chain.sh; logged to /opt/flag_eval/results/KILL_LOG.txt. Touches nothing else.
set -u; P=$1; LOG=/opt/flag_eval/results/KILL_LOG.txt
cmd=$(tr '\0' ' ' < /proc/$P/cmdline 2>/dev/null)
case "$cmd" in
  *reason_chain.sh*) kill $P && echo "$(date -u +%FT%TZ) killed PID $P ($cmd): reason chain paused before stage 2, to rerun on np2 kernels" >> $LOG
                     echo "KILLED $P"; tail -1 $LOG ;;
  *) echo "NOT KILLED: PID $P is '$cmd'"; exit 1 ;;
esac
