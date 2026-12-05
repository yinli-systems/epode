#!/bin/bash
# restart the fit-first scheduler with a lower memory budget (12-05 13:1xZ: 5 engines at 94% total OOMed - prompt-logprob logits are
# allocated outside vLLM's share). Kills ONLY the scheduler shell (exact PID given, cmdline checked); running model subshells continue.
P=$1; L=/opt/peer_eval/KILL_LOG.txt
cmd=$(tr '\0' ' ' < /proc/$P/cmdline 2>/dev/null)
[ "$cmd" = "bash run_all_fast.sh " ] || { echo "PID $P is not the scheduler: '$cmd'"; exit 1; }
[ -n "$(pgrep -P $P)" ] || { echo "PID $P has no children - not the scheduler"; exit 1; }
# 12-05 15:18Z lesson: a model subshell has the same cmdline and also has a child; the scheduler never has a run_one.sh child
for k in $(pgrep -P $P); do case "$(tr '\0' ' ' < /proc/$k/cmdline)" in *run_one.sh*) echo "PID $P has a run_one.sh child: a model subshell, not the scheduler"; exit 1;; esac; done
[ -n "${BUDGET:-}" ] || { echo "set BUDGET explicitly"; exit 1; }
kill $P && echo "$(date -u +%FT%TZ) killed scheduler PID $P ($cmd) to restart with BUDGET=${BUDGET}" >> $L
sleep 2; cd /opt/peer_eval && BUDGET=$BUDGET nohup setsid bash run_all_fast.sh > /dev/null 2>&1 < /dev/null &
sleep 3; tail -2 /opt/peer_eval/logs/run_all.log
