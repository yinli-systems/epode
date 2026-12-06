#!/bin/bash
# save500_now.sh (FLAGSHIP; 2026-12-06 23:20 Dubai). -> told: restarting now loses the ~90 steps
# after the step-16000 checkpoint (re-trained from 16000, same data order);.
# Stop the running trainer (exact PIDs) and relaunch it with the SAME env + args, only --save-every 1000 -> 500; --resume -> step 16000.
# Mix, LR, data order unchanged. If the new run shows no good step within 40 min it is stopped and the original args are relaunched.
set -u
D=/opt/flag_setup/restart_save500; mkdir -p $D; L=$D/save500.log; OUT=/opt/pretrain_next/flagship_1t_run; KL=/opt/flag_setup/KILL_LOG.txt
say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
ulimit -n 524288 2>/dev/null; [ "$(ulimit -n)" = 524288 ] || { say "ABORT: open-file limit $(ulimit -n)"; exit 1; }
STEP=16000
[ -f $OUT/step_0016000.pt.rank0.pt ] && [ -f $OUT/step_0016000.pt.rank1.pt ] && ! ls $OUT/step_*.pt*.tmp >/dev/null 2>&1 || { say "ABORT: step-16000 shards missing or a save in progress"; exit 1; }
T=$(ps -eo pid,args | awk '$2 ~ /bin\/torchrun$/ || ($2 ~ /python$/ && $3 ~ /bin\/torchrun$/) {print $1}' | head -1)
[ -n "$T" ] && tr '\0' '\n' < /proc/$T/cmdline | grep -q train_extreme_entry_rbias_fmt.py || { say "ABORT: running torchrun not found ($T)"; exit 1; }
W=$(ps -eo pid,ppid,args | awk -v t=$T '$2 == t && /train_extreme_entry/ {print $1}' | tr '\n' ' ')
cp /proc/$T/environ $D/orig_env_torchrun_$T.nul; cp /proc/$T/cmdline $D/orig_cmdline_torchrun_$T.nul
mapfile -d '' ENV0 < $D/orig_env_torchrun_$T.nul; mapfile -d '' ARG0 < $D/orig_cmdline_torchrun_$T.nul
SI=-1; for i in "${!ARG0[@]}"; do [ "${ARG0[$i]}" = --save-every ] && SI=$((i + 1)); done
[ $SI -gt 0 ] && [ "${ARG0[$SI]}" = 1000 ] && [ "${ARG0[9]}" = --mix ] && [ "${ARG0[36]:-}" = --resume ] || { say "ABORT: unexpected cmdline (save idx $SI val ${ARG0[$SI]:-?})"; exit 1; }
grep -q math_en_c000 <<< "${ARG0[10]}" || { say "ABORT: live mix is not the batch-1+math mix"; exit 1; }
LAST=$(grep -o '"step_audit", "step": [0-9]*' $OUT/log.jsonl | tail -1 | grep -o '[0-9]*$')
say "START pid $$: torchrun $T workers [$W], live step $LAST (steps $((STEP + 1))..$LAST will be re-trained from the 16000 checkpoint), save-every arg idx $SI"
stop_pids(){ local t=$1; shift; local all="$t $*"
  for p in $all; do ps -o args= -p $p 2>/dev/null | grep -qE "torchrun|train_extreme_entry" || all=$(echo $all | sed "s/\b$p\b//"); done
  [ -z "$(echo $all)" ] && return 0
  echo "$(date -u +%FT%TZ) SIGTERM torchrun $t (+ workers $*) for --save-every 500 [$(ps -o args= -p $t | cut -c1-120)]" >> $KL
  kill -TERM $t 2>/dev/null
  for i in $(seq 1 36); do sleep 5; alive=""; for p in $all; do kill -0 $p 2>/dev/null && alive="$alive $p"; done; [ -z "$alive" ] && return 0; done
  for p in $alive; do ps -o args= -p $p | grep -qE "torchrun|train_extreme_entry" && { echo "$(date -u +%FT%TZ) SIGKILL $p (180 s after SIGTERM)" >> $KL; kill -KILL $p; }; done; sleep 10; }
stop_pids $T $W
for i in $(seq 1 24); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 5; done
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { say "ABORT: GPUs still busy"; exit 1; }
say "old run stopped, GPUs free"
NEW_PID=""
launch(){ local mode=$1 log=$2 envs=() args=() e
  for e in "${ENV0[@]}"; do case "$e" in EPIC_QUACK_TILEMAP_OWNER_COUNTER_DIR=*|_=*|OLDPWD=*) ;; *) envs+=("$e");; esac; done
  local qc=$OUT/quack_counts_$(date -u +%Y%m%dT%H%M%SZ); mkdir -p $qc; envs+=("EPIC_QUACK_TILEMAP_OWNER_COUNTER_DIR=$qc")
  args=("${ARG0[@]}"); [ $mode = new ] && args[$SI]=500
  cd /opt/keyframe-v12-20261106
  setsid nohup flock -w 600 /opt/pretrain_next/.gpu_lock env -i "${envs[@]}" "${args[@]}" > $log 2>&1 < /dev/null &
  sleep 30; NEW_PID=$(ps -eo pid,args | awk '$0 ~ /bin\/torchrun/ && /train_extreme_entry_rbias_fmt/ && !/flock/ && !/awk/ {print $1}' | head -1)
  say "launched $mode: torchrun ${NEW_PID:-?} log $log"; }
wait_ok(){ local log=$1 mode=$2 t0=$(date +%s) n0=$(wc -l < $OUT/log.jsonl)
  while [ $(( $(date +%s) - t0 )) -lt 2400 ]; do
    if [ -n "$NEW_PID" ] && ! kill -0 $NEW_PID 2>/dev/null; then say "$mode run exited early: $(grep -E 'Error|Traceback' $log | tail -3 | tr '\n' ' ' | cut -c1-400)"; return 1; fi
    s=$(tail -n +$((n0 + 1)) $OUT/log.jsonl | grep -o '"step_audit", "step": [0-9]*, "loss_full": [0-9.eE+-]*' | tail -1)
    if [ -n "$s" ]; then st=$(echo "$s" | grep -o 'step": [0-9]*' | grep -o '[0-9]*$'); lo=$(echo "$s" | awk '{print $NF}')
      if [ "$st" -gt $STEP ] && awk -v l=$lo 'BEGIN{exit !(l > 0 && l < 2.6)}'; then say "$mode run OK: step $st loss $lo"; return 0; fi
      [ "$st" -gt $STEP ] && { say "$mode run: bad loss $lo at step $st"; return 1; }; fi
    sleep 20; done
  say "$mode run: no step after $STEP within 40 min"; return 1; }
launch new $OUT.s1r16000_save500.log
if wait_ok $OUT.s1r16000_save500.log new; then
  tr '\0' '\n' < /proc/$NEW_PID/cmdline | grep -A1 -- --save-every | tail -1 | grep -qx 500 && say "SAVE500_DONE: --save-every 500, resumed from 16000" || say "WARN: running, but --save-every not 500 in cmdline"
else say "FALLBACK: relaunch the original args"
  [ -n "$NEW_PID" ] && kill -0 $NEW_PID 2>/dev/null && stop_pids $NEW_PID $(ps -eo pid,ppid,args | awk -v t=$NEW_PID '$2 == t && /train_extreme_entry/ {print $1}')
  for i in $(seq 1 24); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 5; done
  NEW_PID=""; launch orig $OUT.s1r16000_save500_fallback.log
  wait_ok $OUT.s1r16000_save500_fallback.log orig && say "FALLBACK_DONE" || say "FALLBACK_FAILED: training NOT running - needs attention"
fi
