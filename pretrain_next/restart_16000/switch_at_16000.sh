#!/bin/bash
# switch_at_16000.sh.
# Continue-training restart of the 1T run at the step-16000 checkpoint with ONE change: --mix = restart batch 1 (MIX file, sha checked):
#   + zh_ency_c000 0.065% (Chinese encyclopedia), en_books_c000 0.042% (Wikibooks + Wikivoyage), code_prob_c000 0.005% (CodeContests +
#     Rosetta), [qform_c000 0.031% if proxy QF2 passed], bench_train_c000 removed; taken proportionally from zh_c* / nemohq_c* / code_c000.
#   Entry, router fix, format data (FMT_ROWS) and the whole environment stay exactly as running now (saved from /proc/<torchrun>).
# Same protocol as restart_9000/switch_at_9000.sh and the 14000 draft:
#   0 prerequisites: every NEW chunk of the mix present in reels_s1 with CHUNK.json + parts + fix_blockers/qa/<chunk>.pass; mix sha; nofile
#   1 save the running torchrun's exact environ + cmdline; wait for complete step-16000 shards (stable 30 s)
#   2 stop the running torchrun + its 2 workers by exact PID (cmdline verified, KILL_LOG)
#   3 relaunch with the saved env + args, only args[10] (--mix) replaced, --resume kept
#   4 accept on a finite step_audit after 16000 and the new chunk names in the run log within 40 min; otherwise stop it (exact PID) and
#     FALL BACK to the saved original args (old mix) with --resume, so the GPUs never sit idle.
# Log: /opt/flag_setup/restart_16000/switch.log
set -u
D=/opt/flag_setup/restart_16000; mkdir -p $D; L=$D/switch.log; OUT=/opt/pretrain_next/flagship_1t_run; KL=/opt/flag_setup/KILL_LOG.txt
say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
ulimit -n 524288 2>/dev/null; [ "$(ulimit -n)" = 524288 ] || { say "ABORT: open-file limit $(ulimit -n)"; exit 1; }
STEP=${STEP:-16000}; S7=$(printf %07d $STEP); MIX=${MIX:?set MIX}; MIX_SHA=${MIX_SHA:?set MIX_SHA}
[ "$(sha256sum $MIX | cut -c1-64)" = $MIX_SHA ] || { say "ABORT: mix sha mismatch"; exit 1; }
NEWC=$(tr ',' '\n' < $MIX | cut -d= -f1 | grep -E "^(zh_ency|en_books|code_prob|qform|math_en|zh_math)_c")   # 22:10 Dubai: + math batch chunks
for c in $NEWC; do C=/opt/fd1t/reels_s1/$c
  [ -f $C/CHUNK.json ] && [ $(ls $C/part-*.u16 2>/dev/null | wc -l) -ge 1 ] && [ -f /opt/fd1t/fix_blockers/qa/$c.pass ] || { say "ABORT: $C or its qa pass missing"; exit 1; }; done
for c in $(tr ',' '\n' < $MIX | cut -d= -f1); do [ -f /opt/fd1t/reels_s1/$c/CHUNK.json ] || { say "ABORT: mix chunk $c not in reels_s1"; exit 1; }; done
T=$(ps -eo pid,args | awk '$2 ~ /bin\/torchrun$/ || ($2 ~ /python$/ && $3 ~ /bin\/torchrun$/) {print $1}' | head -1)
[ -n "$T" ] && tr '\0' '\n' < /proc/$T/cmdline | grep -q train_extreme_entry_rbias_fmt.py || { say "ABORT: running torchrun not found ($T)"; exit 1; }
W=$(ps -eo pid,ppid,args | awk -v t=$T '$2 == t && /train_extreme_entry/ {print $1}' | tr '\n' ' ')
cp /proc/$T/environ $D/orig_env_torchrun_$T.nul; cp /proc/$T/cmdline $D/orig_cmdline_torchrun_$T.nul
mapfile -d '' ENV0 < $D/orig_env_torchrun_$T.nul; mapfile -d '' ARG0 < $D/orig_cmdline_torchrun_$T.nul
[ "${ARG0[9]}" = --mix ] && [ "${ARG0[36]:-}" = --resume ] || { say "ABORT: unexpected cmdline layout (arg9=${ARG0[9]} arg36=${ARG0[36]:-})"; exit 1; }
say "START pid $$: torchrun $T workers [$W], ${#ENV0[@]} env, ${#ARG0[@]} args, new mix $(tr ',' '\n' < $MIX | wc -l) chunks"
size_of(){ stat -c %s $1 2>/dev/null || echo 0; }
complete(){ local a b; a=$(size_of $OUT/step_$S7.pt.rank0.pt); b=$(size_of $OUT/step_$S7.pt.rank1.pt)
  [ $a -gt 40000000000 ] && [ $b -gt 40000000000 ] && ! ls $OUT/step_$S7.pt*.tmp > /dev/null 2>&1 && \
  grep -q "\"event\": \"checkpoint_shards_staged\", \"step\": $STEP" $OUT/log.jsonl; }
while ! complete; do kill -0 $T 2>/dev/null || { say "ABORT: trainer gone before step $STEP; nothing launched"; exit 1; }; sleep 10; done
a0=$(size_of $OUT/step_$S7.pt.rank0.pt); b0=$(size_of $OUT/step_$S7.pt.rank1.pt); sleep 30
while ! complete || [ "$(size_of $OUT/step_$S7.pt.rank0.pt)" != $a0 ] || [ "$(size_of $OUT/step_$S7.pt.rank1.pt)" != $b0 ]; do
  a0=$(size_of $OUT/step_$S7.pt.rank0.pt); b0=$(size_of $OUT/step_$S7.pt.rank1.pt); sleep 30; done
say "step $STEP checkpoint complete ($a0 / $b0 bytes)"
stop_pids(){ local t=$1; shift; local all="$t $*"
  for p in $all; do ps -o args= -p $p 2>/dev/null | grep -qE "torchrun|train_extreme_entry" || all=$(echo $all | sed "s/\b$p\b//"); done
  [ -z "$(echo $all)" ] && return 0
  echo "$(date -u +%FT%TZ) SIGTERM torchrun $t (+ workers $*) for the step-$STEP mix switch (restart batch 1) [$(ps -o args= -p $t | cut -c1-120)]" >> $KL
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
  args=("${ARG0[@]}"); [ $mode = new ] && args[10]=$(cat $MIX | tr -d '\n')
  cd /opt/keyframe-v12-20261106
  setsid nohup flock -w 600 /opt/pretrain_next/.gpu_lock env -i "${envs[@]}" "${args[@]}" > $log 2>&1 < /dev/null &
  sleep 30; NEW_PID=$(ps -eo pid,args | awk '$0 ~ /bin\/torchrun/ && /train_extreme_entry_rbias_fmt/ && !/flock/ && !/awk/ {print $1}' | head -1)
  say "launched $mode: torchrun ${NEW_PID:-?} log $log"; }
wait_ok(){ local log=$1 mode=$2 t0=$(date +%s) n0=$(wc -l < $OUT/log.jsonl)
  while [ $(( $(date +%s) - t0 )) -lt 2400 ]; do
    if [ -n "$NEW_PID" ] && ! kill -0 $NEW_PID 2>/dev/null; then say "$mode run exited early: $(grep -E 'Error|Traceback' $log | tail -3 | tr '\n' ' ' | cut -c1-400)"; return 1; fi
    s=$(tail -n +$((n0 + 1)) $OUT/log.jsonl | grep -o '"step_audit", "step": [0-9]*, "loss_full": [0-9.eE+-]*' | tail -1)
    if [ -n "$s" ]; then st=$(echo "$s" | grep -o 'step": [0-9]*' | grep -o '[0-9]*$'); lo=$(echo "$s" | awk '{print $NF}')
      if [ "$st" -gt $STEP ] && awk -v l=$lo 'BEGIN{exit !(l > 0 && l < 2.6)}'; then
        [ $mode = new ] && ! grep -q zh_ency_c000 $log $OUT/log.jsonl 2>/dev/null && { say "new run steps but zh_ency_c000 not in its mix log"; return 1; }
        say "$mode run OK: step $st loss $lo"; return 0; fi
      [ "$st" -gt $STEP ] && { say "$mode run: bad loss $lo at step $st"; return 1; }; fi
    sleep 20; done
  say "$mode run: no step after $STEP within 40 min"; return 1; }
launch new $OUT.s1r$STEP.log
if wait_ok $OUT.s1r$STEP.log new; then say "SWITCH_DONE: restart batch 1 in the mix ($NEWC)"
else say "FALLBACK: back to the previous mix"
  [ -n "$NEW_PID" ] && kill -0 $NEW_PID 2>/dev/null && stop_pids $NEW_PID $(ps -eo pid,ppid,args | awk -v t=$NEW_PID '$2 == t && /train_extreme_entry/ {print $1}')
  for i in $(seq 1 24); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 5; done
  NEW_PID=""; launch orig $OUT.s1r${STEP}_fallback.log
  wait_ok $OUT.s1r${STEP}_fallback.log orig && say "FALLBACK_DONE" || say "FALLBACK_FAILED: training NOT running - needs attention"
fi
