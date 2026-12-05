#!/bin/bash
# switch_at_9000.sh (flagship pod 6zgfv5w12xq9ox; 2026-12-05,).
# Continue-training restart of the 1T run at the step-9000 checkpoint with the two validated changes:
#   router fix  KF_ROUTER_BIAS_MODE=prop KF_ROUTER_BIAS_PROP_LR=1e-3 KF_ROUTER_LR_MULT=0.3 (arm D2 on the single-B300 replay) via the trainer copy
#               code_owner/train_owner_generic_rbias2.py (sha 31b2e4f4..., generated here from the frozen trainer, identical to the tested copy)
#   format data FMT_ROWS=/opt/fd1t/fmt_v4_1/rows.u16 (v4.1, 825M tokens, sha 5202ef44...) at 1 row in FMT_EVERY=250 (0.4%), hash-mapped
# Steps: 1 wait until both step_0009000 shards are complete (sizes = the 8000 shards, staged event logged, stable 20 s);
#        2 stop the running torchrun by exact PID (listed + logged; SIGTERM, then SIGKILL after 180 s only for the verified PIDs);
#        3 relaunch with the ORIGINAL process's exact environment (saved from /proc/2216/environ) and arguments + --resume, only the entry
#          swapped to entry/train_extreme_entry_rbias_fmt.py and the new env added; open-file limit 524288 like the original;
#        4 accept when the new log shows restart_entry + router_bias_mode prop + router_lr_mult 0.3 + fmt_mix_installed and log.jsonl has a
#          finite step_audit after 9000; otherwise (process gone or no new step within 40 min) stop the new run by exact PID and FALL BACK
#          to the original configuration with --resume, so the GPUs never sit idle.
# Log: restart_9000/switch.log. Must be started from a session whose hard open-file limit is >= 524288 (the RunPod proxy session).
set -u
D=/opt/flag_setup/restart_9000; L=$D/switch.log; OUT=/opt/pretrain_next/flagship_1t_run; KL=/opt/flag_setup/KILL_LOG.txt
say(){ echo "$(date -u +%FT%TZ) $*" >> $L; }
ulimit -n 524288 2>/dev/null; [ "$(ulimit -n)" = 524288 ] || { say "ABORT: open-file limit $(ulimit -n) (need 524288; start from the proxy session)"; exit 1; }
TR=/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner/train_owner_generic_rbias2.py; TR_SHA=31b2e4f4e4ea523e0f3016837e68adf4c5f0c4e591aec9a5bef28071c07403e9
EN=$D/entry/train_extreme_entry_rbias_fmt.py; EN_SHA=35bb217e27b91aefb71c91891b487905b159a7bc4468d10b068c8309b8155d9e
FMT=/opt/fd1t/fmt_v4_1/rows.u16; FMT_SHA=5202ef44645ea8fde4e80473f761e1a2a9a5be200a47d7a00a868f5e666d8296
OLD_ENTRY=/opt/pretrain_next/extreme_tp_20261129/code/train_extreme_entry.py
for p in "$TR $TR_SHA" "$EN $EN_SHA" "$FMT $FMT_SHA"; do set -- $p; [ "$(sha256sum $1 | cut -c1-64)" = $2 ] || { say "ABORT: sha mismatch $1"; exit 1; }; done
mapfile -d '' ENV0 < $D/orig_env_torchrun_2216.nul; mapfile -d '' ARG0 < $D/orig_cmdline_torchrun_2216.nul
[ ${#ENV0[@]} -gt 100 ] && [ "${ARG0[4]}" = $OLD_ENTRY ] || { say "ABORT: saved env/cmdline look wrong (${#ENV0[@]} env, arg4 ${ARG0[4]:-})"; exit 1; }
say "START switch_at_9000 pid $$: shas ok, ${#ENV0[@]} env vars, ${#ARG0[@]} args, nofile $(ulimit -n)"
size_of(){ stat -c %s $1 2>/dev/null || echo 0; }
S0=$(size_of $OUT/step_0008000.pt.rank0.pt); S1=$(size_of $OUT/step_0008000.pt.rank1.pt)
# v2 (12-05 01:15Z): complete = both shard files present and > 40 GB, no *.tmp, staged event logged (sizes are NOT required to equal 8000's:
# a few bytes of pickled data state may differ); the caller then requires both sizes unchanged over 30 s
complete9000(){ local a b; a=$(size_of $OUT/step_0009000.pt.rank0.pt); b=$(size_of $OUT/step_0009000.pt.rank1.pt)
  [ $a -gt 40000000000 ] && [ $b -gt 40000000000 ] && ! ls $OUT/step_0009000.pt*.tmp > /dev/null 2>&1 && \
  grep -q '"event": "checkpoint_shards_staged", "step": 9000' $OUT/log.jsonl; }
# 1 wait for the complete step-9000 checkpoint (the old run must stay alive meanwhile)
while ! complete9000; do
  if ! kill -0 2216 2>/dev/null; then say "ABORT: the running trainer (torchrun 2216) is gone before step 9000 was saved; nothing launched"; exit 1; fi
  sleep 10
done
a0=$(size_of $OUT/step_0009000.pt.rank0.pt); b0=$(size_of $OUT/step_0009000.pt.rank1.pt); sleep 30
while ! complete9000 || [ "$(size_of $OUT/step_0009000.pt.rank0.pt)" != $a0 ] || [ "$(size_of $OUT/step_0009000.pt.rank1.pt)" != $b0 ]; do
  say "step 9000 shards still changing (rank0 $a0, rank1 $b0): waiting"; a0=$(size_of $OUT/step_0009000.pt.rank0.pt); b0=$(size_of $OUT/step_0009000.pt.rank1.pt); sleep 30; done
say "step 9000 checkpoint complete (rank0 $a0, rank1 $b0 bytes; 8000 had $S0 / $S1); last step in log: $(grep -o '"step_audit", "step": [0-9]*' $OUT/log.jsonl | tail -1)"
# 2 stop the old run by exact PID
stop_pids(){   # $1 = torchrun pid, rest = worker pids; each verified against the expected command line
  local t=$1; shift; local all="$t $*"
  for p in $all; do ps -o args= -p $p 2>/dev/null | grep -qE "torchrun|train_extreme_entry" || { say "pid $p not a trainer process any more: skip"; all=$(echo $all | sed "s/\b$p\b//"); }; done
  [ -z "$(echo $all)" ] && return 0
  echo "$(date -u +%FT%TZ) SIGTERM torchrun $t (+ workers $*) for the step-9000 continue-training restart [$(ps -o args= -p $t | cut -c1-120)]" >> $KL
  kill -TERM $t 2>/dev/null
  for i in $(seq 1 36); do sleep 5; alive=""; for p in $all; do kill -0 $p 2>/dev/null && alive="$alive $p"; done; [ -z "$alive" ] && return 0; done
  for p in $alive; do ps -o args= -p $p | grep -qE "torchrun|train_extreme_entry" && { echo "$(date -u +%FT%TZ) SIGKILL $p (did not exit 180 s after SIGTERM)" >> $KL; kill -KILL $p; }; done
  sleep 10
}
stop_pids 2216 2232 2233
for i in $(seq 1 24); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 5; done
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { say "ABORT: GPUs still busy after stopping the old run: $(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | tr '\n' ' ')"; exit 1; }
say "old run stopped, GPUs free"
# 3 launch helpers
NEW_PID=""
launch(){   # $1 = mode (new|orig); log file $2
  local mode=$1 log=$2 envs=() args=() e
  for e in "${ENV0[@]}"; do case "$e" in EPIC_QUACK_TILEMAP_OWNER_COUNTER_DIR=*|_=*|OLDPWD=*) ;; *) envs+=("$e");; esac; done
  local qc=$OUT/quack_counts_$(date -u +%Y%m%dT%H%M%SZ); mkdir -p $qc; envs+=("EPIC_QUACK_TILEMAP_OWNER_COUNTER_DIR=$qc")
  args=("${ARG0[@]}")
  if [ $mode = new ]; then
    args[4]=$EN
    envs+=("KF_ROUTER_BIAS_MODE=prop" "KF_ROUTER_BIAS_PROP_LR=1e-3" "KF_ROUTER_LR_MULT=0.3" "RBIAS_TRAINER=$TR" "RBIAS_TRAINER_SHA=$TR_SHA" "FMT_ROWS=$FMT" "FMT_EVERY=250")
  fi
  args+=(--resume)
  cd /opt/keyframe-v12-20261106
  setsid nohup flock -w 600 /opt/pretrain_next/.gpu_lock env -i "${envs[@]}" "${args[@]}" > $log 2>&1 < /dev/null &
  local fl=$! want=$EN; sleep 30
  [ $mode = orig ] && want=$OLD_ENTRY
  NEW_PID=$(ps -eo pid,args | awk -v w=$want '$0 ~ /bin\/torchrun/ && index($0, w) && !/awk/ {print $1}' | head -1)   # v2: by command line, not parent pid
  say "launched $mode: flock $fl torchrun ${NEW_PID:-?} log $log; args[4]=${args[4]}; extra env: $([ $mode = new ] && echo router prop 1e-3 x0.3 + fmt 1/250 || echo none)"
}
# 4 accept or fall back
wait_ok(){   # $1 = log, $2 = mode -> 0 when a finite step_audit after 9000 appears (and for new: all four events), 1 on failure/timeout
  local log=$1 mode=$2 t0=$(date +%s) n0=$(wc -l < $OUT/log.jsonl)
  while [ $(( $(date +%s) - t0 )) -lt 2400 ]; do
    if [ -n "$NEW_PID" ] && ! kill -0 $NEW_PID 2>/dev/null; then say "$mode run exited early: $(grep -E 'Error|error|Traceback|SystemExit' $log | tail -3 | tr '\n' ' ' | cut -c1-400)"; return 1; fi
    s=$(tail -n +$((n0 + 1)) $OUT/log.jsonl | grep -o '"step_audit", "step": [0-9]*, "loss_full": [0-9.eE+-]*' | tail -1)
    if [ -n "$s" ]; then
      st=$(echo "$s" | grep -o 'step": [0-9]*' | grep -o '[0-9]*'); lo=$(echo "$s" | grep -o 'loss_full": [0-9.eE+-]*' | awk '{print $2}')
      if [ "$st" -gt 9000 ] && awk -v l=$lo 'BEGIN{exit !(l > 0 && l < 2.6)}'; then
        if [ $mode = new ]; then
          for ev in '"event": "restart_entry"' '"mode": "prop"' '"event": "router_lr_mult", "mult": 0.3' '"event": "fmt_mix_installed"'; do
            grep -q "$ev" $log $OUT/log.jsonl 2>/dev/null || { say "new run steps but event missing: $ev"; return 1; }
          done
        fi
        say "$mode run OK: step $st loss $lo"; return 0
      fi
      [ "$st" -gt 9000 ] && { say "$mode run: bad loss $lo at step $st"; return 1; }
    fi
    sleep 20
  done
  say "$mode run: no step after 9000 within 40 min"; return 1
}
launch new $OUT.s1r9000.log
if wait_ok $OUT.s1r9000.log new; then
  say "SWITCH_DONE: running with router fix + format data v4.1"
else
  say "FALLBACK: stopping the new run and resuming with the original configuration"
  [ -n "$NEW_PID" ] && kill -0 $NEW_PID 2>/dev/null && stop_pids $NEW_PID $(ps -eo pid,ppid,args | awk -v t=$NEW_PID '$2 == t && /train_extreme_entry/ {print $1}')
  for i in $(seq 1 24); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 5; done
  NEW_PID=""; launch orig $OUT.s1r9000_fallback.log
  wait_ok $OUT.s1r9000_fallback.log orig && say "FALLBACK_DONE: original configuration resumed" || say "FALLBACK_FAILED: training is NOT running - needs attention"
fi
