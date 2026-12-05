#!/bin/bash
# switch_monitor.sh: prints one line per event every 10 s:
# new switch.log lines, watchdog ALERTs, step milestones (8900..9000, then each of the first 10 steps after 9000, then every 25 up to 9400),
# key events / errors / tok_s from the new run's stdout, and a heartbeat every 5 min. Never touches the training.
L=/opt/flag_setup/restart_9000/switch.log; W=/opt/flag_setup/watchdog.log; O=/opt/pretrain_next/flagship_1t_run
sl=$(wc -l < $L); wl=$(wc -l < $W); last=0; nl=0; hb=$(date +%s); tk=0
for f in $O.s1r9000.log $O.s1r9000_fallback.log; do [ -f $f ] || true; done
while true; do
  c=$(wc -l < $L); [ $c -gt $sl ] && { tail -n +$((sl + 1)) $L | head -$((c - sl)) | sed 's/^/SWITCH /'; sl=$c; }
  c=$(wc -l < $W); [ $c -gt $wl ] && { tail -n +$((wl + 1)) $W | head -$((c - wl)) | grep ALERT | sed 's/^/WATCHDOG /' | cut -c1-300; wl=$c; }
  s=$(tail -c 4000 $O/log.jsonl | grep -o '"step_audit", "step": [0-9]*, "loss_full": [0-9.eE+-]*, "gnorm_full": [0-9.eE+-]*' | tail -1)
  st=$(echo "$s" | grep -o 'step": [0-9]*' | grep -o '[0-9]*')
  if [ -n "$st" ] && [ "$st" != "$last" ]; then
    if { [ $st -ge 8900 ] && [ $st -le 9000 ] && { [ $((st % 50)) = 0 ] || [ $st -ge 8990 ]; }; } || { [ $st -gt 9000 ] && [ $st -le 9010 ]; } || { [ $st -gt 9010 ] && [ $st -le 9400 ] && [ $((st % 25)) = 0 ]; } || [ $st -lt $last ]; then
      echo "STEP $(date -u +%T) $s"; fi
    last=$st
  fi
  for f in $O.s1r9000.log $O.s1r9000_fallback.log; do
    [ -f $f ] || continue
    c=$(wc -l < $f); k=${f##*.s1r}; eval "p=\${seen_${k//[^a-z0-9]/_}:-0}"
    if [ $c -gt $p ]; then
      tail -n +$((p + 1)) $f | head -$((c - p)) | grep -E 'restart_entry|router_bias_mode|router_lr_mult|fmt_mix_installed|"event": "start"|Traceback|Error|error:|SystemExit|Killed|OutOfMemory|NCCL WARN|nan|refus|mismatch' | head -20 | cut -c1-300 | sed "s/^/RUNLOG[$k] /"
      if [ $tk -lt 6 ]; then t=$(tail -n +$((p + 1)) $f | head -$((c - p)) | grep -o '"tok_s": [0-9.]*' | head -$((6 - tk))); [ -n "$t" ] && { echo "TOKS $(echo $t | tr '\n' ' ')"; tk=$((tk + $(echo "$t" | wc -l))); }; fi
      eval "seen_${k//[^a-z0-9]/_}=$c"
    fi
  done
  if [ $(( $(date +%s) - hb )) -ge 300 ]; then echo "HEARTBEAT $(date -u +%T) step ${st:-?} switch: $(tail -1 $L | cut -c1-90)"; hb=$(date +%s); fi
  sleep 10
done
