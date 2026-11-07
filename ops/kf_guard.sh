#!/bin/bash
# Stops only the eval named below when GPU memory gets close to full. Training is never matched.
P='eval_kf12.py'; HARD=255000; SOFT=245000; prev=0; up=0
while true; do
  m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "$m" -gt "$prev" ] && up=$((up+1)) || up=0; prev=$m
  if pgrep -f "$P" >/dev/null && { [ "$m" -ge $HARD ] || { [ "$m" -ge $SOFT ] && [ $up -ge 3 ]; }; }; then
    echo GUARD_STOP $(date -u +%H:%M:%S) mem=$m up=$up; pgrep -af "$P" | cut -c1-90; pkill -9 -f "$P"; sleep 8; echo after=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) train=$(pgrep -fc train_text13); up=0
  fi
  sleep 5
done
