#!/bin/bash
# epic15a19 proxy queue: JOBFILE lines "ROUND NAME CFG LR STEPS DECAY STOP [VAR=VAL..]"; one round (<=4 jobs, 2 per GPU) per GPU lock.
# Segments already done (logs/px_done.txt) are skipped. Foreign GPU process -> release lock, wait 3 min.
W=/opt/pretrain_next/epic15a19_20261129; cd $W
mapfile -t LINES < <(grep -v '^\s*#' "$1" | grep -v '^\s*$')
i=0
while [ $i -lt ${#LINES[@]} ]; do
  read -r RND _ <<< "${LINES[$i]}"; JOBS=()
  while [ $i -lt ${#LINES[@]} ]; do read -r r _ <<< "${LINES[$i]}"; [ "$r" = "$RND" ] || break; JOBS+=("${LINES[$i]}"); i=$((i+1)); done
  TRIES=0
  while true; do
    TODO=()
    for j in "${JOBS[@]}"; do read -r _ NAME CFG LR STEPS DECAY STOP EXTRA <<< "$j"
      grep -q "PX_DONE_SEG $NAME $STOP\$" logs/px_done.txt 2>/dev/null && continue; TODO+=("$j"); done
    [ ${#TODO[@]} -eq 0 ] && break
    echo "$(date -u +%FT%TZ) wait-lock round $RND (${#TODO[@]} jobs)"
    flock /opt/pretrain_next/.gpu_lock bash -c '
      W=/opt/pretrain_next/epic15a19_20261129; cd $W
      nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader > logs/round_'"$RND"'.gpucheck
      if [ -s logs/round_'"$RND"'.gpucheck ]; then echo "$(date -u +%FT%TZ) foreign GPU process, releasing"; exit 3; fi
      echo "$(date -u +%FT%TZ) got-lock round '"$RND"' [epic15a19 proxies]"
      nvidia-smi --query-gpu=timestamp,index,power.draw,memory.used,utilization.gpu --format=csv,noheader -lms 5000 > logs/round_'"$RND"'.power.csv 2>&1 & SP=$!
      CORESET=(0-15 32-47 16-31 48-63); s=0; PIDS=""
      while read -r line; do
        read -r _ NAME CFG LR STEPS DECAY STOP EXTRA <<< "$line"; g=$((s%2))
        ( CORES=${CORESET[$s]} timeout 1800 bash code/run_proxy.sh $NAME $g $CFG $LR $STEPS $DECAY $STOP $EXTRA
          last=$(grep -o "\"step\": [0-9]*" runs/$NAME/log.jsonl 2>/dev/null | tail -1 | grep -o "[0-9]*$")
          if [ "${last:-0}" -ge "$STOP" ]; then echo "PX_DONE_SEG $NAME $STOP" >> logs/px_done.txt; echo "$(date -u +%FT%TZ) done $NAME@$STOP"; else echo "$(date -u +%FT%TZ) INCOMPLETE $NAME last=$last stop=$STOP"; fi ) &
        PIDS="$PIDS $!"; s=$((s+1))
      done <<< "$(printf "%s\n" "$@")"
      wait $PIDS; kill $SP
      echo "$(date -u +%FT%TZ) release round '"$RND"'"' _ "${TODO[@]}"
    rc=$?
    if [ $rc -eq 3 ]; then sleep 180; continue; fi
    TRIES=$((TRIES+1)); [ $TRIES -ge 2 ] && break
  done
done
echo "$(date -u +%FT%TZ) QUEUE_DONE $1"
