#!/bin/bash
# arch 工作线的代理实验队列。队列文件每行一个任务："ROUND NAME CFG LR STEPS DECAY STOP [VAR=VAL ...]"（# 开头是注释）。
# 同一个 ROUND 的任务（最多 2 个）在一次 GPU 锁里并行跑，分别用 GPU 0 / 1；每个任务 timeout 1800 s（≤30 分钟），跑完放锁，
# 让吞吐工作线插进来。已完成（日志里有 "ARCH_DONE_SEG NAME STOP"）的段跳过，所以队列可以反复启动、续跑。
# usage: setsid nohup bash queue_proxy.sh JOBFILE > logs/queue_<tag>.out 2>&1 < /dev/null &
A=/opt/pretrain_next/arch; cd $A
mapfile -t LINES < <(grep -v '^\s*#' "$1" | grep -v '^\s*$')
i=0
while [ $i -lt ${#LINES[@]} ]; do
  read -r RND _ <<< "${LINES[$i]}"; JOBS=()
  while [ $i -lt ${#LINES[@]} ]; do read -r r _ <<< "${LINES[$i]}"; [ "$r" = "$RND" ] || break; JOBS+=("${LINES[$i]}"); i=$((i+1)); done
  TODO=()
  for j in "${JOBS[@]}"; do read -r _ NAME CFG LR STEPS DECAY STOP EXTRA <<< "$j"
    grep -q "ARCH_DONE_SEG $NAME $STOP" logs/done.txt 2>/dev/null && { echo "skip $NAME@$STOP"; continue; }; TODO+=("$j"); done
  [ ${#TODO[@]} -eq 0 ] && continue
  echo "$(date -u +%FT%TZ) wait-lock round $RND (${#TODO[@]} jobs)"
  flock /opt/pretrain_next/.gpu_lock bash -c '
    A=/opt/pretrain_next/arch; cd $A
    echo "$(date -u +%FT%TZ) got-lock round '"$RND"' [arch workstream]"
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader > logs/round_'"$RND"'.gpucheck
    [ -s logs/round_'"$RND"'.gpucheck ] && echo "WARNING foreign GPU process at round start: $(cat logs/round_'"$RND"'.gpucheck | tr "\n" " ")"
    g=0; PIDS=""
    while read -r line; do
      read -r _ NAME CFG LR STEPS DECAY STOP EXTRA <<< "$line"
      ( timeout 1800 bash run_proxy.sh $NAME $g $CFG $LR $STEPS $DECAY $STOP $EXTRA
        last=$(grep -o "\"step\": [0-9]*" runs/$NAME/log.jsonl 2>/dev/null | tail -1 | grep -o "[0-9]*$")
        if [ "${last:-0}" -ge "$STOP" ]; then echo "ARCH_DONE_SEG $NAME $STOP" >> logs/done.txt; echo "$(date -u +%FT%TZ) done $NAME@$STOP"; else echo "$(date -u +%FT%TZ) INCOMPLETE $NAME last=$last stop=$STOP"; fi ) &
      PIDS="$PIDS $!"; g=$((g+1))
    done <<< "$(printf "%s\n" "$@")"
    wait $PIDS
    echo "$(date -u +%FT%TZ) release round '"$RND"'"' _ "${TODO[@]}"
  sleep 20
done
echo "$(date -u +%FT%TZ) QUEUE_DONE $1"
