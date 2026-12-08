#!/bin/bash
# arch 工作线的代理实验队列（第 2 版）。队列文件每行："ROUND NAME CFG LR STEPS DECAY STOP [VAR=VAL ...]"（# 开头是注释）。
# 同一个 ROUND 的任务（最多 4 个）在一次 GPU 锁里并行：第 1/2 个任务用 GPU 0/1，第 3/4 个任务也用 GPU 0/1（每张卡并行两个代理，各 16 核）。
# 每个任务 timeout 1800 s（≤30 分钟）；跑完放锁、睡 45 s，让吞吐线 / 其他线插进来。
# 拿到锁以后如果 GPU 上有不认识的进程（nvidia-smi 有 compute app），立刻放锁、等 3 分钟再试，不和别人抢。
# 已完成（logs/done.txt 里有 "ARCH_DONE_SEG NAME STOP"）的段跳过，所以队列可以反复启动、续跑。
# usage: setsid nohup bash queue_proxy2.sh JOBFILE > logs/queue2_<tag>.out 2>&1 < /dev/null &
A=/opt/pretrain_next/arch; cd $A
mapfile -t LINES < <(grep -v '^\s*#' "$1" | grep -v '^\s*$')
i=0
while [ $i -lt ${#LINES[@]} ]; do
  read -r RND _ <<< "${LINES[$i]}"; JOBS=()
  while [ $i -lt ${#LINES[@]} ]; do read -r r _ <<< "${LINES[$i]}"; [ "$r" = "$RND" ] || break; JOBS+=("${LINES[$i]}"); i=$((i+1)); done
  TRIES=0
  while true; do
    TODO=()
    for j in "${JOBS[@]}"; do read -r _ NAME CFG LR STEPS DECAY STOP EXTRA <<< "$j"
      grep -q "ARCH_DONE_SEG $NAME $STOP\$" logs/done.txt 2>/dev/null && continue; TODO+=("$j"); done
    [ ${#TODO[@]} -eq 0 ] && break
    echo "$(date -u +%FT%TZ) wait-lock round $RND (${#TODO[@]} jobs)"
    flock /opt/pretrain_next/.gpu_lock bash -c '
      A=/opt/pretrain_next/arch; cd $A
      nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader > logs/round_'"$RND"'.gpucheck
      if [ -s logs/round_'"$RND"'.gpucheck ]; then echo "$(date -u +%FT%TZ) foreign GPU process, releasing: $(tr "\n" " " < logs/round_'"$RND"'.gpucheck)"; exit 3; fi
      echo "$(date -u +%FT%TZ) got-lock round '"$RND"' [arch workstream, proxies]"
      CORESET=(0-15 32-47 16-31 48-63); s=0; PIDS=""
      while read -r line; do
        read -r _ NAME CFG LR STEPS DECAY STOP EXTRA <<< "$line"; g=$((s%2))
        ( CORES=${CORESET[$s]} timeout 1800 bash run_proxy2.sh $NAME $g $CFG $LR $STEPS $DECAY $STOP $EXTRA
          last=$(grep -o "\"step\": [0-9]*" runs/$NAME/log.jsonl 2>/dev/null | tail -1 | grep -o "[0-9]*$")
          if [ "${last:-0}" -ge "$STOP" ]; then echo "ARCH_DONE_SEG $NAME $STOP" >> logs/done.txt; echo "$(date -u +%FT%TZ) done $NAME@$STOP"; else echo "$(date -u +%FT%TZ) INCOMPLETE $NAME last=$last stop=$STOP"; fi ) &
        PIDS="$PIDS $!"; s=$((s+1))
      done <<< "$(printf "%s\n" "$@")"
      wait $PIDS
      echo "$(date -u +%FT%TZ) release round '"$RND"'"' _ "${TODO[@]}"
    rc=$?
    if [ $rc -eq 3 ]; then sleep 180; continue; fi
    sleep 45
    # retry INCOMPLETE segments once more (resume from checkpoint), then move on
    TRIES=$((TRIES+1)); [ $TRIES -ge 3 ] && break
  done
done
echo "$(date -u +%FT%TZ) QUEUE_DONE $1"
