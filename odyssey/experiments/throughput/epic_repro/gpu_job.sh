#!/bin/bash
# 吞吐工作线的 GPU 任务包装：拿 /opt/pretrain_next/.gpu_lock（阻塞等），确认 GPU 上没有别的进程、没有 epic_* 进程在跑，
# 再执行命令（带超时），结束时记录 nvidia-smi。用法: gpu_job.sh <日志文件> <超时秒> <命令...>
LOG=$1; TO=$2; shift 2
mkdir -p "$(dirname "$LOG")"
exec 9>>/opt/pretrain_next/.gpu_lock
echo "[$(date -u +%T)] waiting lock: $*" >> "$LOG"
flock 9
for i in $(seq 1 60); do
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  epic=$(ps -eo pid,args | grep -v grep | grep -c '/opt/pretrain_next/epic_.*\(torchrun\|train_\)' || true)
  [ "$busy" = 0 ] && [ "$epic" = 0 ] && break
  echo "[$(date -u +%T)] GPU busy=$busy epic=$epic, wait" >> "$LOG"; sleep 20
done
echo "[$(date -u +%T)] start (bench 吞吐工作线) $*" >> "$LOG"
timeout -k 30 "$TO" "$@" >> "$LOG" 2>&1; rc=$?
echo "[$(date -u +%T)] rc=$rc" >> "$LOG"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader >> "$LOG"
flock -u 9
exit $rc
