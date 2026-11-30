#!/bin/bash
# rebuild_owner GPU job wrapper: blocks on the shared /opt/pretrain_next/.gpu_lock, refuses if any foreign GPU process
# is running, runs the command with a timeout, logs nvidia-smi at the end. usage: gpu_job.sh LOG TIMEOUT_S CMD...
LOG=$1; TO=$2; shift 2
mkdir -p "$(dirname "$LOG")"
exec 9>>/opt/pretrain_next/.gpu_lock
echo "[$(date -u +%FT%TZ)] waiting lock: $*" >> "$LOG"
flock 9
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
if [ "$busy" != 0 ]; then echo "[$(date -u +%T)] foreign GPU process, refuse" >> "$LOG"; exit 98; fi
echo "[$(date -u +%FT%TZ)] start $*" >> "$LOG"
timeout -k 30 "$TO" "$@" >> "$LOG" 2>&1; rc=$?
echo "[$(date -u +%FT%TZ)] rc=$rc" >> "$LOG"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader >> "$LOG"
exit $rc
