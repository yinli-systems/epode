#!/bin/bash
# Copy pod B's unique, still-needed data to pod A over SSH (same datacenter), never touching B's hung /workspace.
#   B's 65K training-data shard, B's 49K source shards (7B mix + E06/1B/500M mid-training data), E06 model folders.
# Destination on A: /opt/podB/<same path> (A's own data stays untouched). Waits until A accepts the transfer key.
# usage (on B): b2a_copy.sh
cd /opt; A=root@<HOST>; KEY=/root/.ssh/b2a_transfer
SSH="ssh -i $KEY -p <PORT> -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o Compression=no -c aes128-gcm@openssh.com"
until $SSH $A true 2>/dev/null; do sleep 30; done
echo "KEY_OK $(date -u +%T)"; t0=$(date +%s)
SRC="/opt/data17/reels65 /opt/data13 /opt/data14 /opt/data16 /opt/e06soup /opt/e06"
for s in $SRC; do $SSH $A "mkdir -p /opt/podB$s"; done
# loose top-level files of each root (e.g. 47K tiny dedup masks) in ONE rsync each, then one rsync per data directory,
# 12 in parallel (one SSH handshake per directory, not per file)
for s in $SRC; do rsync -a --partial -e "$SSH" --exclude='*/' "$s/" "$A:/opt/podB$s/" >> /opt/b2a_copy.rsync.log 2>&1 || echo "RSYNC_FAIL top-level $s" >> /opt/b2a_copy.fail; done
echo "TOPLEVEL_DONE $(date -u +%T)"
for s in $SRC; do find $s -mindepth 1 -maxdepth 1 -type d; done | xargs -P 12 -I{} sh -c '
  d="{}"; p=$(dirname "$d")
  rsync -a --partial -e "'"$SSH"'" "$d" "'"$A"':/opt/podB$p/" >> /opt/b2a_copy.rsync.log 2>&1 || echo "RSYNC_FAIL $d" >> /opt/b2a_copy.fail'
dt=$(( $(date +%s) - t0 ))
src_bytes=$(du -sb $SRC | awk '{s+=$1} END {print s}')
dst_bytes=$($SSH $A "du -sb /opt/podB | cut -f1")
echo "COPY_DONE in ${dt}s  src ${src_bytes}  dst ${dst_bytes}  failures $(cat /opt/b2a_copy.fail 2>/dev/null | wc -l)"
