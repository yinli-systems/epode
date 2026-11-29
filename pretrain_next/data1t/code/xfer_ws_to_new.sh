#!/bin/bash
# runs ON the Epode pod inside an ssh -A session: copy /workspace inputs + local decoded text to new pod /opt/pretrain_next/data1t/in_ws.
# /workspace readers <= 4 (xargs -P4); local-disk sends in a separate pool of 8. Resumable (rsync skips complete files).
cd /opt/pretrain_next/data1t; mkdir -p logs/xfer
CM=/tmp/data1t_cm_$$; ssh -o StrictHostKeyChecking=no -p <PORT> -c aes128-gcm@openssh.com -o Compression=no -o ServerAliveInterval=30 -M -S $CM -fN root@${POD_IP}
E="ssh -S $CM -o StrictHostKeyChecking=no -p <PORT> -c aes128-gcm@openssh.com -o Compression=no"   # multiplexed: no sshd connection bursts
DST=root@${POD_IP}:/opt/pretrain_next/data1t/in_ws
send() { rsync -a --partial --timeout=300 -R -e "$E" "$1" "$DST/" >> /opt/pretrain_next/data1t/logs/xfer/rsync.log 2>&1 || echo "FAIL $1" >> /opt/pretrain_next/data1t/logs/xfer/fail.log; echo "$1" >> /opt/pretrain_next/data1t/logs/xfer/done.log; }
export -f send; export E DST
# local decoded curated text (not /workspace)
( cd /opt/pretrain_next/data1t && find text/curated -name "*.jsonl.zst" | xargs -P8 -I{} bash -c 'send ./{}' ) &
timeout 10 head -c 1M /workspace/epode_data_curated_20261129/INDEX_zh.md > /dev/null || { echo "workspace probe failed"; exit 1; }
cd /workspace
{ find saga_foundation_100b_20261126/candidates -name documents.jsonl.gz -o -name CANDIDATE_SHARD.json
  find epode_data_curated_20261129 -path "*reels_*" -prune -o -type f -print
  find saga_foundation_100b_20261126/raw -type f; } > /opt/pretrain_next/data1t/logs/xfer/list.txt
xargs -P4 -I{} bash -c 'send ./{}' < /opt/pretrain_next/data1t/logs/xfer/list.txt
wait; ssh -S $CM -O exit root@${POD_IP}; echo XFERDONE
