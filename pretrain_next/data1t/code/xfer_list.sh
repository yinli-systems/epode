#!/bin/bash
# ON Epode inside ssh -A: copy every /workspace-relative path in LIST to new pod in_ws/ (<=4 /workspace readers, 2 ssh masters).
L=$1; LOG=/opt/pretrain_next/data1t/logs/xfer; mkdir -p $LOG
timeout 10 head -c 1M /workspace/epode_data_curated_20261129/INDEX_zh.md > /dev/null || { echo "workspace probe failed"; exit 1; }
O="-o StrictHostKeyChecking=no -p <PORT> -c aes128-gcm@openssh.com -o Compression=no -o ServerAliveInterval=30"
for i in 0 1; do ssh $O -M -S /tmp/d1t_cm_$$_$i -fN root@${POD_IP}; sleep 1; done
export O LOG PP=$$
send() { i=$((RANDOM % 2)); rsync -a --partial --timeout=300 -R -e "ssh -S /tmp/d1t_cm_${PP}_$i $O" "$1" root@${POD_IP}:/opt/pretrain_next/data1t/in_ws/ >> $LOG/rsync2.log 2>&1 && echo "$1" >> $LOG/done2.log || echo "FAIL $1" >> $LOG/fail2.log; }
export -f send
cd /workspace; xargs -P4 -I{} bash -c 'send ./{}' < $L
for i in 0 1; do ssh -S /tmp/d1t_cm_$$_$i -O exit root@${POD_IP}; done; echo XFER2DONE
