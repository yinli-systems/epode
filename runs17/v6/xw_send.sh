#!/bin/bash
# usage: xw_send.sh <file> <host> <port> [streams=8] [directory=/opt/t18/xw] [peer directory=same]
# Sends one file to the peer pod over several ssh streams (the caller forwards its ssh agent; no key is stored here).
# The peer gets <file>.in<i> pieces, joins them to <file>.part, checks the md5 and only then renames to <file>.
f=$1; H=$2; P=$3; K=${4:-8}; X=${5:-/opt/t18/xw}; Y=${6:-$X}; cd $X || exit 1
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30 -p $P root@$H"
t0=$(date +%s); size=$(stat -c %s $f); chunk=$(( (size + K - 1) / K ))
$SSH "mkdir -p $Y; [ ! -e $Y/$f ]" || { echo "XW_SEND $f: the peer already has it"; exit 0; }
for i in $(seq 0 $((K - 1))); do
  ( dd if=$f bs=4M iflag=skip_bytes,count_bytes skip=$((i * chunk)) count=$chunk status=none | $SSH "cat > $Y/$f.in$i" ) &
  sleep 1
done; wait
m=$(md5sum $f | cut -d' ' -f1); parts=$(for i in $(seq 0 $((K - 1))); do printf '%s ' "$f.in$i"; done)
$SSH "cd $Y && cat $parts > $f.part && rm -f $parts && [ \"\$(md5sum $f.part | cut -d' ' -f1)\" = $m ] && mv $f.part $f && echo XW_SEND_OK $f $size bytes $(( $(date +%s) - t0 )) s before the check || echo XW_SEND_FAILED $f"
