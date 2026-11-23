#!/bin/bash
# Pull one file from worker 1 over 8 parallel ssh streams, join, verify the md5. usage: pull.sh <remote path> <local path>
R=$1; L=$2; K=8; O="-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o Compression=no -i $HOME/.ssh/id_ed25519 -p <PORT>"; H=root@<POD_IP>
size=$(ssh $O $H "stat -c %s $R" < /dev/null); md5=$(ssh $O $H "md5sum $R | cut -d' ' -f1" < /dev/null); chunk=$(( (size + K - 1) / K )); t0=$(date +%s)
echo "pulling $size bytes in $K streams"
for i in $(seq 0 $((K - 1))); do ( ssh $O $H "dd if=$R bs=4M iflag=skip_bytes,count_bytes skip=$((i * chunk)) count=$chunk status=none" < /dev/null > "$L.in$i" ) & done; wait
: > "$L.part"; for i in $(seq 0 $((K - 1))); do cat "$L.in$i" >> "$L.part"; done
got=$(md5 -q "$L.part"); [ "$got" = "$md5" ] && mv "$L.part" "$L" && echo "PULL_OK $(stat -f %z "$L") bytes in $(( $(date +%s) - t0 )) s ($(( size / 1048576 / ($(date +%s) - t0 + 1) )) MB/s)" || echo "PULL_FAILED md5 $got != $md5"
