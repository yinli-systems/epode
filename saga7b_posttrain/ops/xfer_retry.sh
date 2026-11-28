#!/bin/bash
# rerun the bins whose pass-2 rsync was refused by the new pod's sshd (MaxStartups), connections 3 s apart
X=/opt/saga_loop/xfer; LG=/opt/saga_loop/logs/xfer_newpod.log; DST=root@<POD_IP>
SSH="ssh -i /root/.ssh/xfer_newpod -p <PORT> -c aes128-gcm@openssh.com -o ServerAliveInterval=30 -o ConnectTimeout=30"
B=(); for f in $X/bin_*.txt; do [ "$(tail -1 $f.log2)" = "rc=0" ] || B+=($f); done
echo "$(date -u +%T) retry ${#B[@]} bins: $(for f in "${B[@]}"; do basename $f; done | tr '\n' ' ')" >> $LG
P=(); for f in "${B[@]}"; do ( rsync -a --files-from=$f -e "$SSH" / $DST:/ > $f.log3 2>&1; echo "rc=$?" >> $f.log3 ) & P+=($!); sleep 3; done
for p in "${P[@]}"; do wait $p; done
echo "$(date -u +%T) retry done: $(for f in "${B[@]}"; do echo -n "$(basename $f .txt):$(tail -1 $f.log3) "; done)" >> $LG
