#!/bin/bash
# Copy /opt/anatomy and every /opt/frame-studio* from pod M to the new pod's local disk.
# Runs on pod M inside an `ssh -A` session from the Mac (uses the forwarded agent; no key is created or copied).
# 8 parallel rsync streams, aes128-gcm, no compression, resumable (--partial). Then verifies each item by file count + bytes on both sides.
set -u
DST=/opt/podm_xfer_20261129
L=/opt/podm_backup/xfer; mkdir -p $L
SSHC="ssh -o StrictHostKeyChecking=no -o Compression=no -o ServerAliveInterval=30 -c aes128-gcm@openssh.com -p <PORT>"
H=root@${POD_IP}
LIST=$L/items.txt; : > $LIST
for d in /opt/anatomy/* /opt/anatomy/.[!.]*; do [ -e "$d" ] && echo "$d" >> $LIST; done
for d in /opt/frame-studio/* /opt/frame-studio/.[!.]*; do [ -e "$d" ] && echo "$d" >> $LIST; done
for d in /opt/frame-studio-*; do echo "$d" >> $LIST; done
# biggest first so the long ones start early
xargs -a $LIST -d '\n' du -sb 2>/dev/null | sort -rn | cut -f2- > $L/items_sorted.txt
$SSHC $H "mkdir -p $DST/opt/anatomy $DST/opt/frame-studio"
echo "ITEMS $(wc -l < $L/items_sorted.txt) $(date -u +%FT%TZ)"
copy(){ s="$1"; t="$DST$s"
  for i in 1 2 3; do
    if [ -d "$s" ] && [ ! -L "$s" ]; then rsync -a --partial --inplace -e "$SSHC" "$s/" "$H:$t/" && break
    else rsync -a --partial --inplace -e "$SSHC" "$s" "$H:$t" && break; fi
    sleep 10; done
  a="$(find "$s" -type f | wc -l)/$(du -sb --apparent-size "$s" | cut -f1)"
  b="$($SSHC $H "find '$t' -type f | wc -l")/$($SSHC $H "du -sb --apparent-size '$t' | cut -f1")"
  [ "$a" = "$b" ] && echo "OK $s $a $(date -u +%T)" || echo "MISMATCH $s src=$a dst=$b"; }
export -f copy; export DST SSHC H
xargs -a $L/items_sorted.txt -d '\n' -P 8 -I{} bash -c 'sleep $((RANDOM % 4)); copy "$@"' _ {} > $L/result.txt 2> $L/errors.txt
echo "OK $(grep -c ^OK $L/result.txt) MISMATCH $(grep -c ^MISMATCH $L/result.txt) $(date -u +%FT%TZ)"
grep -q ^MISMATCH $L/result.txt && echo XFER_HAS_MISMATCH || echo XFER_DONE
