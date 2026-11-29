#!/bin/bash
# v2 of the pod M -> new pod copy. Per-connection speed is the bottleneck (~14 MB/s per ssh stream;
# total rose 114 -> 281 MB/s with more streams), so: every file >= 32 MiB gets its own rsync (24 in parallel, biggest first),
# and the rest go per top-level item with --max-size (6 in parallel). Already-copied files are skipped by rsync's size+mtime check.
set -u
DST=/opt/podm_xfer_20261129; L=/opt/podm_backup/xfer; mkdir -p $L
SSHC="ssh -o StrictHostKeyChecking=no -o Compression=no -o ServerAliveInterval=30 -c aes128-gcm@openssh.com -p <PORT>"
H=root@${POD_IP}
export DST SSHC H
find /opt/anatomy /opt/frame-studio* -type f -size +32M -printf "%s\t%p\n" 2>/dev/null | sort -rn | cut -f2- > $L/big.txt
echo "BIG $(wc -l < $L/big.txt) $(date -u +%FT%TZ)"
big(){ f="$1"; for i in 1 2 3; do rsync -a --partial --inplace -R -e "$SSHC" "$f" "$H:$DST/" && { echo "OK $f"; return; }; sleep 5; done; echo "FAIL $f"; }
small(){ s="$1"; for i in 1 2 3; do rsync -a --partial --inplace -R --max-size=32m -e "$SSHC" "$s" "$H:$DST/" && { echo "OK $s"; return; }; sleep 5; done; echo "FAIL $s"; }
export -f big small
( xargs -a $L/big.txt -d '\n' -P 24 -I{} bash -c 'sleep $((RANDOM % 6)); big "$@"' _ {} > $L/big_result.txt 2> $L/big_err.txt ) &
sleep 10
( xargs -a $L/items_sorted.txt -d '\n' -P 6 -I{} bash -c 'sleep $((RANDOM % 4)); small "$@"' _ {} > $L/small_result.txt 2> $L/small_err.txt ) &
wait
echo "COPY_DONE big_ok=$(grep -c ^OK $L/big_result.txt) big_fail=$(grep -c ^FAIL $L/big_result.txt) small_ok=$(grep -c ^OK $L/small_result.txt) small_fail=$(grep -c ^FAIL $L/small_result.txt) $(date -u +%FT%TZ)"
# verify each top-level item: file count + apparent bytes on both sides
: > $L/verify.txt
while read s; do a="$(find "$s" -type f | wc -l)/$(du -sb --apparent-size "$s" | cut -f1)"
  b="$($SSHC $H "find '$DST$s' -type f | wc -l; du -sb --apparent-size '$DST$s' | cut -f1" | paste -sd/)"
  [ "$a" = "$b" ] && echo "OK $s $a" >> $L/verify.txt || echo "MISMATCH $s src=$a dst=$b" >> $L/verify.txt; done < $L/items_sorted.txt
echo "VERIFY ok=$(grep -c ^OK $L/verify.txt) mismatch=$(grep -c ^MISMATCH $L/verify.txt) $(date -u +%FT%TZ)"
grep -q ^MISMATCH $L/verify.txt && echo XFER_HAS_MISMATCH || echo XFER_DONE
