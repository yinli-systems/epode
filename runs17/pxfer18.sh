#!/bin/bash
# Copies one large file to another host over N parallel ssh streams: each stream sends one byte range (dd skip/seek,
# conv=notrunc into the same destination file), so a link that gives ~12 MB/s per TCP stream gives ~N x that. Then the
# destination's sha256 is compared with this side's. Needs ssh access to the destination from this host (e.g. ssh -A).
# usage: pxfer18.sh <file> <user@host> <port> <dest_file> [streams=8] [sha256 of file, if already known]
F=$1; H=$2; P=$3; D=$4; N=${5:-8}; SUM=${6:-}
S="ssh -o BatchMode=yes -o Compression=no -o ServerAliveInterval=20 -o ServerAliveCountMax=6 -p $P $H"
size=$(stat -c %s "$F"); bs=$((16 << 20)); blocks=$(( (size + bs - 1) / bs )); per=$(( (blocks + N - 1) / N ))
$S "mkdir -p \"$(dirname "$D")\" && truncate -s $size \"$D\"" || exit 2
t0=$(date +%s); pids=""
for i in $(seq 0 $((N - 1))); do
  dd if="$F" bs=$bs skip=$((i * per)) count=$per iflag=fullblock status=none | \
    $S "dd of=\"$D\" bs=$bs seek=$((i * per)) conv=notrunc iflag=fullblock status=none" & pids="$pids $!"
done
fail=0; for p in $pids; do wait $p || fail=$((fail + 1)); done
t1=$(date +%s); echo "PXFER sent $size bytes in $((t1 - t0)) s ($(( size / 1000000 / (t1 - t0 + 1) )) MB/s), failed streams: $fail"
[ -z "$SUM" ] && SUM=$(sha256sum "$F" | cut -d' ' -f1)
REMOTE=$($S "sha256sum \"$D\" | cut -d' ' -f1")
if [ "$SUM" = "$REMOTE" ] && [ $fail = 0 ]; then echo "PXFER_OK sha256 $SUM"; else echo "PXFER_BAD local $SUM remote $REMOTE"; exit 1; fi
