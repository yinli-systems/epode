#!/bin/bash
# push a local file to the new pod through p_new2.sh (base64 chunks of 60 KB). usage: push_newpod.sh LOCAL REMOTE
set -e
L=$1; R=$2; T=$(dirname $0)/../tools/p_new2.sh
B=$(mktemp); base64 < "$L" | tr -d '\n' > $B
SZ=$(wc -c < $B); N=0
$T "mkdir -p $(dirname $R); : > $R.b64"
while [ $((N*60000)) -lt $SZ ]; do
  C=$(dd if=$B bs=60000 skip=$N count=1 2>/dev/null)
  $T "printf %s '$C' >> $R.b64" ; N=$((N+1))
done
$T "base64 -d $R.b64 > $R && rm $R.b64 && md5sum $R | cut -c1-32"
md5 -q "$L"; rm $B
