#!/bin/bash
# push one local file to the rr pod: autoopt/push_rr.sh <local> <remote>; gzip + base64 chunks, md5 checked
set -e
cd "$(dirname "$0")/.."
L=$1; R=$2; T=${TMPDIR:-/tmp}/push_$$.b64
gzip -c "$L" | base64 | fold -w 2400 > $T
tools/p_rr.sh "rm -f $R.b64" >/dev/null
while read -r l; do tools/p_rr.sh "echo $l >> $R.b64" >/dev/null; done < $T
echo "local  $(md5 -q "$L")"
tools/p_rr.sh "base64 -d $R.b64 | gunzip > $R && rm -f $R.b64 && md5sum $R"
rm -f $T
