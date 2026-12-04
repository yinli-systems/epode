#!/bin/bash
# push_eval_big.sh LOCAL REMOTE (2026-12-04): like push_eval.sh but 3500-character base64 chunks (the PTY proxy takes commands up to
# ~4000 characters), for compressed files of a few MB; md5 checked at the end.
L="$1"; R="$2"; H=$(dirname "$0")
B=$(base64 < "$L" | tr -d '\n'); M=$(md5 -q "$L")
bash $H/p_eval.sh "mkdir -p $(dirname $R); : > $R.b64" > /dev/null
i=0; while [ $i -lt ${#B} ]; do
  bash $H/p_eval.sh "printf %s '${B:$i:3500}' >> $R.b64" > /dev/null; i=$((i+3500)); done
bash $H/p_eval.sh "base64 -d $R.b64 > $R && rm $R.b64; echo \$(md5sum $R | cut -c1-32) $M" | awk '{print ($1==$2?"PUSH_OK":"PUSH_MISMATCH"), $0}'
