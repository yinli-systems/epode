#!/bin/bash
# 推一个本地小文件到pod vm9dd80ekk5quz（只读查看用，推到 /tmp）：base64 分块（≤2000 字符）追加，最后核对 md5。用法：tools/push_eval.sh 本地文件 远端路径
L="$1"; R="$2"; H=$(dirname "$0")
B=$(base64 < "$L" | tr -d '\n'); M=$(md5 -q "$L")
bash $H/p_vm9.sh "mkdir -p $(dirname $R); : > $R.b64" > /dev/null
i=0; while [ $i -lt ${#B} ]; do
  bash $H/p_vm9.sh "printf %s '${B:$i:2000}' >> $R.b64" > /dev/null; i=$((i+2000)); done
bash $H/p_vm9.sh "base64 -d $R.b64 > $R && rm $R.b64; echo \$(md5sum $R | cut -c1-32) $M" | awk '{print ($1==$2?"PUSH_OK":"PUSH_MISMATCH"), $0}'
