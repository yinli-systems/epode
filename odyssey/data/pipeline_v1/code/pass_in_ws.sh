#!/bin/bash
# one pass: normalise whatever in_ws inputs are complete, then filter_docs every data1t-owned norm source (resumable, finished shards skipped)
cd /opt/pretrain_next/data1t; P=/opt/pretrain_next/data500b; tag=$1
taskset -c 64-127,192-255 $P/venv/bin/python code/adapt_in_ws.py 16 > logs/adapt_in_ws_$tag.log 2>&1
for d in norm/*/cand_* norm/*/raw_* norm/*/held_*; do
  [ -d "$d" ] || continue; s=${d#norm/}
  taskset -c 64-127,192-255 $P/venv/bin/python $P/pipeline/filter_docs.py --in $d --out clean/$s --audit audit/$s/filter --procs 24 > logs/filter_${s//\//__}.log 2>&1
done
echo "$(date -u) pass $tag done"
