#!/bin/bash
# one-off: stop the filter loop, keep the 16 oldest per-shard filter instances, kill the rest (only our filter_docs --in stage/ processes) and clear their stage dirs.
cd /opt/fd1t_e
kill $(ps -eo pid,cmd | awk '/bash \/opt\/pretrain_next\/data1t_v2\/code\/epode_filter_loop.sh/ && !/awk/ {print $1}') 2>/dev/null
mapfile -t L < <(ps -eo pid,ppid,etimes,cmd --sort=-etimes | awk '/filter_docs.py --in stage\// && !/awk/' )
n=0; for line in "${L[@]}"; do pid=$(echo $line | awk '{print $1}'); ppid=$(echo $line | awk '{print $2}'); d=$(echo $line | grep -o "stage/[^ ]*" | head -1)
  # parents only (ppid is not another filter_docs)
  ps -o cmd= -p $ppid | grep -q "filter_docs.py" && continue
  n=$((n+1)); [ $n -le 16 ] && continue
  pkill -P $pid; kill $pid; sleep 0.2; rm -rf $d; b=$(basename $d); g=$(echo $d | cut -d/ -f2); s=$(echo $d | cut -d/ -f3); rm -f clean/$g/$s/$b clean/$g/$s/$b.tmp
done
echo "kept 16, killed $((n-16))"
