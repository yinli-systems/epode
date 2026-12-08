#!/bin/bash
# READ-ONLY: per-directory file count / bytes / dominant extension for the given roots (single find per root, metadata only).
# Usage: bash -s -- ROOT [ROOT...] < scan_tree_ro.sh     output: bytes \t nfiles \t exts \t dir
for R in "$@"; do
  echo "### ROOT $R"
  find "$R" -type f -printf '%s\t%h\t%f\n' 2>/dev/null | awk -F'\t' '
   {n[$2]++; b[$2]+=$1; f=$3; e="noext"; if (match(f,/\.[A-Za-z0-9_]+$/)) e=substr(f,RSTART+1); x[$2,e]++; if(!(($2,e) in s)){s[$2,e]=1; el[$2]=el[$2] (el[$2]==""?"":",") e}}
   END{for(k in n) printf "%d\t%d\t%s\t%s\n", b[k], n[k], el[k], k}' | sort -t$'\t' -k4
  find "$R" -type l -printf 'LINK\t%p\t%l\n' 2>/dev/null | head -5
done
