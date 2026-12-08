#!/bin/bash
# Phase 2: delete ONLY files in verified.tsv (filtered + /workspace copy present with identical size); re-check local size and
# filter-done marker right before each rm; every deletion logged.
W=/opt/fd1t/logs/norm_cleanup_20261202; cd /opt/fd1t; n=0; b=0
while IFS=$'\t' read -r p sz; do
  g=$(echo $p | cut -d/ -f2); s=$(echo $p | cut -d/ -f3); f=$(basename $p)
  [ -f "$p" ] && [ "$(stat -c %s "$p")" = "$sz" ] && [ -f "clean/$g/$s/$f.fdone" ] && [ ! -e "$p.tlock" ] || { echo "SKIP $p" >> $W/deleted.log; continue; }
  rm -f "$p" && echo "$(date -u +%FT%TZ) DELETED $p $sz" >> $W/deleted.log && n=$((n+1)) && b=$((b+sz))
done < $W/verified.tsv
echo "$(date -u +%T) DELETE_DONE files $n bytes $b" >> $W/log
