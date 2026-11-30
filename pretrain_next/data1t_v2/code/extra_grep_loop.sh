#!/bin/bash
# extra_grep_loop.sh ( 2026-11-30): verbatim-leak check of every decon/text shard against the eval sets that are NOT in
# master_index13 (patterns: /opt/evalsuite/decon_extra_patterns.txt, built by evalsuite/make_extra_patterns.py).
# Output per shard: decon/extra_mask/<g>__<s>__<shard>.txt = 1-based line numbers of documents to drop (empty file = clean).
# build_reels.py only uses a shard once its mask exists. GNU grep -F (Aho-Corasick) over zstdcat; 4 shards in parallel, nice 19.
cd /opt/fd1t; P=/opt/evalsuite/decon_extra_patterns.txt; mkdir -p decon/extra_mask
while [ ! -f logs/extra_grep.stop ]; do
  [ -s $P ] || { sleep 60; continue; }
  find decon/text -name "part-*.jsonl.zst.cdone" | while read c; do f=${c%.cdone}; g=$(echo $f | cut -d/ -f3); s=$(echo $f | cut -d/ -f4); b=$(basename $f)
    m=decon/extra_mask/${g}__${s}__${b}.txt; [ -f $m ] || echo "$f $m"; done | \
  xargs -P 4 -n 2 sh -c 'nice -n 19 taskset -c 224-235 sh -c "zstdcat \"$0\" | LC_ALL=C grep -F -i -n -f '"$P"' | cut -d: -f1 > \"$1.tmp\"" && mv "$1.tmp" "$1"'
  sleep 120
done
