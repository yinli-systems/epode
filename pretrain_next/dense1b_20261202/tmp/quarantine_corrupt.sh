#!/bin/bash
# 2026-12-02: three .zst files written during the 11-30 restart are corrupt (zstd -t fails) and crash every en_ref decon/sig pass of
# newpod_post_loop3, so stackexchange and finepdfs never got decon'd/signed/packed. Move them (and their done-markers) aside - nothing is
# deleted; none of them is in any packed reels chunk (_used/sci.txt has no line for the two pes2o shards; stackexchange never packed).
cd /opt/fd1t; Q=fix_blockers/quarantine_corrupt_20261202; mkdir -p $Q; L=$Q/MOVED.log
for f in clean/en_ref/stackexchange/part-stackexchange-dolma-0009.json-001.jsonl.zst \
         decon/text/en_ref/pes2o/part-peS2o-0081.json-000.jsonl.zst decon/text/en_ref/pes2o/part-peS2o-0082.json-001.jsonl.zst; do
  zstd -tq $f 2>/dev/null && { echo "$f is NOT corrupt now; skip" >> $L; continue; }
  d=$Q/$(dirname $f); mkdir -p $d
  for g in $f $f.fdone $f.cdone $f.stats.json; do [ -e $g ] && mv $g $d/ && echo "$(date -u +%FT%TZ) moved $g -> $d/ (corrupt zst, see header)" >> $L; done
done
cat $L
