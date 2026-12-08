#!/bin/bash
# wiki_en_tail_filter_20261202.sh: 7 of the 41 wiki_en norm shards were never filtered
# because next_shards_crit.py pauses the whole en_ref group (FD_PAUSE_GROUPS default en_ref). The pause exists to keep the long-document
# pool (pg19 / arxiv / phil) for s2/s3; wiki_en is an s1 source, 34 of its shards are already in s1 (wiki_c000/c001), so these 7 go the same way.
# Launch exactly like newpod_filter_loop5.sh (same filter_docs args, same stage4 symlink, same .tlock) and respect the governor's slot budget
# (logs/nf5_maxi), so GPU jobs are not CPU-starved. The post loop (decon + sig) and lane C (dedup en_ref + build wiki chunk) pick the output up.
cd /opt/fd1t; source /opt/fd1t/code/env.sh; export FD_FAST_REP=1 FD_FAST_LID=1 FD_EARLY_TRUNC=1 FD_LID_THP=1
CORES=128-167; L=logs/wiki_en_tail_20261202.log; g=en_ref; s=wiki_en
ninst() { ls -d stage4/*/*/part-* 2>/dev/null | wc -l; }
for f in norm/en_ref/wiki_en/part-*.jsonl.zst; do
  b=$(basename $f); [ -f clean/$g/$s/$b.fdone ] && continue
  while MAXI=$(cat logs/nf5_maxi 2>/dev/null || echo 8); [ $(ninst) -ge $MAXI ]; do sleep 15; done
  mkdir $f.tlock 2>/dev/null || { echo "$(date -u +%T) $b already locked, skip" >> $L; continue; }
  mkdir -p stage4/$g/$s/$b; ln -sf /opt/fd1t/$f stage4/$g/$s/$b/$b
  nohup bash -c "nice -n 19 taskset -c $CORES $PY $C/pipeline/filter_docs.py --in stage4/$g/$s/$b --out clean/$g/$s --audit audit/$g/$s/filter_shards/$b --procs 1 > logs/nf_${b}.log 2>&1; rmdir $f.tlock; rm -rf stage4/$g/$s/$b" > /dev/null 2>&1 < /dev/null &
  echo "$(date -u +%T) start $f (MAXI $MAXI)" >> $L; sleep 5
done
echo "$(date -u +%T) all 7 launched; waiting" >> $L
until [ $(ls clean/$g/$s/*.fdone | wc -l) -ge 42 ] || ! ls norm/en_ref/wiki_en/*.tlock > /dev/null 2>&1; do sleep 60; done
echo "$(date -u +%T) wiki_en filter done: $(ls clean/$g/$s/*.fdone | wc -l) fdone" >> $L
