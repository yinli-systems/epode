#!/bin/bash
# 2026-12-02 14:20Z: the English-web critical path after nemohq_c011.
#  1. wait for nemohq_c011 (its CHUNK.json), then start the deferred dclm_hq2 ingest unless it is already running or done (v3 14:59Z: it had started at 14:15) (same command as ingest_top_edu_20261202.sh line 18)
#  2. take dedup_g/en_web.reels.lock (lane A holds it for each round; it sleeps 120 s between rounds)
#  3. move the paragraph Bloom to tmpfs (identical bytes; see bloom_shm_20261202.sh for why: mmap writeback made packing I/O-bound)
#  4. build the next nemohq chunk right away from shards that already have global-dedup keep masks (about 1,100 masked, unused nemohq
#     shards exist), 28 procs, 100 shards (~9B tokens; after the 14:25Z edu re-weighting the strict en_web gate needs only ~1B more after c011). Skipping lane A's
#     dedup_group round here is safe: build_reels only uses shards with masks, and lane A's next round dedups the newer signatures against
#     everything used so far (--frozen-used), exactly as it would have.
#  5. release the lock (lane A continues: dedup_group + further chunks) and keep 30-min Bloom snapshots on disk.
cd /opt/fd1t; source code/env.sh; L=logs/enweb_fast.log; say(){ echo "$(date -u +%T) $*" >> $L; }
B=dedup_para/en_web.bloom; S=/dev/shm/fd1t_para/en_web.bloom; mkdir -p /dev/shm/fd1t_para
say "waiting for nemohq_c011"
until [ -f reels_s1/nemohq_c011/CHUNK.json ]; do sleep 30; done
say "nemohq_c011 done; starting deferred dclm_hq2 ingest"
if pgrep -f "ingest_hf.py run dclm_hq2" > /dev/null || grep -q INGEST_DONE logs/ingest_dclm_hq2.log; then say "dclm_hq2 ingest already running or done; not starting another"; else setsid nohup bash -c "echo \"\$(date -u +%T) dclm_hq2 (every 4, offset 1) started by enweb_c012_fast\" >> logs/top_edu.log; nice -n 10 $PY code/ingest_hf.py run dclm_hq2 --procs 12 --every 4 --offset 1 >> logs/ingest_dclm_hq2.log 2>&1; echo \"\$(date -u +%T) dclm_hq2 rc=\$?\" >> logs/top_edu.log" > /dev/null 2>&1 < /dev/null & fi
exec 9> dedup_g/en_web.reels.lock; flock 9; say "lock held"
if [ ! -L $B ]; then
  while :; do u=$(grep -l "dedup_para/en_web.bloom" /proc/[0-9]*/maps 2>/dev/null | cut -d/ -f3 | tr '\n' ' '); [ -z "$u" ] && break; say "bloom mapped by $u; waiting"; sleep 20; done
  cp --sparse=always $B $S.tmp && cmp -s $B $S.tmp || { say "copy/cmp FAILED; building on the disk Bloom"; rm -f $S.tmp; }
  [ -f $S.tmp ] && mv $S.tmp $S && mv $B $B.disk_20261202 && ln -s $S $B && say "swapped $B -> $S (disk original kept as $B.disk_20261202)"
fi
n=$(ls -d reels_s1/nemohq_c* | wc -l); chunk=$(printf "nemohq_c%03d" $n)
say "build $chunk --procs 28 --max-shards 100"
nice -n 5 $PY code/build_reels.py --domain nemohq --chunk $chunk --procs 28 --max-shards 100 >> logs/reels_nemohq.log 2>&1
t=$($PY -c "import json;print(json.load(open('reels_s1/$chunk/CHUNK.json'))['stats'].get('tokens',0))" 2>/dev/null || echo 0)
say "done $chunk tokens $t"; echo "$(date -u +%T) done $chunk tokens $t (enweb_c012_fast)" >> logs/reels_loop8_A.log
flock -u 9; exec 9>&-; say "lock released"
exec bash code/speedup/bloom_shm_20261202.sh en_web       # symlink in place -> snapshot loop only
