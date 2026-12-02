#!/bin/bash
# 2026-12-02 14:20Z: FineWeb-Edu score 5 arrives as ~4,500 tiny norm shards (1.6 GB zst in all). Per-shard start-up costs in
# filter / decon / sig / dedup / build would dominate, so after the ingest finishes: concatenate them, in file order, into ~48 MB shards
# (same records, ids and fields; line counts checked), move the tiny originals to norm_tiny/en_ref/fineweb_edu_s5_20261202 (kept), then
# filter with the edu lane (10 slots).
cd /opt/fd1t; L=logs/s5_prep.log; say(){ echo "$(date -u +%T) $*" >> $L; }
D=norm/en_ref/fineweb_edu_s5; O=norm_tiny/en_ref/fineweb_edu_s5_20261202
while kill -0 2207156 2>/dev/null; do sleep 20; done
say "ingest finished: $(tail -1 logs/ingest_fineweb_edu_s5.log | cut -c1-120)"
mkdir -p $O
ls $D/*.jsonl.zst | sort > /tmp/s5_list.txt; n=$(wc -l < /tmp/s5_list.txt); say "tiny shards: $n"
i=0; batch=(); size=0; total_in=0; total_out=0
flush(){
  [ ${#batch[@]} -eq 0 ] && return
  out=$(printf "$D/part-s5m-%04d.jsonl.zst" $i)
  zstd -dcq "${batch[@]}" | zstd -3 -T8 -q -o $out.tmp || { say "merge FAILED at $i"; exit 1; }
  a=$(zstd -dcq "${batch[@]}" | wc -l); b=$(zstd -dcq $out.tmp | wc -l)
  [ "$a" = "$b" ] || { say "LINECOUNT MISMATCH batch $i: $a vs $b"; rm -f $out.tmp; exit 1; }
  mv $out.tmp $out; mv "${batch[@]}" $O/; printf "%s\n" "${batch[@]##*/}" | sed "s#^#$(basename $out) <- #" >> $O/MERGE_MAP.txt
  total_in=$((total_in + a)); i=$((i + 1)); batch=(); size=0
}
while read f; do batch+=("$f"); size=$((size + $(stat -c %s "$f"))); [ $size -ge 48000000 ] && flush; done < /tmp/s5_list.txt
flush
say "merged $n tiny shards into $i shards, $total_in docs; originals in $O (MERGE_MAP.txt)"
SRCS="en_ref:fineweb_edu_s5" SLOTS=10 setsid nohup bash code/speedup/edu_filter_lane2_20261202.sh > /dev/null 2>&1 < /dev/null &
say "edu filter lane for fineweb_edu_s5 started pid $!"
