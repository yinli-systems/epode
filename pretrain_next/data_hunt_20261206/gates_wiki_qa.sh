#!/bin/bash
# gates_wiki_qa.sh (FLAGSHIP pod; 2026-12-06 07:20 Dubai): the official per-chunk gates on the STAGING wiki_qa chunk, without putting it in
# reels_s1: decon_v2 scan (master_index13, 120 eval sets) -> junk refine -> compaction into fix_blockers/reels_clean (non-inplace).
# heldout keys + chunk_qa read reels_s1 only; they run aftermove. nice 19 / ionice idle on cores 0-21.
cd /opt/fd1t; source code/env.sh
export HF_HOME=/opt/hf_home XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp FD1T_REELS_ROOT=/opt/fd1t/staging
C=wiki_qa_t4_c000; L=/opt/tmp/gates_wiki_qa.log; NI="nice -n 19 ionice -c3 taskset -c 0-21"; FB="$NI $PY code/fix_blockers"
say(){ echo "$(date -u +%T) $*" >> $L; }
say "start $C"
$FB/decon_v2_scan_reels.py --chunk $C --procs 8 --root /opt/fd1t/staging >> fix_blockers/logs/decon_v2_$C.log 2>&1 && say "SCAN ok" || { say "SCAN_FAIL"; exit 1; }
$FB/junk_refine.py --chunk $C >> fix_blockers/logs/junk_refine_$C.log 2>&1 && say "JUNK ok" || { say "JUNK_FAIL"; exit 1; }
$FB/compact_reels_chunk.py --chunk $C --decon fix_blockers/decon_v2 --extra fix_blockers/decon_v2/$C/JUNK_CONFIRMED.jsonl >> fix_blockers/logs/compact_$C.log 2>&1 && say "COMPACTED (fix_blockers/reels_clean/$C)" || { say "COMPACT_FAIL"; exit 1; }
say "GATES_STAGING_DONE"
