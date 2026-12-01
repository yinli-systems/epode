#!/bin/bash
# reels_decon_junk_loop.sh - STANDING loop: every FINISHED reels chunk (CHUNK.json present, no
# build_reels.py running for its domain) is, once:
#   1. scanned with the v2 13-gram index (decon_v2_scan_reels.py; skipped while run_decon_v2_all_chunks.sh is still doing the first pass),
#   2. junk-refined (junk_refine.py: hosting spam, betting SEO, Bible ipsum, converter pages),
#   3. compacted IN PLACE (compact_reels_chunk.py --inplace-approved: per-part atomic os.replace, removed docs' tokens+offsets in
#      <chunk>/_removed_v2/ for byte-exact restore via restore_reels_chunk.py, CHUNK.json updated, CHUNK.pre_compaction.json kept),
#   4. verified: verify_reels_fast.py on the chunk + a fresh v2 re-scan (must drop 0 docs),
#   5. logged to fix_blockers/logs/COMPACTION_LOG.jsonl.
# A chunk whose verify or re-scan fails is flagged (fix_blockers/FLAG_<chunk>) and left for a human; the loop never deletes anything.
# nice 19 / ionice idle, one chunk at a time (1 heavy I/O process). Stop: touch /opt/fd1t/fix_blockers/reels_fix_loop.stop
cd /opt/fd1t; source code/env.sh
export HF_HOME=/opt/hf_home TRANSFORMERS_CACHE=/opt/hf_home HF_MODULES_CACHE=/opt/hf_home/modules XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp
O=/opt/fd1t/fix_blockers; L=$O/logs/reels_fix_loop.log; CL=$O/logs/COMPACTION_LOG.jsonl; FB="nice -n 19 ionice -c3 $PY code/fix_blockers"
APPROVAL="plan A in-place compaction + junk list"
say() { echo "$(date -u +%FT%TZ) $*" >> $L; }
while [ ! -f $O/reels_fix_loop.stop ]; do
  for d in reels_s1/*_c[0-9][0-9][0-9]; do
    c=$(basename $d); [ -f $O/reels_fix_loop.stop ] && break
    [ -f $d/CHUNK.json ] || continue                                   # still being built
    [ -f $d/CHUNK.pre_compaction.json ] && continue                    # done already
    [ -f $O/FLAG_$c ] && continue
    dom=${c%_c[0-9][0-9][0-9]}; pgrep -f "build_reels.py --domain $dom " > /dev/null && continue
    np=$(ls $d/part-*.u16 | wc -l); ns=$(ls $O/decon_v2/$c/part-*.decon.npz 2>/dev/null | wc -l)
    if [ "$ns" -lt "$np" ] || [ ! -f $O/decon_v2/$c/SUMMARY.json ]; then
      pgrep -f run_decon_v2_all_chunks.sh > /dev/null && continue      # first pass still running: it will scan this chunk
      say "SCAN $c"; $FB/decon_v2_scan_reels.py --chunk $c --procs ${PROCS:-6} >> $O/logs/decon_v2_$c.log 2>&1 || { say "SCAN_FAIL $c"; touch $O/FLAG_$c; continue; }
    fi
    say "JUNK $c"; $FB/junk_refine.py --chunk $c >> $O/logs/junk_refine.log 2>&1 || { say "JUNK_FAIL $c"; touch $O/FLAG_$c; continue; }
    say "COMPACT $c"
    $FB/compact_reels_chunk.py --chunk $c --decon $O/decon_v2 --extra $O/decon_v2/$c/JUNK_CONFIRMED.jsonl --inplace-approved "$APPROVAL" >> $O/logs/compact_$c.log 2>&1 \
      || { say "COMPACT_FAIL $c"; touch $O/FLAG_$c; continue; }
    say "VERIFY $c"
    nice -n 19 ionice -c3 $PY /opt/fd1t_audit_20261201/code/verify_reels_fast.py reels_s1 --chunks $c --out $O/verify_out/VERIFY_$c.json --sample-docs 300 >> $O/logs/verify_$c.log 2>&1
    vok=$($PY -c "import json;d=json.load(open('$O/verify_out/VERIFY_$c.json'));print(int(not d['problems'] and d['chunks']['$c']['ok']))" 2>/dev/null || echo 0)
    rm -rf $O/decon_v2_post/$c
    $FB/decon_v2_scan_reels.py --chunk $c --procs ${PROCS:-6} --out $O/decon_v2_post >> $O/logs/decon_v2_post_$c.log 2>&1
    left=$($PY -c "import json;print(json.load(open('$O/decon_v2_post/$c/SUMMARY.json'))['dropped'])" 2>/dev/null || echo -1)
    $PY -c "
import json,time; m=json.load(open('reels_s1/$c/CHUNK.json'))['compaction']; j=json.load(open('$O/decon_v2/$c/JUNK_REFINE.json'))['stats']
print(json.dumps(dict(utc=time.strftime('%FT%TZ',time.gmtime()), chunk='$c', removed_by_reason=m['removed_by_reason'], docs_removed=m['docs_removed'],
      tokens_removed=m['tokens_removed'], tokens_in=m['tokens_in'], verify_ok=bool($vok), rescan_left=$left, junk=j)))" >> $CL
    if [ "$vok" != "1" ] || [ "$left" != "0" ]; then say "CHECK_FAIL $c verify=$vok rescan_left=$left"; touch $O/FLAG_$c; else say "DONE $c"; fi
  done
  sleep 600
done
