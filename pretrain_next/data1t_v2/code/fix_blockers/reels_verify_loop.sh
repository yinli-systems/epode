#!/bin/bash
# reels_verify_loop.sh - verifies every in-place compacted chunk once (fix_blockers 2026-12-01, launch-critical path):
#   verify_reels_fast.py (EOT == kept, EOT-led parts, END only in chat, no reused shards, ...) + verify_compaction_keys.py (exact: compacted
#   doc keys == original keys minus exactly the removed docs). Result line -> logs/COMPACTION_LOG.jsonl; marker <chunk>/../ is not touched:
#   success -> fix_blockers/verified/<chunk>.ok ; failure -> fix_blockers/FLAG_<chunk> (left for a human; nothing is deleted or reverted).
# One chunk at a time (1 heavy reader). Stop: touch /opt/fd1t/fix_blockers/reels_verify_loop.stop
cd /opt/fd1t; source code/env.sh; export TMPDIR=/opt/tmp
O=/opt/fd1t/fix_blockers; CL=$O/logs/COMPACTION_LOG.jsonl; L=$O/logs/reels_fix_loop.log; mkdir -p $O/verified $O/verify_out
say() { echo "$(date -u +%FT%TZ) $*" >> $L; }
while [ ! -f $O/reels_verify_loop.stop ]; do
  did=0
  for d in reels_s1/*_c[0-9][0-9][0-9]; do
    c=$(basename $d); [ -f $d/CHUNK.pre_compaction.json ] || continue; [ -f $O/verified/$c.ok ] || [ -f $O/FLAG_$c ] && continue
    pgrep -f "compact_reels_chunk.py --chunk $c " > /dev/null && continue
    say "VERIFY $c"
    nice -n 19 ionice -c3 $PY /opt/fd1t_audit_20261201/code/verify_reels_fast.py reels_s1 --chunks $c --out $O/verify_out/VERIFY_$c.json --sample-docs 300 >> $O/logs/verify_$c.log 2>&1
    vok=$($PY -c "import json;d=json.load(open('$O/verify_out/VERIFY_$c.json'));print(int(not d['problems'] and d['chunks']['$c']['ok']))" 2>/dev/null || echo 0)
    nice -n 19 ionice -c3 $PY code/fix_blockers/verify_compaction_keys.py --chunk $c > $O/verify_out/KEYCHECK_$c.txt 2>&1; kok=$([ $? = 0 ] && echo 1 || echo 0)
    $PY -c "
import json,time; m=json.load(open('reels_s1/$c/CHUNK.json'))['compaction']
j=json.load(open('$O/decon_v2/$c/JUNK_REFINE.json'))['stats'] if __import__('os').path.exists('$O/decon_v2/$c/JUNK_REFINE.json') else {}
print(json.dumps(dict(utc=time.strftime('%FT%TZ',time.gmtime()), chunk='$c', removed_by_reason=m['removed_by_reason'], docs_removed=m['docs_removed'],
      tokens_removed=m['tokens_removed'], tokens_in=m['tokens_in'], verify_ok=bool($vok), keycheck_ok=bool($kok), junk=j)))" >> $CL
    if [ "$vok" = 1 ] && [ "$kok" = 1 ]; then touch $O/verified/$c.ok; say "VERIFIED $c"; else touch $O/FLAG_$c; say "VERIFY_FAIL $c verify=$vok keycheck=$kok"; fi
    did=1
  done
  [ $did = 0 ] && sleep 60
done
