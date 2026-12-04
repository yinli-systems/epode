#!/bin/bash
# build_fresh_on_pod.sh (eval pod; 2026-12-04 06:00 Dubai): finish fresh_bpb_v1 on the eval pod without pushing 7 MB through the PTY:
# the wiki raw files were fetched here; the other three raw files arrive as raw_nonwiki.tar.xz. The same freeze_fresh.py as on the Mac builds
# the set into fresh_bpb_v1_build; it goes live as /opt/flag_eval/fresh_bpb_v1 ONLY if every file's sha256 equals the Mac's MANIFEST.json.
# Then the backfill (flagship step 3000 / 4000, Saga x24q) starts on a claimed A40.
set -u; S=/opt/flag_eval/fresh_src; D=/opt/flag_eval; L=$S/build.log
cd $S && tar -xJf raw_nonwiki.tar.xz -C raw_v1/ && ls -la raw_v1 >> $L
rm -rf $D/fresh_bpb_v1_build; python3 freeze_fresh.py raw_v1 $D/fresh_bpb_v1_build >> $L 2>&1
python3 - <<'PY' >> $L 2>&1
import json, sys
a = json.load(open('/opt/flag_eval/fresh_src/MANIFEST.mac.json'))['domains']; b = json.load(open('/opt/flag_eval/fresh_bpb_v1_build/MANIFEST.json'))['domains']
bad = [d for d in a if a[d]['sha256'] != b.get(d, {}).get('sha256')]
print('SHA_MATCH' if not bad and set(a) == set(b) else 'SHA_DIFF ' + str(bad))
PY
if grep -q SHA_MATCH $L; then mv $D/fresh_bpb_v1_build $D/fresh_bpb_v1; echo "$(date -u +%T) LIVE fresh_bpb_v1" >> $L
  cd $D && setsid nohup bash run_fresh_backfill.sh > /dev/null 2>&1 < /dev/null & echo "$(date -u +%T) backfill started" >> $L
else echo "$(date -u +%T) NOT LIVE: sha mismatch" >> $L; fi
