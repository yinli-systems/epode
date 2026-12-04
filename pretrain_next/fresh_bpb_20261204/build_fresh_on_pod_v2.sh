#!/bin/bash
# build_fresh_on_pod_v2.sh (eval pod; 2026-12-04 06:12 Dubai): v1 failed because the Mac tar carried AppleDouble "._*.jsonl" entries that
# freeze_fresh.py read as data. Rebuild from a CLEAN directory raw_v1b: the same tarball extracted with --exclude='._*' plus copies of the two
# wiki raw files; nothing is deleted. Goes live only on an exact sha256 match with the Mac MANIFEST, then starts the backfill.
set -u; S=/opt/flag_eval/fresh_src; D=/opt/flag_eval; L=$S/build_v2.log
mkdir -p $S/raw_v1b && cd $S && tar -xJf raw_nonwiki.tar.xz --exclude='._*' -C raw_v1b/ 2>/dev/null; cp -p raw_v1/en_wiki_new.jsonl raw_v1/zh_wiki_new.jsonl raw_v1b/
ls -la raw_v1b > $L; [ -e $D/fresh_bpb_v1_build ] && mv $D/fresh_bpb_v1_build $D/_fresh_bpb_v1_build_failed_v1_$(date +%H%M%S)
python3 freeze_fresh.py raw_v1b $D/fresh_bpb_v1_build >> $L 2>&1
python3 - <<'PY' >> $L 2>&1
import json
a = json.load(open('/opt/flag_eval/fresh_src/MANIFEST.mac.json'))['domains']; b = json.load(open('/opt/flag_eval/fresh_bpb_v1_build/MANIFEST.json'))['domains']
bad = [d for d in a if a[d]['sha256'] != b.get(d, {}).get('sha256')]
print('SHA_MATCH' if not bad and set(a) == set(b) else 'SHA_DIFF ' + str(bad))
PY
if grep -q SHA_MATCH $L; then mv $D/fresh_bpb_v1_build $D/fresh_bpb_v1; echo "$(date -u +%T) LIVE fresh_bpb_v1" >> $L
  cd $D && setsid nohup bash run_fresh_backfill.sh > /dev/null 2>&1 < /dev/null & echo "$(date -u +%T) backfill started" >> $L
else echo "$(date -u +%T) NOT LIVE: sha mismatch" >> $L; fi
