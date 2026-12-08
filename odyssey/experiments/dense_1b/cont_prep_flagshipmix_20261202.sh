#!/bin/bash
# cont_prep.sh TAG: data snapshot for a 1B continuation segment. Mix = flagship make_mix_1t shares (launch-fallback so it always returns a mix)
# restricted to chunks that are compacted + verified (fix_blockers/verified/<chunk>.ok) AND whose every source is in audited_sources.txt
# (new sources join only after a manual read audit); weights renormalised. Hard-linked into $D/reels_TAG (later swaps cannot change the run).
D=/opt/pretrain_next/dense1b_20261202; TAG=$1; S=$D/reels_$TAG; cd /opt/fd1t
RAW=$(/opt/fd1t/venv/bin/python code/fix_blockers/make_mix_1t.py reels_s1 --launch-fallback --days-ahead 5 2>/dev/null)
python3 - "$RAW" > $D/mix_$TAG.txt <<'PY'
import sys, os, json
ok_src = set(open('/opt/pretrain_next/dense1b_20261202/audited_sources.txt').read().split())
kv = []
for x in sys.argv[1].split(','):
    if '=' not in x: continue
    c, w = x.split('='); w = float(w)
    if w <= 0 or not os.path.exists(f'/opt/fd1t/fix_blockers/verified/{c}.ok'): continue
    if not set(json.load(open(f'/opt/fd1t/reels_s1/{c}/CHUNK.json'))['tokens_by_source']) <= ok_src: continue
    kv.append((c, w))
t = sum(w for _, w in kv); print(','.join(f'{c}={w / t:.6f}' for c, w in kv))
PY
mkdir -p $S
for c in $(tr , "\n" < $D/mix_$TAG.txt | cut -d= -f1); do mkdir -p $S/$c; ln -f reels_s1/$c/part-*.u16 $S/$c/ 2>/dev/null; cp reels_s1/$c/CHUNK.json $S/$c/; done
echo "chunks $(ls $S | wc -l) mix_entries $(tr , '\n' < $D/mix_$TAG.txt | wc -l)"
