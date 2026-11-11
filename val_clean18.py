#!/usr/bin/env python3
"""Clean validation set for BPB: held-out documents with no hit in the training reels.

The trainer's validation documents (tok/heldout, the first 150 per domain) were set aside from the tokenizer sample of
2026-11-07, but the reels were built later from the same raw sources without excluding them: decon_scan18.py found
560 of those 1,050 documents in the 65K reels (code_doc 133/150, math 140, math_web 128, wiki_en 101, edu_en 34,
code_py 24, wiki_zh 0). So the trainer's BPB is partly measured on seen text and will drift low as epochs accumulate.

This takes the scan of ALL held-out documents (decon_scan18.py on one line per document, first 6,000 characters, rule
max(3, 20%) of the document's 13-token windows) and keeps, per domain, the first --n documents without any hit.
usage: val_clean18.py --scan /opt/data17/val_scan_all.json --lines /opt/data17/val_scan_all --heldout tok/heldout --out /opt/data17/val_clean18
"""
import argparse, glob, json, os

ap = argparse.ArgumentParser()
ap.add_argument('--scan', required=True, nargs='+', help='one scan per data shard: a document is clean only if no scan hits it'); ap.add_argument('--lines', required=True); ap.add_argument('--heldout', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--n', type=int, default=150)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
scans = [json.load(open(f)) for f in a.scan]; d = scans[0]; off, k = {}, 0
assert all(x['names'] == d['names'] and 'hit_items' in x for x in scans), 'scans of different document lists'
for n in d['names']:                                          # the scanner numbers items over its files in order, lines >= 20 chars
    m = len([l for l in open(f'{a.lines}/{n}.txt').read().splitlines() if len(l) >= 20]); off[n] = (k, m); k += m
assert 'hit_items' in d, 'scan output has no complete hit list (decon_scan18.py older than 2026-11-11)'
hit = {}
for x in scans:                                              # union over the shards
    for b, v in x['hit_items'].items():
        hit.setdefault(b, set()).update(v)
stats = {}
for n in d['names']:
    dom = n[len('all_'):]; o, m = off[n]; bad = {i - o for i in hit.get(n, set())}
    docs = [json.loads(l) for l in open(f'{a.heldout}/{dom}.jsonl')]
    assert len(docs) == m, (dom, len(docs), m)
    keep = [t for i, t in enumerate(docs) if i not in bad][:a.n]
    with open(f'{a.out}/{dom}.jsonl', 'w') as f:
        for t in keep:
            f.write(json.dumps({'t': t}, ensure_ascii=False) + '\n')
    stats[dom] = dict(heldout=m, in_training=len(bad), clean_kept=len(keep))
    print('VAL_CLEAN18', dom, json.dumps(stats[dom]), flush=True)
json.dump(stats, open(f'{a.out}/stats.json', 'w'), indent=1)
