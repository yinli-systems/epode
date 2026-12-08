#!/usr/bin/env python3
"""Mechanical quality audit of the rebuilt 65K training data, per 7B-mix domain (random documents from random files):
  fffd%   documents containing U+FFFD (broken byte sequences from decode)      rt%   65K re-encode != stored ids
  short%  documents < 32 tokens        long%  > 32K tokens       med  median tokens per document
  rep%    documents whose most frequent line (>= 20 chars) covers > 30% of their lines (templated / boilerplate junk)
  dup%    exact duplicate documents within the sample       spec%  documents containing a special token (id 1-31)
usage: audit65.py [--docs 400] [--out results/data/audit65_<pod>.json]"""
import argparse, collections, glob, hashlib, json, os, random, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rebuild17 as R
from tokenizers import Tokenizer
ap = argparse.ArgumentParser(); ap.add_argument('--docs', type=int, default=400); ap.add_argument('--out', default=''); a = ap.parse_args()
t65 = Tokenizer.from_file(R.T65); rng = random.Random(65)
env = open(f'{R.R}/mix7b.env').read().replace('\\\n', '')
doms = sorted({it.split('=')[0] for v in ('KF_MIX', 'KF_DECAY_MIX') for it in re.search(v + r'="([^"]+)"', env).group(1).split(',')})
res = {}
print(f"{'domain':18s} {'med':>6s} {'short%':>6s} {'long%':>6s} {'fffd%':>6s} {'rt%':>5s} {'rep%':>5s} {'dup%':>5s} {'spec%':>5s}")
for d in doms:
    fs = sorted(glob.glob(f'/opt/data17/reels65/{d}/*.u16'))
    if not fs:
        print(d, 'MISSING'); continue
    docs = []
    for f in rng.sample(fs, min(8, len(fs))):
        arr = np.memmap(f, dtype=np.uint16, mode='r'); cut = np.flatnonzero(np.asarray(arr) == 0)
        if len(cut) < 2:
            continue
        for i in rng.sample(range(len(cut) - 1), min(a.docs // 8 + 1, len(cut) - 1)):
            ids = np.asarray(arr[cut[i] + 1:cut[i + 1]])
            if len(ids):
                docs.append(ids)
    if not docs:
        print(d, 'EMPTY'); continue
    texts = t65.decode_batch([x.tolist() for x in docs], skip_special_tokens=False)
    reenc = t65.encode_batch(texts, add_special_tokens=False)
    n = len(docs); lens = np.array([len(x) for x in docs])
    fffd = sum('�' in t for t in texts); rt = sum(list(e.ids) != x.tolist() for e, x in zip(reenc, docs))
    rep = 0
    for t in texts:
        ls = [l.strip() for l in t.split('\n') if len(l.strip()) >= 20]
        if len(ls) >= 5 and collections.Counter(ls).most_common(1)[0][1] / len(ls) > 0.3:
            rep += 1
    dup = n - len({hashlib.md5(x.tobytes()).digest() for x in docs}); spec = sum(bool(((x > 0) & (x < 32)).any()) for x in docs)
    r = dict(docs=n, median_tokens=int(np.median(lens)), short_pct=round(100 * (lens < 32).mean(), 1), long_pct=round(100 * (lens > 32768).mean(), 1),
             fffd_pct=round(100 * fffd / n, 1), roundtrip_mismatch_pct=round(100 * rt / n, 1), repetitive_pct=round(100 * rep / n, 1),
             dup_pct=round(100 * dup / n, 1), special_pct=round(100 * spec / n, 1))
    res[d] = r
    print(f"{d:18s} {r['median_tokens']:6d} {r['short_pct']:6.1f} {r['long_pct']:6.1f} {r['fffd_pct']:6.1f} {r['roundtrip_mismatch_pct']:5.1f} {r['repetitive_pct']:5.1f} {r['dup_pct']:5.1f} {r['special_pct']:5.1f}", flush=True)
if a.out:
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, 'w'), indent=1)
print('AUDIT_DONE')
