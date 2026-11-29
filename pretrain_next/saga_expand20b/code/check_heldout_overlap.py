#!/usr/bin/env python3
"""Is the held-out set (tok/heldout/*.jsonl, first 150 docs each = what KF_VAL_EVERY scores) disjoint from the probe's
training reels (/opt/data17/sub65)? Token 13-gram overlap: every 13-gram of the held-out docs (tok17 ids) is hashed, every
13-gram of every reel is hashed and looked up. Reports, per held-out domain, the fraction of its 13-grams found in the reels
and the number of docs with > 50 % of their 13-grams found (= the document itself is in the training data).
usage: check_heldout_overlap.py > ../results/heldout_overlap.json
`exclude_over_10pct` (doc indices) is read by train_text13_expand.py (KF_VAL_EXCLUDE) for the clean-subset BPB."""
import glob, json, os, sys
import numpy as np
from tokenizers import Tokenizer

R = '/opt/keyframe-v12-20261106'; N = 13; B = np.uint64(1000003)
tok = Tokenizer.from_file(R + '/tok17/bpe65536_r1.json')


def hashes(a):
    a = np.asarray(a, dtype=np.uint64)
    if len(a) < N:
        return np.zeros(0, np.uint64)
    h = np.zeros(len(a) - N + 1, np.uint64)
    with np.errstate(over='ignore'):
        for j in range(N):
            h = h * B + a[j:len(a) - N + 1 + j]
    return h


docs = {}
for f in sorted(glob.glob(R + '/tok/heldout/*.jsonl')):
    dom = os.path.basename(f)[:-6]
    docs[dom] = [hashes(tok.encode(json.loads(l)[:6000], add_special_tokens=False).ids[:4094]) for _, l in zip(range(150), open(f))]
allh = np.unique(np.concatenate([h for v in docs.values() for h in v]))
found = np.zeros(len(allh), bool)
for f in sorted(glob.glob('/opt/data17/sub65/*/*.u16')):
    a = np.memmap(f, dtype=np.uint16, mode='r')
    for s in range(0, len(a), 50_000_000):
        h = hashes(a[s:s + 50_000_000 + N - 1])
        found |= np.isin(allh, h)
    print('scanned', f, file=sys.stderr, flush=True)
fs = set(allh[found].tolist())
rep = {}
for dom, hs in docs.items():
    fr = [np.mean([x in fs for x in h.tolist()]) if len(h) else 0. for h in hs]
    rep[dom] = dict(docs=len(hs), ngram_frac_in_train=round(float(np.mean(fr)), 5), docs_over_50pct=int(sum(x > .5 for x in fr)),
                    docs_over_10pct=int(sum(x > .1 for x in fr)), exclude_over_10pct=[i for i, x in enumerate(fr) if x > .1])
print(json.dumps(dict(n=N, heldout_unique_ngrams=int(len(allh)), found=int(found.sum()), domains=rep), indent=1))
