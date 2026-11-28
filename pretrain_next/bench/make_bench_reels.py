#!/usr/bin/env python3
"""Speed-benchmark reels from held-out text (tok17), CPU only. Throughput does not depend on the words, only on document
lengths (document-masked attention), so two regimes are written:
  OUT/real/    the held-out documents as they are (EOT-led, part ends with EOT)
  OUT/long16k/ documents concatenated into ~20k-token documents (worst case for global attention at 16k)
usage: make_bench_reels.py HELDOUT_DIR TOKENIZER OUT [--repeat 20]
"""
import glob, json, os, sys
import numpy as np
from tokenizers import Tokenizer
src, tokp, out = sys.argv[1:4]; rep = int(sys.argv[5]) if len(sys.argv) > 5 else 20
tok = Tokenizer.from_file(tokp)
docs = []
for f in sorted(glob.glob(f'{src}/*.jsonl')):
    for l in open(f):
        t = json.loads(l); t = t if isinstance(t, str) else t.get('text', '')
        if t: docs.append(np.asarray(tok.encode(t, add_special_tokens=False).ids, dtype=np.uint16))
rng = np.random.default_rng(0)
def write(d, parts, name):
    os.makedirs(f'{out}/{name}', exist_ok=True)
    a = np.concatenate([x for p in parts for x in (np.zeros(1, np.uint16), p)] + [np.zeros(1, np.uint16)])
    a.tofile(f'{out}/{name}/part0000.u16'); return len(a)
order = [docs[i] for r in range(rep) for i in rng.permutation(len(docs))]
n1 = write(out, order, 'real')
longs, cur = [], []
for d in order:
    cur.append(d)
    if sum(map(len, cur)) >= 20000: longs.append(np.concatenate(cur)); cur = []
n2 = write(out, longs, 'long16k')
L = np.asarray([len(d) for d in docs])
print(json.dumps(dict(docs=len(docs), tokens_real=n1, tokens_long=n2, doc_len_p50=int(np.median(L)), doc_len_p90=int(np.percentile(L, 90)), long_docs=len(longs))))
