#!/usr/bin/env python3
"""Near-duplicate removal for one domain before build_reels_next.py (CPU only, numpy).

MinHash over word 5-gram shingles, 112 hashes = 14 bands x 8 rows (the FineWeb setting, Jaccard threshold ~0.75),
union-find over band collisions; inside each cluster the first document is kept and the others are listed.
Output: a sorted uint64 .npy of build_reels_next.doc_hash() values for --drop-hashes (merge several with --merge).
The text is hashed exactly as the builder hashes it: control strings stripped first (--tokenizer), blake2b-64.

usage: neardup_minhash.py OUT.npy INPUT [INPUT ...] [--tokenizer tok.json] [--field text]
       neardup_minhash.py --merge OUT.npy A.npy B.npy ...
       neardup_minhash.py --selftest
Memory: about 14 x 8 bytes per document plus the band tables; run per domain (or per shard of a large domain).
"""
import argparse, glob, hashlib, json, re, sys
import numpy as np

WORD = re.compile(r'[㐀-鿿]|[^\W_]+', re.UNICODE)
BANDS, ROWS, SHINGLE = 14, 8, 5
NH = BANDS * ROWS
_rng = np.random.default_rng(20261128)
A = (_rng.integers(1, 2**63, NH, dtype=np.uint64) * 2 + 1).astype(np.uint64)   # odd multipliers
B = _rng.integers(0, 2**63, NH, dtype=np.uint64)


def doc_hash(text):      # identical to build_reels_next.doc_hash
    return int.from_bytes(hashlib.blake2b(text.encode('utf-8', 'replace'), digest_size=8).digest(), 'little')


def shingles(text):
    w = WORD.findall(text.lower())
    if len(w) < SHINGLE:
        w = w + [''] * (SHINGLE - len(w))
    grams = {' '.join(w[i:i + SHINGLE]) for i in range(len(w) - SHINGLE + 1)}
    return np.fromiter((int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), 'little') for g in grams),
                       dtype=np.uint64, count=len(grams))


def minhash(text):
    s = shingles(text)
    with np.errstate(over='ignore'):
        h = (s[None, :] * A[:, None] + B[:, None]) >> np.uint64(11)      # multiply-shift family, mod 2^64 by design
    return h.min(axis=1)


class UF:
    def __init__(s, n): s.p = list(range(n))
    def find(s, x):
        while s.p[x] != x:
            s.p[x] = s.p[s.p[x]]; x = s.p[x]
        return x
    def union(s, a, b):
        a, b = s.find(a), s.find(b)
        if a != b: s.p[max(a, b)] = min(a, b)      # the earlier document stays the root (kept)


def texts_from(paths, field):
    for p in paths:
        if p.endswith('.parquet'):
            import pyarrow.parquet as pq
            for b in pq.ParquetFile(p).iter_batches(batch_size=512, columns=[field]):
                yield from (r[field] or '' for r in b.to_pylist())
        else:
            for line in open(p):
                r = json.loads(line); yield r.get(field) or r.get('content') or ''


def strip_controls(text, controls):
    for c in controls:
        if c in text: text = text.replace(c, '')
    return text


def find_dups(texts):
    sigs = np.stack([minhash(t) for t in texts]) if texts else np.zeros((0, NH), np.uint64)
    uf = UF(len(texts))
    for b in range(BANDS):
        table = {}
        for i, key in enumerate(map(bytes, sigs[:, b * ROWS:(b + 1) * ROWS])):
            j = table.setdefault(key, i)
            if j != i: uf.union(i, j)
    return [i for i in range(len(texts)) if uf.find(i) != i]


def selftest():
    base = ('The quick brown fox jumps over the lazy dog near the river bank while the farmer watches from his porch and '
            'the children play football in the field behind the old red barn on a sunny afternoon in late summer. ') * 2
    near = base.replace('sunny', 'bright')
    other = ('Photosynthesis converts light energy into chemical energy stored in glucose; chlorophyll absorbs red and '
             'blue light, and the Calvin cycle fixes carbon dioxide in the stroma of the chloroplast. ') * 2
    d = find_dups([base, other, near, base])
    assert d == [2, 3], d
    print('neardup selftest OK: dropped', d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', nargs='?'); ap.add_argument('inputs', nargs='*')
    ap.add_argument('--tokenizer', default=''); ap.add_argument('--field', default='text')
    ap.add_argument('--merge', action='store_true'); ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.merge:
        t = np.unique(np.concatenate([np.load(f) for f in a.inputs])); np.save(a.out, t); print('MERGED', len(t)); return
    controls = ()
    if a.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(a.tokenizer)
        controls = tuple(sorted((t.content for t in tok.get_added_tokens_decoder().values()), key=len, reverse=True))
    paths = sorted(p for x in a.inputs for p in glob.glob(x))
    texts = [strip_controls(t, controls) for t in texts_from(paths, a.field) if t and t.strip()]
    drop = find_dups(texts)
    h = np.unique(np.asarray([doc_hash(texts[i]) for i in drop], dtype=np.uint64))
    np.save(a.out, h)
    print(json.dumps(dict(docs=len(texts), near_duplicates=len(drop), share=round(len(drop) / max(1, len(texts)), 4), out=a.out)))


if __name__ == '__main__':
    main()
