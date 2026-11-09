#!/usr/bin/env python3
"""Full-pool near-duplicate map of the candidate 7B domains, within and ACROSS domains.

Each reel domain was de-duplicated only within itself (exact hash) when built, so the same page can sit in several
domains (a Wikipedia article in wiki13 and dclm13, a FineWeb-Edu page in fwedu13 and dclm16f), and the mix then repeats
it more often than planned. Sample-vs-sample comparisons cannot see this (a duplicate in a 10M-doc domain is almost
never in a 20K sample), so every document is fingerprinted:

  sketch  for every document in every domain (this pod's files): the first 1,500 tokens are decoded, lower-cased word
          5-grams are hashed, and 4 independent MinHash values are kept (P[two docs share at least one] = 1-(1-J)^4:
          0.998 at Jaccard 0.8, 0.76 at 0.3). Written to OUT/sketch/<domain>.npz (keys uint64 [n,4], file id, start).
  match   (vectorized) documents sharing a key with a document of another (or the same) domain are candidates; up to
          --verify candidates per domain pair are checked with exact 5-gram Jaccard on the decoded text, giving a
          precision per pair; reported rates are candidate rates x precision (Jaccard >= 0.8). 'within' is the raw
          candidate rate inside a domain (not verified).
Run on each pod over its own files; the per-pod sketches are reused for the global dedup of the final selection.
usage: dedup17.py sketch --domains a,b,... --out DIR [--workers 64]
       dedup17.py match --out DIR [--verify 300]
"""
import argparse, glob, json, os, random, re, sys, zlib
from collections import defaultdict
from multiprocessing import Pool
import numpy as np

ROOTS = ['/opt/data16/reels', '/opt/data14/reels', '/opt/data14/reels15', '/opt/data13/reels',
         '/opt/keyframe-v12-20261106/reels', '/opt/keyframe-v12-20261106/reels_f']
NH, P = 4, (1 << 61) - 1
_r = np.random.default_rng(17)
HA = _r.integers(1, P, NH, dtype=np.uint64); HB = _r.integers(0, P, NH, dtype=np.uint64)
WORD = re.compile(r'\w+', re.U)
TOK = None
HEAD = 1500


def setup():
    global TOK
    from tokenizers import Tokenizer
    TOK = Tokenizer.from_file('/opt/keyframe-v12-20261106/tok/bpe49152.json')


def root_of(dom):
    for r in ROOTS:
        if glob.glob(f'{r}/{dom}/*.u16'):
            return r
    return None


def shingle_set(text):
    w = WORD.findall(text.lower())
    return {zlib.crc32(' '.join(w[i:i + 5]).encode()) for i in range(max(0, len(w) - 4))}


def sketch_file(arg):
    path, fid = arg
    m = np.memmap(path, dtype=np.uint16, mode='r')
    starts = np.flatnonzero(m == 0)
    keys, st = [], []
    for k in range(0, len(starts), 2048):
        ss = starts[k:k + 2048]
        ends = np.append(starts[k + 1:k + 2049], len(m))[:len(ss)]
        spans = [(int(s) + 1, int(min(e, s + 1 + HEAD))) for s, e in zip(ss, ends) if e - s > 30]
        texts = TOK.decode_batch([m[a:b].tolist() for a, b in spans])
        for (a, b), t in zip(spans, texts):
            sh = shingle_set(t)
            if len(sh) < 10:
                continue
            x = np.fromiter(sh, dtype=np.uint64)
            keys.append(((np.outer(x, HA) + HB) % P).min(0)); st.append(a)
    return fid, (np.asarray(keys, dtype=np.uint64).reshape(-1, NH), np.asarray(st, dtype=np.int64))


def sketch(a):
    os.makedirs(f'{a.out}/sketch', exist_ok=True)
    with Pool(a.workers, initializer=setup) as pool:
        for dom in a.domains.split(','):
            dst = f'{a.out}/sketch/{dom}.npz'
            r = root_of(dom)
            if os.path.exists(dst) or r is None:
                print('SKIP', dom, 'exists' if r else 'missing', flush=True); continue
            files = sorted(f for f in glob.glob(f'{r}/{dom}/*.u16') if os.path.getsize(f) >= 64)   # some reels are empty
            res = dict(pool.imap_unordered(sketch_file, [(f, i) for i, f in enumerate(files)]))
            K = np.concatenate([res[i][0] for i in range(len(files))]) if files else np.zeros((0, NH), np.uint64)
            S = np.concatenate([res[i][1] for i in range(len(files))])
            F = np.concatenate([np.full(len(res[i][1]), i, np.int32) for i in range(len(files))])
            np.savez(dst, keys=K, start=S, fid=F, files=np.asarray([os.path.relpath(f, '/') for f in files]))
            print('SKETCHED', dom, len(K), 'docs', flush=True)


def text_at(path, start):
    m = np.memmap('/' + path, dtype=np.uint16, mode='r')
    z = np.flatnonzero(m[start:start + 400000] == 0)
    e = start + (int(z[0]) if len(z) else 400000)
    return TOK.decode(m[start:min(e, start + HEAD)].tolist())


def match(a):
    """Vectorized: per key column, sort all (key, domain) pairs of all documents, OR together a domain bitmask per group
    of equal keys, and give each document the domains it collides with. Memory ~ 20 bytes x docs per column."""
    setup()
    sk = {os.path.basename(f)[:-4]: np.load(f) for f in sorted(glob.glob(f'{a.out}/sketch/*.npz'))}
    doms = sorted(sk); assert len(doms) <= 63
    n = np.asarray([len(sk[d]['keys']) for d in doms]); off = np.r_[0, np.cumsum(n)]
    D = np.concatenate([np.full(c, i, np.int8) for i, c in enumerate(n)])
    bit = (np.uint64(1) << D.astype(np.uint64))
    other = np.zeros(off[-1], np.uint64)                # domains (other than its own) each doc collides with
    within = np.zeros(off[-1], bool)                    # collides with another doc of its own domain
    for j in range(NH):
        K = np.concatenate([sk[d]['keys'][:, j] for d in doms])
        o = np.lexsort((D, K)); Ks, Ds = K[o], D[o]
        start = np.r_[True, Ks[1:] != Ks[:-1]]
        g = np.cumsum(start) - 1
        mask = np.bitwise_or.reduceat(bit[o], np.flatnonzero(start))
        other[o] |= mask[g] & ~bit[o]
        same = np.r_[False, (Ks[1:] == Ks[:-1]) & (Ds[1:] == Ds[:-1])]
        same |= np.r_[same[1:], False]
        within[o] |= same
        del K, o, Ks, Ds, start, g, mask, same
    # precision: verify sampled (doc, partner) pairs by exact 5-gram Jaccard on decoded text
    rng = np.random.default_rng(17); prec = {}; colsorted = []
    for j in range(NH):
        K = np.concatenate([sk[d]['keys'][:, j] for d in doms]); o = np.argsort(K, kind='stable'); colsorted.append((K[o], o))
    def loc(gi):
        di = int(np.searchsorted(off, gi, side='right') - 1); return doms[di], int(gi - off[di])
    def text(gi):
        d, i = loc(gi); return text_at(str(sk[d]['files'][sk[d]['fid'][i]]), int(sk[d]['start'][i]))
    rep = dict(docs={d: int(c) for d, c in zip(doms, n)}, within={}, cross={}, any_other={}, precision={})
    for di, d in enumerate(doms):
        idx = np.arange(off[di], off[di + 1])
        rep['within'][d] = round(100 * float(within[idx].mean()) if len(idx) else 0, 2)
        rep['cross'][d] = {}
        anyo = np.zeros(len(idx), float)
        for ei, e in enumerate(doms):
            if ei == di:
                continue
            m = (other[idx] >> np.uint64(ei)) & np.uint64(1)
            cand = idx[m.astype(bool)]
            if not len(cand):
                continue
            smp = rng.choice(cand, min(len(cand), a.verify), replace=False); good = 0
            for gi in smp:
                partner = None
                for j in range(NH):
                    Ks, o = colsorted[j]; key = sk[d]['keys'][gi - off[di], j]
                    lo, hi = np.searchsorted(Ks, key), np.searchsorted(Ks, key, side='right')
                    for q in o[lo:hi]:
                        if off[ei] <= q < off[ei + 1]:
                            partner = int(q); break
                    if partner is not None:
                        break
                if partner is None:
                    continue
                si, sj = shingle_set(text(int(gi))), shingle_set(text(partner))
                good += len(si & sj) / max(1, len(si | sj)) >= 0.8
            p = good / len(smp); prec[f'{d}|{e}'] = round(p, 3)
            rate = 100 * len(cand) * p / len(idx)
            if rate >= 0.01:
                rep['cross'][d][e] = round(rate, 2)
            anyo[m.astype(bool)] = np.maximum(anyo[m.astype(bool)], p)
        rep['any_other'][d] = round(100 * float(anyo.mean()) if len(idx) else 0, 2)
        top = sorted(rep['cross'][d].items(), key=lambda x: -x[1])[:5]
        print(f'{d:16s} docs={int(n[di]):>10d} within={rep["within"][d]:6.2f}% elsewhere={rep["any_other"][d]:6.2f}%  top: {top}', flush=True)
    rep['precision'] = prec
    json.dump(rep, open(f'{a.out}/dedup17.json', 'w'), indent=1)
    print('DEDUP17_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['sketch', 'match'])
    ap.add_argument('--domains', default=''); ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=64); ap.add_argument('--verify', type=int, default=300)
    a = ap.parse_args()
    sketch(a) if a.cmd == 'sketch' else match(a)
