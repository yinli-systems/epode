#!/usr/bin/env python3
"""Does the tokenized training data (65K reels) contain items of newly added test sets?

For benchmarks added after the reels were built (the build's 13-token decontamination could not know them). Same rule
as the build (rebuild17.py), a little stricter on evidence: a document is flagged for test item t when it shares at
least max(3, 20%) of t's 13-token windows. Ignored: windows that occur in more than 5 test items (task boilerplate)
and windows with letters in fewer than 7 of their 13 tokens (the first trial flagged pages that merely print the
digits of pi or a number table that a test item also contains).

  index   every line of <decon>/*.txt is one test item -> its 13-token windows (65K tokenizer, rebuild17's hash)
  scan    every <reels>/<domain>/*.u16: window hashes of the whole file, a bitmap prefilter, exact check, then per
          document (documents are separated by token 0) the number of distinct windows shared with each item
  output  <out>: per benchmark and domain the flagged documents and matched items, with decoded examples

usage: decon_scan18.py --decon /opt/evals17/decon18 --reels /opt/data17/reels65 --out /opt/data17/decon_scan18.json [--workers 20]
"""
import argparse, glob, json, multiprocessing as mp, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rebuild17 as R

N, FRAC, MIN_WIN, BITS, MIN_ALPHA = 13, 0.2, 3, 27, 7
H = ITEM = NWIN = BM = None


def build_index(decon):
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(R.T65); hs, its, bench, names = [], [], [], []
    alpha = np.zeros(t.get_vocab_size(), dtype=np.int32)      # tokens with a letter: digit strings, tables and grids prove nothing
    for i in range(t.get_vocab_size()):                      # on the DECODED token: the vocabulary spells a space as a letter-like mark
        alpha[i] = any(c.isalpha() or c == '\ufffd' for c in t.decode([i], skip_special_tokens=False))
    for f in sorted(glob.glob(f'{decon}/*.txt')):
        lines = [l for l in open(f, errors='ignore').read().splitlines() if len(l) >= 20]
        for e in t.encode_batch(lines, add_special_tokens=False):
            ids = np.asarray(e.ids, dtype=np.int64); h = R.ngram_hashes(ids)
            if len(h):
                c = np.concatenate([[0], np.cumsum(alpha[ids])]); h = h[(c[N:] - c[:-N]) >= MIN_ALPHA]     # letters in at least 7 of the 13 tokens
            h = np.unique(h); hs.append(h); its.append(np.full(len(h), len(bench), dtype=np.int32)); bench.append(len(names))
        names.append(os.path.basename(f)[:-4])
    h = np.concatenate(hs); it = np.concatenate(its)
    u, inv, cnt = np.unique(h, return_inverse=True, return_counts=True)
    keep = cnt[inv] <= 5                                    # boilerplate shared by many items says nothing about one item
    h, it = h[keep], it[keep]
    nwin = np.bincount(it, minlength=len(bench)).astype(np.int32)
    order = np.argsort(h, kind='stable'); h, it = h[order], it[order]
    first = np.concatenate([[True], h[1:] != h[:-1]])        # a window shared by 2-5 items counts for the first of them
    h, it = h[first], it[first]
    bm = np.zeros(1 << BITS, dtype=bool); bm[(h & np.uint64((1 << BITS) - 1)).astype(np.int64)] = True
    return h, it, nwin, bm, np.array(bench, dtype=np.int32), names


def scan(path):
    a = np.memmap(path, dtype=np.uint16, mode='r'); n = len(a); out = []; raw = 0
    if n < N + 1:
        return path, 0, n, out
    ids = np.asarray(a)
    cut = np.flatnonzero(ids == 0)
    CH = 4_000_000
    pos_all, item_all, hash_all = [], [], []
    for s in range(0, n - N + 1, CH):
        h = R.ngram_hashes(ids[s:min(n, s + CH + N - 1)])
        c = np.flatnonzero(BM[(h & np.uint64((1 << BITS) - 1)).astype(np.int64)])
        if len(c):
            hc = h[c]; p = np.minimum(np.searchsorted(H, hc), len(H) - 1); ok = H[p] == hc
            if ok.any():
                pos_all.append(c[ok] + s); item_all.append(ITEM[p[ok]]); hash_all.append(hc[ok])
    if pos_all:
        pos = np.concatenate(pos_all); item = np.concatenate(item_all); hh = np.concatenate(hash_all); raw = len(pos)
        doc = np.searchsorted(cut, pos, side='right')        # document index of each matched window
        key = np.stack([doc.astype(np.int64), item.astype(np.int64), hh.astype(np.int64)], 1)
        key = np.unique(key, axis=0)                         # distinct windows per (document, item)
        di, first, cnt = np.unique(key[:, :2], axis=0, return_index=True, return_counts=True)
        for (d, it), c in zip(di, cnt):
            if c >= max(MIN_WIN, FRAC * NWIN[it]):
                p0 = int(pos[(doc == d) & (item == it)][0])
                out.append((int(d), int(it), int(c), int(NWIN[it]), p0))
    return path, raw, n, out[:300]


def main():
    global H, ITEM, NWIN, BM
    ap = argparse.ArgumentParser(); ap.add_argument('--decon', required=True); ap.add_argument('--reels', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=20); ap.add_argument('--domains', default='')
    a = ap.parse_args(); t0 = time.time()
    H, ITEM, NWIN, BM, BENCH, names = build_index(a.decon)
    print('INDEX items', len(NWIN), 'windows', len(H), 'benchmarks', names, round(time.time() - t0), 's', flush=True)
    doms = a.domains.split(',') if a.domains else sorted(d for d in os.listdir(a.reels) if os.path.isdir(f'{a.reels}/{d}'))
    files = [f for d in doms for f in sorted(glob.glob(f'{a.reels}/{d}/*.u16')) if os.path.getsize(f) >= 2 * (N + 1)]
    print('SCAN', len(files), 'files in', len(doms), 'domains', round(sum(os.path.getsize(f) for f in files) / 2e9, 1), 'B tokens', flush=True)
    res = {}; flagged = []; ntok = 0; done = 0
    with mp.Pool(a.workers) as pool:                         # the index is inherited by fork
        for path, raw, n, out in pool.imap_unordered(scan, files, chunksize=8):
            dom = os.path.basename(os.path.dirname(path)); ntok += n; done += 1
            r = res.setdefault(dom, dict(tokens=0, raw_windows=0, flagged_docs=0, by_bench={}))
            r['tokens'] += n; r['raw_windows'] += raw
            for d, it, c, nw, p0 in out:
                b = names[BENCH[it]]; r['flagged_docs'] += 1; r['by_bench'][b] = r['by_bench'].get(b, 0) + 1
                flagged.append(dict(domain=dom, file=os.path.basename(path), doc=d, bench=b, item=it, windows=c, item_windows=nw, pos=p0, path=path))
            if done % 5000 == 0:
                print('PROGRESS', done, 'of', len(files), 'files', round(ntok / 1e9, 1), 'B tokens', round(time.time() - t0), 's  flagged', len(flagged), flush=True)
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(R.T65)
    for f in sorted(flagged, key=lambda x: -x['windows'])[:400]:      # decoded evidence for the strongest matches
        arr = np.memmap(f['path'], dtype=np.uint16, mode='r')
        f['text'] = t.decode(np.asarray(arr[max(0, f['pos'] - 10):f['pos'] + 110]).tolist(), skip_special_tokens=False)[:500]
    for f in flagged:
        f.pop('path', None)
    by_bench = {}
    for f in flagged:
        b = by_bench.setdefault(f['bench'], dict(flagged_docs=0, items=set(), domains={}))
        b['flagged_docs'] += 1; b['items'].add(f['item']); b['domains'][f['domain']] = b['domains'].get(f['domain'], 0) + 1
    summ = {b: dict(flagged_docs=v['flagged_docs'], distinct_items=len(v['items']), domains=dict(sorted(v['domains'].items(), key=lambda x: -x[1])[:12])) for b, v in by_bench.items()}
    hit_items = {b: sorted(v['items']) for b, v in by_bench.items()}   # complete, unlike the evidence list below
    json.dump(dict(names=names, items=int(len(NWIN)), windows=int(len(H)), tokens=ntok, files=len(files), seconds=round(time.time() - t0), by_bench=summ,
                   hit_items=hit_items,
                   by_domain={d: r for d, r in res.items() if r['flagged_docs'] or r['raw_windows']}, flagged=sorted(flagged, key=lambda x: -x['windows'])[:3000]),
              open(a.out, 'w'), indent=1, ensure_ascii=False)
    print('SCAN18_DONE', round(ntok / 1e9, 1), 'B tokens', round(time.time() - t0), 's  flagged docs', len(flagged), json.dumps(summ)[:1500], flush=True)


if __name__ == '__main__':
    main()
