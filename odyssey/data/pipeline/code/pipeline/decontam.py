#!/usr/bin/env python3
"""decontam.py - 13-gram benchmark decontamination (extends the index of build_reels_next.py; tokenizer-independent).

Word unit = the same as build_reels_next / quality_next: one CJK character, or a run of letters/digits; lower-cased, NFKC,
Arabic diacritics and tatweel removed. A 13-gram of a benchmark item = 13 consecutive words.

  decontam.py build --out /opt/pretrain_next/data500b/decon/index13.npz [--extra-dir DIR] [--generic-items 25]
      Reads every benchmark text file (one item per line): /opt/evals17/decon/*.txt, /opt/evals17/decon18/*.txt and
      --extra-dir/*.txt (harder / new sets fetched by fetch_evalsets.py: Arabic, olympiad maths, IF, long-context ...).
      13-grams that occur in >= --generic-items distinct items are generic phrasing ("which of the following is ...")
      and are left out (counted in the index meta). Writes sorted uint64 grams + the benchmark id of each gram.
  decontam.py scan --index index13.npz --in-root /opt/pretrain_next/data500b/clean --work /opt/pretrain_next/data500b/decon/scan \
                   [--groups zh,ar] [--procs 24] [--min-hits 1] [--materialize OUT_ROOT]
      For every finished shard (part-*.jsonl.zst with .fdone or .ddone): per document the number of benchmark 13-grams and
      which benchmarks; documents with >= --min-hits hits are dropped. Writes work/<group>__<source>__<shard>.npz (keep mask,
      hits), work/hits_samples.jsonl (matched spans for reading) and work/DECON_MANIFEST.json (per source and benchmark).
  decontam.py --selftest
CJK: an all-Chinese 13-character window counts only if the next 13 characters also hit (26-char match).
Default min-hits 1 ("when in doubt, drop"). Long books with a single quoted 13-gram are also dropped at this setting;
the manifest reports how many tokens that costs per source so the threshold can be revisited with evidence.
"""
import argparse, collections, glob, io, json, os, re, sys, time, unicodedata, multiprocessing as mp
import numpy as np

N = 13
LM_MIN_HITS = 20   # data1t_v2
WORD = re.compile(r'[㐀-鿿豈-﫿]|[^\W_]+', re.UNICODE)
AR_DIAC = re.compile('[ؐ-ًؚ-ٰٟۖ-ۭـ]')
POW = np.array([pow(0x9E3779B97F4A7C15, i, 1 << 64) for i in range(N)], dtype=np.uint64)
EVAL_DIRS = ['/opt/evals17/decon', '/opt/evals17/decon18']


def words(text):
    t = AR_DIAC.sub('', unicodedata.normalize('NFKC', text).lower())
    return WORD.findall(t)


def grams(text, cache):
    w = words(text)
    if len(w) < N:
        return np.empty(0, np.uint64), w
    import xxhash
    ids = np.empty(len(w), np.uint64)
    for i, x in enumerate(w):
        v = cache.get(x)
        if v is None:
            v = xxhash.xxh64_intdigest(x.encode())
            if len(cache) < 3_000_000: cache[x] = v
        ids[i] = v
    n = len(ids) - N + 1; out = np.zeros(n, np.uint64)
    with np.errstate(over='ignore'):
        for j in range(N):
            out += ids[j:j + n] * POW[j]
    return out, w


def cmd_build(a):
    files = []
    for d in EVAL_DIRS + ([a.extra_dir] if a.extra_dir else []):
        files += sorted(glob.glob(f'{d}/*.txt'))
    names = []; all_g = []; all_b = []; all_item = []; cache = {}; item_no = 0; per = {}
    for f in files:
        b = os.path.basename(f)[:-4]
        if b in names:
            b = b + '_' + os.path.basename(os.path.dirname(f))
        names.append(b); bi = len(names) - 1; cnt = 0
        for line in open(f, errors='replace'):
            if len(line) < 40:
                continue
            g, _ = grams(line, cache)
            if len(g):
                g = np.unique(g); all_g.append(g); all_b.append(np.full(len(g), bi, np.uint16)); all_item.append(np.full(len(g), item_no, np.int64))
                item_no += 1; cnt += 1
        per[b] = cnt
    G = np.concatenate(all_g); Bn = np.concatenate(all_b); I = np.concatenate(all_item)
    order = np.lexsort((I, G)); G, Bn, I = G[order], Bn[order], I[order]
    start = np.flatnonzero(np.r_[True, G[1:] != G[:-1]])
    n_items = np.diff(np.r_[start, len(G)])                 # items are unique per gram group (np.unique per item)
    keep = n_items < a.generic_items
    ug, ub = G[start][keep], Bn[start][keep]
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    np.savez(a.out, grams=ug, bench=ub, names=np.array(names))
    meta = dict(files=files, items_per_benchmark=per, grams=int(len(ug)), generic_dropped=int((~keep).sum()), generic_items=a.generic_items)
    json.dump(meta, open(a.out[:-4] + '.meta.json', 'w'), indent=1)
    print('INDEX', json.dumps(dict(benchmarks=len(names), items=item_no, grams=int(len(ug)), generic_dropped=int((~keep).sum()))))


class S:
    grams = bench = names = None
    bits = None          # speedup 2026-12-01: optional membership bitmap over the top BITMAP_BITS bits of every index gram


BITMAP_BITS = 30


def build_bits():
    """speedup 2026-12-01 (env DECON_BITMAP=1): exact prefilter. A document gram can only be in the index if the bit of its top 30 bits
    is set (no false negatives), so searchsorted only runs on those candidates; m (and pos[m]) are identical to the plain path."""
    h = (S.grams >> np.uint64(64 - BITMAP_BITS)).astype(np.int64)
    bits = np.zeros(1 << (BITMAP_BITS - 3), np.uint8)
    np.bitwise_or.at(bits, h >> 3, (np.uint8(1) << (h & 7).astype(np.uint8)))
    S.bits = bits


def lookup(g):
    """(pos, m): m[i] = gram g[i] is in the index, pos[i] its index position (only meaningful where m)."""
    if S.bits is None:
        pos = np.searchsorted(S.grams, g); pos[pos >= len(S.grams)] = 0
        return pos, S.grams[pos] == g
    h = (g >> np.uint64(64 - BITMAP_BITS)).astype(np.int64)
    ci = np.flatnonzero((S.bits[h >> 3] >> (h & 7).astype(np.uint8)) & 1)
    pos = np.zeros(len(g), np.int64); m = np.zeros(len(g), bool)
    if len(ci):
        p2 = np.searchsorted(S.grams, g[ci]); p2[p2 >= len(S.grams)] = 0
        m[ci] = S.grams[p2] == g[ci]; pos[ci] = p2
    return pos, m


def read_lines(path):
    import zstandard as zstd
    with open(path, 'rb') as fh:
        yield from io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding='utf-8', errors='replace')


def scan_shard(args):
    path, out, min_hits, mat = args
    if os.path.exists(out):
        return out, 'skip', None
    cache = {}; keep = []; hits = []; per_b = collections.Counter(); samples = []
    wr = None
    if mat:
        import zstandard as zstd
        os.makedirs(os.path.dirname(mat), exist_ok=True)
        fh = open(mat + '.tmp', 'wb'); wr = zstd.ZstdCompressor(level=6, threads=1).stream_writer(fh)
    for line in read_lines(path):
        rec = json.loads(line)
        g, w = grams(rec['text'], cache)
        if len(g):
            pos, m = lookup(g)
            if m.any():                      # an all-CJK 13-gram is only 13 characters (proverbs, slogans): require 26 chars
                cjk = np.fromiter((len(x) == 1 and '\u3400' <= x <= '\u9fff' for x in w), bool, len(w))
                cs = np.r_[0, np.cumsum(cjk)]; win = (cs[N:] - cs[:-N]) == N
                nxt = np.zeros(len(m), bool); nxt[:max(0, len(m) - N)] = m[N:]          # fix 2026-11-30: docs with < N grams crashed (len mismatch)
                m = m & (~win | nxt)
                short = np.fromiter((len(x) <= 2 and not ('\u3400' <= x[:1] <= '\u9fff') for x in w), bool, len(w))
                ss = np.r_[0, np.cumsum(short)]
                m = m & ((ss[N:] - ss[:-N]) < N - 2)      # alphabet / digit runs ("a b c d ...") are not evidence
            h = int(m.sum())
        else:
            h = 0
        hits.append(h)
        drop = h >= min_hits
        if drop:                             # data1t_v2: held-out LM docs (vs_lm_*, vs_probes_eot_doc) need >= LM_MIN_HITS grams: their boilerplate
            bn = S.names[S.bench[pos[m]]]     # 13-grams ("if you're behind a web filter ...") must not drop the web; benchmark items keep min-hits
            strict = int(sum(1 for x in bn if not str(x).startswith(('vs_lm_', 'vs_probes_eot_doc'))))
            drop = strict >= min_hits or (h - strict) >= LM_MIN_HITS
        if drop:
            keep.append(False)
            bs = collections.Counter(S.names[S.bench[pos[m]]].tolist()); per_b.update(bs.keys())
            if len(samples) < 20:
                i = int(np.flatnonzero(m)[0])
                samples.append(dict(id=rec.get('id'), hits=h, bench=dict(bs.most_common(3)), span=' '.join(w[max(0, i - 5):i + N + 5])))
        else:
            keep.append(True)
            if wr:
                wr.write(line.encode() if line.endswith('\n') else (line + '\n').encode())
    if wr:
        wr.close(); fh.close(); os.replace(mat + '.tmp', mat); open(mat + '.cdone', 'w').write('ok\n')
    np.savez(out + '.tmp.npz', keep=np.array(keep, bool), hits=np.array(hits, np.int32))
    os.replace(out + '.tmp.npz', out)
    return out, sum(not k for k in keep), dict(per_b=dict(per_b), samples=samples, docs=len(keep))


def cmd_scan(a):
    z = np.load(a.index); S.grams, S.bench, S.names = z['grams'], z['bench'], z['names']
    if os.environ.get('DECON_BITMAP', '0') == '1': build_bits()      # built once in the parent; forked workers share the pages
    os.makedirs(a.work, exist_ok=True)
    groups = a.groups.split(',') if a.groups else None
    jobs = []
    for d in sorted(glob.glob(f'{a.in_root}/*/*')):
        g, s = d.rstrip('/').split('/')[-2:]
        if groups and g not in groups: continue
        for p in sorted(glob.glob(f'{d}/part-*.jsonl.zst')):
            if not (os.path.exists(p + '.fdone') or os.path.exists(p + '.ddone')): continue
            mat = f'{a.materialize}/{g}/{s}/{os.path.basename(p)}' if a.materialize else ''
            jobs.append((p, f'{a.work}/{g}__{s}__{os.path.basename(p)}.npz', a.min_hits, mat))
    print('SCAN jobs', len(jobs), 'index grams', len(S.grams), flush=True)
    agg = json.load(open(f'{a.work}/DECON_MANIFEST.json')) if os.path.exists(f'{a.work}/DECON_MANIFEST.json') else dict(sources={})
    sf = open(f'{a.work}/hits_samples.jsonl', 'a')
    with mp.get_context('fork').Pool(a.procs) as pool:
        for i, (o, nd, info) in enumerate(pool.imap_unordered(scan_shard, jobs)):
            if info:
                g, s, _ = os.path.basename(o).split('__', 2)
                src = agg['sources'].setdefault(f'{g}/{s}', dict(docs=0, dropped=0, benchmarks={}))
                src['docs'] += info['docs']; src['dropped'] += nd
                for b, c in info['per_b'].items(): src['benchmarks'][b] = src['benchmarks'].get(b, 0) + c
                for x in info['samples']: sf.write(json.dumps(dict(source=f'{g}/{s}', **x), ensure_ascii=False) + '\n')
            if i % 20 == 0 or i == len(jobs) - 1:
                print(f'[{time.strftime("%H:%M:%S")}] {i + 1}/{len(jobs)} {os.path.basename(o)} dropped={nd}', flush=True)
                json.dump(agg, open(f'{a.work}/DECON_MANIFEST.json', 'w'), indent=1, ensure_ascii=False)
    json.dump(agg, open(f'{a.work}/DECON_MANIFEST.json', 'w'), indent=1, ensure_ascii=False)
    print('SCAN_DONE', json.dumps({k: v['dropped'] for k, v in agg['sources'].items()}))


def selftest():
    item = 'Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?'
    cache = {}
    g, _ = grams(item, cache); S.grams = np.unique(g); S.bench = np.zeros(len(S.grams), np.uint16); S.names = np.array(['gsm8k'])
    doc_hit = 'Some forum post. ' + item.upper() + ' I think the answer is 72.'
    doc_ok = 'Natalia sold clips to many friends and later wrote a book about her small business, which became popular in the town.'
    for d, want in ((doc_hit, True), (doc_ok, False)):
        gg, _ = grams(d, cache)
        pos = np.searchsorted(S.grams, gg); pos[pos >= len(S.grams)] = 0
        assert bool((S.grams[pos] == gg).sum()) == want, d
    zh = '小明有三个苹果，又买了五个，然后送给同学两个，请问他现在一共有几个苹果？'
    g2, _ = grams(zh, cache); assert len(g2) > 0
    print('decontam selftest OK')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', nargs='?', choices=['build', 'scan'])
    ap.add_argument('--out', default='/opt/pretrain_next/data500b/decon/index13.npz'); ap.add_argument('--extra-dir', default='/opt/pretrain_next/data500b/decon/extra')
    ap.add_argument('--generic-items', type=int, default=25)
    ap.add_argument('--index', default='/opt/pretrain_next/data500b/decon/index13.npz'); ap.add_argument('--in-root', default='/opt/pretrain_next/data500b/clean')
    ap.add_argument('--work', default='/opt/pretrain_next/data500b/decon/scan'); ap.add_argument('--groups', default='')
    ap.add_argument('--procs', type=int, default=24); ap.add_argument('--min-hits', type=int, default=1); ap.add_argument('--materialize', default='')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest: return selftest()
    dict(build=cmd_build, scan=cmd_scan)[a.cmd](a)


if __name__ == '__main__':
    main()
