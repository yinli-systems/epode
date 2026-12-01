#!/usr/bin/env python3
"""neardup_join.py - joint exact + near-duplicate removal across ALL sources (extends pretrain_next/code/neardup_minhash.py).

Same MinHash setting as neardup_minhash.py (word 5-gram shingles, 112 hashes = 14 bands x 8 rows, Jaccard ~0.75; CJK characters
are words, Arabic diacritics/tatweel removed first), but
  * vectorised shingle hashing (word hashes combined with a polynomial in numpy, like the 13-gram index of build_reels_next)
    so it scales to hundreds of millions of documents;
  * one extra "band" = the exact canonical hash qf.h64 written by filter_docs.py (exact dups across shards / sources);
  * clusters are built over every source at once, and inside a cluster the document of the highest-priority source survives
    (priority order below, or --priority FILE with one source name per line, best first); ties -> earlier shard/line;
  * output is a keep-mask per shard (no text is rewritten unless --materialize), plus the cluster size of every kept document
    (meta signal: very popular texts are often boilerplate; also used for the "repeat at most N" rule of the final mix).

Three resumable steps (each skips finished shards):
  neardup_join.py sig     --clean-root /opt/pretrain_next/data500b/clean --work /opt/pretrain_next/data500b/dedup [--groups zh,ar] [--procs 24]
  neardup_join.py cluster --work /opt/pretrain_next/data500b/dedup [--priority prio.txt]
  neardup_join.py apply   --work /opt/pretrain_next/data500b/dedup [--materialize OUT_ROOT] [--procs 16]
  neardup_join.py --selftest
`sig` reads clean/<group>/<source>/part-*.jsonl.zst (filter_docs output) and writes work/sig/<group>__<source>__<shard>.npz
(15 uint64 keys per doc). `cluster` loads all keys (about 130 bytes per doc in RAM: 400M docs ~ 55 GB, fine on this pod),
runs min-label propagation over the 15 bands until stable, and writes work/keep/<...>.npz (keep mask + cluster size) and
work/DEDUP_MANIFEST.json (per source: docs, kept, dropped as exact / near, dropped in favour of which sources).
`apply --materialize OUT` writes OUT/<group>/<source>/part-*.jsonl.zst with only kept docs and qf.dup_cluster added.
"""
import argparse, collections, glob, io, json, os, re, sys, time, multiprocessing as mp
import numpy as np

BANDS, ROWS, SHINGLE = 14, 8, 5
NH = BANDS * ROWS
_rng = np.random.default_rng(20261128)                     # same seed / family as neardup_minhash.py
A = (_rng.integers(1, 2**63, NH, dtype=np.uint64) * 2 + 1).astype(np.uint64)
B = _rng.integers(0, 2**63, NH, dtype=np.uint64)
POW = np.array([pow(0x9E3779B97F4A7C15, i, 1 << 64) for i in range(SHINGLE)], dtype=np.uint64)
WORD = re.compile(r'[㐀-鿿豈-﫿]|[^\W_]+', re.UNICODE)
AR_DIAC = re.compile('[ؐ-ًؚ-ٰٟۖ-ۭـ]')
MAX_SHINGLES = 400_000          # long books: evenly spaced sample of shingles (MinHash of a subsample; documented)

# best first. Sources not listed rank after all listed ones, ordered by group then name.
DEFAULT_PRIORITY = """
wikipedia wikipedia_zh wikipedia_ar wikibooks wikisource libretexts openstax oercommons pressbooks doab gutenberg open_arabic_books
pes2o arxiv_papers amt_arxiv peps stackexchange
qa_numinamath15 qa_deepmath103k qa_openmathinstruct2 qa_mathinstruct qa_metamathqa lean_workbook lean_numina algstack_formal amt_web
stack_edu qa_apps qa_code_contests qa_opencodereasoning qa_swe_bench_train qa_swe_gym qa_swe_rebench commitpackft starcoderdata
cci3_hq cci4_zh fineweb_edu fw2 aw24 hplt
""".split()
GROUP_ORDER = ['en_ref', 'math', 'code', 'zh', 'ar', 'en_web']


def word_hash_array(words, cache):
    out = np.empty(len(words), dtype=np.uint64)
    import xxhash
    for i, w in enumerate(words):
        v = cache.get(w)
        if v is None:
            v = xxhash.xxh64_intdigest(w.encode())
            if len(cache) < 2_000_000:
                cache[w] = v
        out[i] = v
    return out


def signature(text, cache):
    if any('\u0600' <= c <= '\u06ff' for c in text[:500]):
        text = AR_DIAC.sub('', text)
    words = WORD.findall(text.lower())
    if len(words) < SHINGLE:
        words = words + [''] * (SHINGLE - len(words))
    wh = word_hash_array(words, cache)
    n = len(wh) - SHINGLE + 1
    sh = np.zeros(n, dtype=np.uint64)
    with np.errstate(over='ignore'):
        for j in range(SHINGLE):
            sh += wh[j:j + n] * POW[j]
        sh = np.unique(sh)
        if len(sh) > MAX_SHINGLES:
            sh = sh[np.linspace(0, len(sh) - 1, MAX_SHINGLES).astype(np.int64)]
        mins = np.full(NH, np.iinfo(np.uint64).max, dtype=np.uint64)
        for s in range(0, len(sh), 20000):
            c = sh[s:s + 20000]
            h = (c[None, :] * A[:, None] + B[:, None]) >> np.uint64(11)
            mins = np.minimum(mins, h.min(axis=1))
    # band key = hash of the 8 rows
    rows = mins.reshape(BANDS, ROWS)
    return np.array([hash_bytes(rows[b].tobytes()) for b in range(BANDS)], dtype=np.uint64)


def hash_bytes(b):
    import xxhash
    return xxhash.xxh64_intdigest(b, seed=7)


def read_lines(path):
    import zstandard as zstd
    with open(path, 'rb') as fh:
        yield from io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding='utf-8', errors='replace')


def sig_shard(args):
    path, out = args
    if os.path.exists(out):
        return out, 'skip'
    cache = {}; keys = []; exact = []
    for line in read_lines(path):
        rec = json.loads(line)
        keys.append(signature(rec['text'], cache))
        h = (rec.get('qf') or {}).get('h64')
        exact.append(int(h, 16) if h else hash_bytes(re.sub(r'\s+', ' ', rec['text'].lower()).encode()))
    k = np.stack(keys) if keys else np.zeros((0, BANDS), np.uint64)
    np.savez(out + '.tmp.npz', keys=k, exact=np.asarray(exact, dtype=np.uint64))
    os.replace(out + '.tmp.npz', out)
    return out, len(keys)


def cmd_sig(a):
    os.makedirs(f'{a.work}/sig', exist_ok=True)
    groups = a.groups.split(',') if a.groups else None
    jobs = []
    for src_dir in sorted(glob.glob(f'{a.clean_root}/*/*')):
        g, s = src_dir.rstrip('/').split('/')[-2:]
        if groups and g not in groups:
            continue
        for p in sorted(glob.glob(f'{src_dir}/part-*.jsonl.zst')):
            if not (os.path.exists(p + '.fdone') or os.path.exists(p + '.cdone')):   # data1t_v2: decon output (.cdone) accepted
                continue                                     # filter_docs not finished on this shard
            jobs.append((p, f'{a.work}/sig/{g}__{s}__{os.path.basename(p)}.npz'))
    print('SIG jobs', len(jobs), flush=True)
    with mp.get_context('fork').Pool(a.procs) as pool:
        for i, (o, n) in enumerate(pool.imap_unordered(sig_shard, jobs)):
            if i % 20 == 0 or i == len(jobs) - 1:
                print(f'[{time.strftime("%H:%M:%S")}] {i + 1}/{len(jobs)} {os.path.basename(o)} {n}', flush=True)


def prio_rank(names, prio_file):
    order = [l.strip() for l in open(prio_file) if l.strip() and not l.startswith('#')] if prio_file else DEFAULT_PRIORITY
    pos = {s: i for i, s in enumerate(order)}
    def key(gs):
        g, s = gs
        return (pos.get(s, len(order)), GROUP_ORDER.index(g) if g in GROUP_ORDER else 99, s)
    return sorted(names, key=key)


def components(cols, n):
    """min-label propagation over the band columns; label = smallest global index in the connected component."""
    label = np.arange(n, dtype=np.int64)
    for it in range(30):
        changed = 0
        for c in cols:
            order = np.argsort(c, kind='stable')
            cs = c[order]; ls = label[order]
            start = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
            gmin = np.minimum.reduceat(ls, start)
            size = np.diff(np.r_[start, len(cs)])
            new = np.repeat(gmin, size)
            upd = new < ls
            if upd.any():
                changed += int(upd.sum())
                label[order[upd]] = new[upd]
        label = label[label]                              # pointer jumping
        while True:
            nl = label[label]
            if (nl == label).all(): break
            label = nl
        print(f'  propagation iter {it}: {changed} labels lowered', flush=True)
        if not changed:
            break
    return label


def _col_groups(c):
    """speedup 2026-12-01: per column, the stable sort order and group starts depend only on the column values, so they are computed once
    (instead of every propagation round) and only groups with >= 2 members are kept (a singleton group never lowers a label).
    Returns (order_m, start_m, size_m) for the multi-member groups, int32 indices when n < 2^31."""
    it = np.int32 if len(c) < 2**31 - 1 else np.int64
    order = np.argsort(c, kind='stable')
    cs = c[order]
    start = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]]); del cs
    size = np.diff(np.r_[start, len(c)])
    multi = size >= 2
    elem = np.repeat(multi, size)                       # element-level mask in sorted order
    order_m = order[elem].astype(it); del order
    size_m = size[multi].astype(it)
    start_m = np.r_[0, np.cumsum(size_m)[:-1]].astype(np.int64) if len(size_m) else np.zeros(0, np.int64)
    return order_m, start_m, size_m


def components_fast(cols, n, threads=8):
    """Same result as components() - identical label array after every column step (same stable order, same groups, same sequential
    Gauss-Seidel update order, same pointer jumping) - with the per-column sort cached and computed in parallel threads (numpy sorting
    releases the GIL). Singleton groups are skipped: for them gmin == own label, so `upd` is always False there."""
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time()
    with ThreadPoolExecutor(max(1, threads)) as ex:
        groups = list(ex.map(_col_groups, cols))
    print(f'  col groups cached in {time.time() - t0:.0f}s; multi-member elements per col: {[len(g[0]) for g in groups]}', flush=True)
    label = np.arange(n, dtype=np.int64)
    for it in range(30):
        changed = 0
        for order, start, size in groups:
            if not len(order): continue
            ls = label[order]
            gmin = np.minimum.reduceat(ls, start)
            new = np.repeat(gmin, size)
            upd = new < ls
            if upd.any():
                changed += int(upd.sum())
                label[order[upd]] = new[upd]
        label = label[label]
        while True:
            nl = label[label]
            if (nl == label).all(): break
            label = nl
        print(f'  propagation iter {it}: {changed} labels lowered', flush=True)
        if not changed:
            break
    return label


def cmd_cluster(a):
    files = sorted(glob.glob(f'{a.work}/sig/*.npz'))
    by_src = collections.defaultdict(list)
    for f in files:
        g, s, shard = os.path.basename(f)[:-4].split('__', 2)
        by_src[(g, s)].append(f)
    srcs = prio_rank(list(by_src), a.priority)
    # fix_blockers 2026-12-01: --frozen-used 'reels_s1/_used/*.txt' -> shards already packed into reels come FIRST (in priority order), so a
    # cluster that touches an already-trained doc keeps THAT doc as representative and its later twins are dropped. Without it a later-signed,
    # higher-priority source (zh: cci3_hq over cci4_zh_high) re-elects the twin in a NEW shard -> trained twice / leaks into held-out.
    used = set()
    for uf in (glob.glob(a.frozen_used) if getattr(a, 'frozen_used', '') else []):
        for l in open(uf):
            p = l.strip()
            if p: g_, s_, sh_ = p.split('/')[-3:]; used.add(f'{g_}__{s_}__{sh_}')
    order = [(gs, f) for gs in srcs for f in sorted(by_src[gs])]
    if used:
        order = [x for x in order if os.path.basename(x[1])[:-4] in used] + [x for x in order if os.path.basename(x[1])[:-4] not in used]
        print('FROZEN_USED shards first:', sum(os.path.basename(f)[:-4] in used for _, f in order), flush=True)
    metas, keys, exact = [], [], []
    for gs, f in order:
            z = np.load(f); metas.append((gs, f, len(z['exact']))); keys.append(z['keys']); exact.append(z['exact'])
    K = np.concatenate(keys) if keys else np.zeros((0, BANDS), np.uint64); E = np.concatenate(exact) if exact else np.zeros(0, np.uint64)
    n = len(E); print('CLUSTER docs', n, 'sources', len(srcs), flush=True)
    # exact first (so exact dups are labelled as such), then exact + bands
    comp = (lambda cols, n: components_fast(cols, n, a.par_cols)) if getattr(a, 'par_cols', 0) else components   # speedup 2026-12-01
    lab_exact = comp([E], n)
    label = comp([E] + [K[:, b].copy() for b in range(BANDS)], n)
    size = np.bincount(label, minlength=n)
    keep = label == np.arange(n)
    src_of = np.concatenate([np.full(m[2], i, dtype=np.int32) for i, m in enumerate(metas)]) if metas else np.zeros(0, np.int32)
    src_idx = {gs: i for i, gs in enumerate(srcs)}
    shard_src = np.array([src_idx[m[0]] for m in metas], dtype=np.int32)
    doc_src = shard_src[src_of] if n else src_of
    os.makedirs(f'{a.work}/keep', exist_ok=True)
    man = dict(docs=int(n), kept=int(keep.sum()), priority=[f'{g}/{s}' for g, s in srcs], sources={})
    off = 0
    for i, (gs, f, m) in enumerate(metas):
        sl = slice(off, off + m)
        np.savez(f'{a.work}/keep/{os.path.basename(f)}', keep=keep[sl], cluster=size[label[sl]].astype(np.int32))
        off += m
    for j, gs in enumerate(srcs):
        sel = doc_src == j
        ex_drop = sel & (lab_exact != np.arange(n))
        near_drop = sel & ~keep & ~ex_drop
        winners = collections.Counter(f'{srcs[k][0]}/{srcs[k][1]}' for k in doc_src[label[sel & ~keep]])
        man['sources'][f'{gs[0]}/{gs[1]}'] = dict(docs=int(sel.sum()), kept=int((sel & keep).sum()), exact_dup=int(ex_drop.sum()),
                                                near_dup=int(near_drop.sum()), lost_to=dict(winners.most_common(8)))
    json.dump(man, open(f'{a.work}/DEDUP_MANIFEST.json', 'w'), indent=1)
    print('CLUSTER_DONE', json.dumps({k: man[k] for k in ('docs', 'kept')}), flush=True)


def apply_shard(args):
    keepf, clean_root, out_root = args
    g, s, shard = os.path.basename(keepf)[:-4].split('__', 2)
    src = f'{clean_root}/{g}/{s}/{shard}'; dst = f'{out_root}/{g}/{s}/{shard}'
    if os.path.exists(dst + '.ddone'):
        return dst, 'skip'
    import zstandard as zstd
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    z = np.load(keepf); keep = z['keep']; cl = z['cluster']
    fh = open(dst + '.tmp', 'wb'); zw = zstd.ZstdCompressor(level=6, threads=1).stream_writer(fh); n = 0
    for i, line in enumerate(read_lines(src)):
        if keep[i]:
            rec = json.loads(line); rec.setdefault('qf', {})['dup_cluster'] = int(cl[i])
            zw.write((json.dumps(rec, ensure_ascii=False) + '\n').encode()); n += 1
    zw.close(); fh.close(); os.replace(dst + '.tmp', dst); open(dst + '.ddone', 'w').write(f'{n}\n')
    return dst, n


def cmd_apply(a):
    if not a.materialize:
        print('keep masks are in', f'{a.work}/keep (nothing to do without --materialize)'); return
    jobs = [(f, a.clean_root, a.materialize) for f in sorted(glob.glob(f'{a.work}/keep/*.npz'))]
    with mp.get_context('fork').Pool(a.procs) as pool:
        for i, (d, n) in enumerate(pool.imap_unordered(apply_shard, jobs)):
            if i % 20 == 0: print(f'{i + 1}/{len(jobs)} {d} {n}', flush=True)
    print('APPLY_DONE', len(jobs))


def selftest():
    base = ('The quick brown fox jumps over the lazy dog near the river bank while the farmer watches from his porch and the children '
            'play football in the field behind the old red barn on a sunny afternoon in late summer. ') * 3
    near = base.replace('sunny', 'bright', 1)
    other = ('Photosynthesis converts light energy into chemical energy stored in glucose; chlorophyll absorbs red and blue light, and '
             'the Calvin cycle fixes carbon dioxide in the stroma of the chloroplast. ') * 3
    zh = '线粒体是真核细胞进行氧化磷酸化的场所。它的内膜上有电子传递链，把质子泵到膜间隙，形成的浓度差驱动三磷酸腺苷合酶。' * 3
    zh_near = zh.replace('场所', '地方', 1)
    cache = {}
    texts = [base, other, near, zh, zh_near, base]
    K = np.stack([signature(t, cache) for t in texts])
    E = np.array([hash_bytes(t.encode()) for t in texts], dtype=np.uint64)
    lab = components([E] + [K[:, b].copy() for b in range(BANDS)], len(texts))
    keep = (lab == np.arange(len(texts))).tolist()
    assert keep == [True, True, False, True, False, False], keep
    print('neardup_join selftest OK: keep', keep)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', nargs='?', choices=['sig', 'cluster', 'apply'])
    ap.add_argument('--clean-root', default='/opt/pretrain_next/data500b/clean'); ap.add_argument('--work', default='/opt/pretrain_next/data500b/dedup')
    ap.add_argument('--groups', default=''); ap.add_argument('--procs', type=int, default=24); ap.add_argument('--priority', default='')
    ap.add_argument('--materialize', default=''); ap.add_argument('--frozen-used', default=''); ap.add_argument('--par-cols', type=int, default=0); ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    dict(sig=cmd_sig, cluster=cmd_cluster, apply=cmd_apply)[a.cmd](a)


if __name__ == '__main__':
    main()
