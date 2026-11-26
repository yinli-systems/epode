"""Second-stage decontamination of reels_s5 -> reels_s5c (2026-11-26). Same rule and index as the project's decon_scan18.py
(13-token windows of every item of the 59 test sets in /opt/evals17/decon_all23; a document is contaminated when it shares at least
max(3, 20%) of an item's windows; task-boilerplate and digit-only windows ignored), but every flagged document is removed (the scan
tool only reports the first 300 per file / 3000 overall). EOT-led uint16 files: a document starts at a token 0.
usage: decon_clean_s5.py IN_ROOT OUT_ROOT [workers]      -> OUT_ROOT/<domain>/<file>.u16 + OUT_ROOT/_decon_s5.json"""
import glob, json, multiprocessing as mp, os, sys, time
import numpy as np
sys.path.insert(0, '/opt/keyframe-v12-20261106')
import decon_scan18 as S
IN, OUT = sys.argv[1], sys.argv[2]; W = int(sys.argv[3]) if len(sys.argv) > 3 else 16
S.H, S.ITEM, S.NWIN, S.BM, BENCH, NAMES = S.build_index('/opt/evals17/decon_all23')
N, R = S.N, S.R


def bad_docs(a):
    n = len(a); cut = np.flatnonzero(a == 0); bad = {}
    if n < N + 1: return bad
    pos_all, item_all, hash_all = [], [], []
    for s in range(0, n - N + 1, 4_000_000):
        h = R.ngram_hashes(a[s:min(n, s + 4_000_000 + N - 1)])
        c = np.flatnonzero(S.BM[(h & np.uint64((1 << S.BITS) - 1)).astype(np.int64)])
        if len(c):
            hc = h[c]; p = np.minimum(np.searchsorted(S.H, hc), len(S.H) - 1); ok = S.H[p] == hc
            if ok.any(): pos_all.append(c[ok] + s); item_all.append(S.ITEM[p[ok]]); hash_all.append(hc[ok])
    if not pos_all: return bad
    pos = np.concatenate(pos_all); item = np.concatenate(item_all); hh = np.concatenate(hash_all)
    doc = np.searchsorted(cut, pos, side='right')
    key = np.unique(np.stack([doc.astype(np.int64), item.astype(np.int64), hh.astype(np.int64)], 1), axis=0)
    di, cnt = np.unique(key[:, :2], axis=0, return_counts=True)
    for (d, it), c in zip(di, cnt):
        if c >= max(S.MIN_WIN, S.FRAC * S.NWIN[it]): bad.setdefault(int(d), NAMES[BENCH[it]])
    return bad


def job(path):
    a = np.fromfile(path, dtype=np.uint16); bad = bad_docs(a); z = np.flatnonzero(a == 0)
    starts = ([0] if len(z) == 0 or z[0] != 0 else []) + z.tolist(); ends = starts[1:] + [len(a)]
    first_idx = 0 if (len(z) == 0 or z[0] != 0) else 1               # searchsorted(..., 'right') numbering of the segments
    keep = [a[s:e] for k, (s, e) in enumerate(zip(starts, ends), start=first_idx) if k not in bad]
    dom = os.path.basename(os.path.dirname(path)); os.makedirs(f'{OUT}/{dom}', exist_ok=True)
    out = np.concatenate(keep) if keep else np.zeros(1, np.uint16); out.tofile(f'{OUT}/{dom}/{os.path.basename(path)}')
    by = {}
    for b in bad.values(): by[b] = by.get(b, 0) + 1
    return dom, len(a), int(len(out)), len(bad), by


if __name__ == '__main__':
    t0 = time.time(); files = sorted(f for d in glob.glob(f'{IN}/*/') if not os.path.basename(d.rstrip('/')).startswith('_') for f in glob.glob(f'{d}*.u16'))
    rep = {}
    with mp.Pool(W) as pool:
        for dom, n, kept, nb, by in pool.imap_unordered(job, files):
            r = rep.setdefault(dom, dict(tokens_in=0, tokens_out=0, removed_docs=0, by_bench={}))
            r['tokens_in'] += n; r['tokens_out'] += kept; r['removed_docs'] += nb
            for b, c in by.items(): r['by_bench'][b] = r['by_bench'].get(b, 0) + c
    json.dump(rep, open(f'{OUT}/_decon_s5.json', 'w'), indent=1)
    for d, r in sorted(rep.items()): print('DECON_S5', d, r['tokens_out'], 'tokens kept of', r['tokens_in'], 'removed docs', r['removed_docs'], flush=True)
    print('DECON_S5_DONE', sum(r['tokens_out'] for r in rep.values()), 'tokens', sum(r['removed_docs'] for r in rep.values()), 'docs removed', round(time.time() - t0), 's', flush=True)
