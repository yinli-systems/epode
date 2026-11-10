#!/usr/bin/env python3
"""Decontamination index v2: every 13-token window (bpe65536_r1) of every test text, minus boilerplate.

v1 (rebuild17.py index) dropped any training document sharing one window with any test text. Sampled drops were mostly
boilerplate: the quadratic formula, "1, 2, 3, 4, 5", `with open(file_path, "r", encoding="utf-8") as f`, "(255, 255, 255",
census sentences; that removed 37% of gen_reason, 22% of swallow_code, 15% of nccmath, 3% of wiki13. A window is now kept
only if it is specific: it occurs in fewer than --max-tests distinct test texts AND in fewer than --max-train documents of
a training sample (--sample-docs across every kept domain). A copied test item still shares its item-specific windows.
Writes <out>/_decon65_index.npy and <out>/_decon65_index_report.json (what was removed, with decoded examples).
usage: decon_index17.py --out /opt/data17/reels65 [--max-tests 3 --max-train 3 --sample-docs 800000 --workers 30]
"""
import argparse, collections, glob, json, os, sys, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rebuild17 as R


def windows(ids):
    return np.unique(R.ngram_hashes(ids))


def test_lines():
    files = glob.glob('/opt/evals17/decon/*.txt') + ['/opt/evals17/decontam17.txt']
    out = []
    for f in files:
        out += [l for l in open(f, errors='ignore').read().splitlines() if len(l) >= 20]
    for f in (f'/opt/omni-tide-20261102/data/{x}' for x in ('keyframe_evalset_v4.json', 'keyframe_genevalset_v2.json', 'codeset.json')):
        if os.path.exists(f):
            txt = open(f).read(); out += [txt[i:i + 20000] for i in range(0, len(txt), 20000)]
    return files, out


_T = None


def sample_hits(job):
    """Index windows present in a sample of one source file's documents: returns the unique hit hashes per document."""
    global _T
    path, n, idx_path = job
    from tokenizers import Tokenizer
    if _T is None:
        _T = (Tokenizer.from_file(R.T49), Tokenizer.from_file(R.T65), np.load(idx_path))
    t49, t65, idx = _T
    a, cut = R.docs_of(path)
    spans = [(cut[i] + 1, cut[i + 1]) for i in range(len(cut) - 1) if cut[i + 1] - cut[i] > 1]
    if len(spans) > n:
        sel = np.random.default_rng(len(spans)).choice(len(spans), n, replace=False); spans = [spans[i] for i in sorted(sel)]
    texts = t49.decode_batch([np.asarray(a[s:e]).tolist() for s, e in spans], skip_special_tokens=False)
    hits = []
    for enc in t65.encode_batch(texts, add_special_tokens=False):
        h = windows(np.asarray(enc.ids, dtype=np.uint64))
        if len(h):
            pos = np.minimum(np.searchsorted(idx, h), len(idx) - 1); m = h[idx[pos] == h]
            if len(m):
                hits.append(m)
    return len(spans), (np.concatenate(hits) if hits else np.zeros(0, np.uint64))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--max-tests', type=int, default=3)
    ap.add_argument('--max-train', type=int, default=3); ap.add_argument('--sample-docs', type=int, default=800000); ap.add_argument('--workers', type=int, default=30)
    a = ap.parse_args(); t0 = time.time()
    from tokenizers import Tokenizer
    t65 = Tokenizer.from_file(R.T65)
    files, lines = test_lines()
    per = [windows(np.asarray(e.ids, dtype=np.uint64)) for e in t65.encode_batch(lines, add_special_tokens=False)]
    allw = np.concatenate(per); full, first, ntest = np.unique(allw, return_index=True, return_counts=True)   # + distinct texts each
    owner = np.repeat(np.arange(len(per), dtype=np.int32), [len(x) for x in per])[first]    # the (first) test text of each window
    nwin = np.array([len(x) for x in per], dtype=np.int32)                                   # windows per test text
    print(f'INDEX2 test texts {len(lines)} windows {len(full)}  in >= {a.max_tests} texts: {(ntest >= a.max_tests).sum()}', flush=True)
    tmp = f'{a.out}/_decon65_full.npy'; np.save(tmp, full)
    w = R.mix_weights(); doms = [d for d in w if R.domain_files(d)]
    fs = [f for d in doms for f in R.domain_files(d)]
    rng = np.random.default_rng(17); pick = [fs[i] for i in rng.choice(len(fs), min(len(fs), a.sample_docs // 2000), replace=False)]
    per_file = max(1, a.sample_docs // len(pick))
    ndocs = 0; parts = []
    with ProcessPoolExecutor(a.workers) as ex:
        for n, h in ex.map(sample_hits, [(f, per_file, tmp) for f in pick], chunksize=1):
            ndocs += n; parts.append(h)
    hh = np.concatenate(parts) if parts else np.zeros(0, np.uint64)
    tw, tc = np.unique(hh, return_counts=True)                                               # documents containing each window
    trainfreq = np.zeros(len(full), dtype=np.int64); trainfreq[np.searchsorted(full, tw)] = tc
    drop = (ntest >= a.max_tests) | (trainfreq >= a.max_train)
    keep = full[~drop]; np.save(f'{a.out}/_decon65_index.npy', keep); os.remove(tmp)
    np.save(f'{a.out}/_decon65_items.npy', owner[~drop]); np.save(f'{a.out}/_decon65_nwin.npy', nwin)   # for the per-item rule
    # report: decoded examples of the removed windows most frequent in training
    top = [i for i in np.argsort(-trainfreq)[:40] if trainfreq[i] > 0]
    want = {int(full[i]): i for i in top}; text_of = {}
    for line, e in zip(lines, t65.encode_batch(lines, add_special_tokens=False)):
        x = np.asarray(e.ids, dtype=np.uint64)
        if len(x) >= R.N:
            hs = R.ngram_hashes(x)
            for j in np.flatnonzero(np.isin(hs, list(want))):
                text_of.setdefault(int(hs[j]), t65.decode(e.ids[j:j + R.N]))
        if len(text_of) == len(want):
            break
    ex_ = [dict(train_docs=int(trainfreq[i]), test_texts=int(ntest[i]), text=text_of.get(int(full[i]))) for i in top]
    rep = dict(test_files=len(files), test_texts=len(lines), windows=int(len(full)), kept=int(len(keep)), removed_multi_test=int((ntest >= a.max_tests).sum()),
               removed_train_frequent=int((trainfreq >= a.max_train).sum()), sampled_docs=int(ndocs), sampled_files=len(pick),
               sample_docs_with_any_hit_v1=None, max_tests=a.max_tests, max_train=a.max_train, top_removed=ex_, minutes=round((time.time() - t0) / 60, 1))
    json.dump(rep, open(f'{a.out}/_decon65_index_report.json', 'w'), indent=1, ensure_ascii=False)
    print('INDEX2_DONE kept', len(keep), 'of', len(full), 'windows; removed', int(drop.sum()), f'({ndocs} sampled docs)', flush=True)


if __name__ == '__main__':
    main()
