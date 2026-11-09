#!/usr/bin/env python3
"""Everyday / procedural web text for the 3B mix (domain cs16_web): the commonsense gap behind HellaSwag.

The curated commonsense sources (WikiHow, SWAG, ROCStories, ATOMIC, ConceptNet, GenericsKB ...) are all already in
cs15_* and give only ~0.23B tokens. HellaSwag contexts are WikiHow articles and ActivityNet descriptions of people doing
everyday things, so this step finds that kind of text on the open web instead of repeating the curated sets.

  train   a hashed unigram+bigram logistic regression (2^20 features, L2, L-BFGS): WikiHow articles (positive) vs.
          random FineWeb documents (negative); reports held-out AUC; picks the score threshold that keeps --keep of a
          FineWeb calibration sample.
  score   every FineWeb sample document: drop wikihow.com pages outright (HellaSwag's source site), 600..30000
          characters, language score >= 0.80, the build_text14 crawl rules (adult, spam, repeated lines, list-like),
          classifier score >= threshold, then 13-gram eval decontamination and exact dedup (build_reels_v12.accept).
usage: build_cs16.py train --wikihow CSV --web DIR --model OUT.npz [--keep 0.07]
       build_cs16.py score --web DIR --model M.npz --out DIR --table T --tokenizer J [--workers 128]
"""
import argparse, glob, json, os, random, re, shutil, sys, time, zlib
from multiprocessing import Pool
import numpy as np
import pyarrow.parquet as pq

D = 1 << 20
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
DOM = 'cs16_web'


STOP = re.compile(r"\bhow (?:to|do|can|does|should)\b|\bstep \d+\b|\btips?\b|\bguide\b|\btutorials?\b|\bwiki\w*")


def feats(text):
    body = text.split('\n', 1)[1] if '\n' in text[:300] else text      # titles are style, not content
    w = WORD.findall(STOP.sub(' ', body[:4000].lower()))
    keys = [zlib.crc32(x.encode()) & (D - 1) for x in w] + [zlib.crc32((a + ' ' + b).encode()) & (D - 1) for a, b in zip(w, w[1:])]
    if not keys:
        return np.zeros(0, np.int64), np.zeros(0, np.float32)
    idx, cnt = np.unique(np.asarray(keys, np.int64), return_counts=True)
    v = np.log1p(cnt).astype(np.float32)
    return idx, v / np.linalg.norm(v)


def score(text, w, b):
    idx, v = feats(text)
    return float(v @ w[idx] + b) if len(idx) else -1e9


def matrix(texts):
    import scipy.sparse as sp
    rows, cols, vals = [], [], []
    for i, t in enumerate(texts):
        idx, v = feats(t); rows.append(np.full(len(idx), i)); cols.append(idx); vals.append(v)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(texts), D))


def web_texts(files, n, seed):
    rng, out = random.Random(seed), []
    per = max(1, n // len(files))
    for f in files:
        p = pq.ParquetFile(f)
        for g in rng.sample(range(p.num_row_groups), min(p.num_row_groups, max(1, per // 400))):
            t = p.read_row_group(g, columns=['text', 'url', 'fasttext_score', 'language_score'])
            fs = t.column('fasttext_score').to_pylist()
            cut = sorted(fs)[len(fs) // 2]
            out += [x for x, u, f, l in zip(t.column('text').to_pylist(), t.column('url').to_pylist(), fs, t.column('language_score').to_pylist())
                    if 'wikihow' not in (u or '') and f >= cut and (l or 0) >= .65 and 500 <= len(x or '') <= 60000]
    rng.shuffle(out)
    return out[:n]


def train(a):
    import pandas as pd
    from scipy.optimize import minimize
    rng = random.Random('cs16')
    wh = pd.read_csv(a.wikihow)
    pos = [f"{re.sub(r'[0-9]+$', '', t.strip())}\n\n{re.sub(chr(10) + '{2,}', chr(10), x).strip()}"
           for t, x in zip(wh['title'], wh['text']) if isinstance(t, str) and isinstance(x, str) and len(x) >= 300]
    rng.shuffle(pos); pos = pos[:160000]
    files = sorted(f for f in glob.glob(f'{a.web}/**/shard_*_processed.parquet', recursive=True) if '.cache' not in f)
    files = random.Random('cal').sample(files, 6)
    spool = [shutil.copyfile(f, f'/opt/data16/spool/cal_{i}.parquet') for i, f in enumerate(files)]
    neg = web_texts(spool, 400000, 'neg')
    cal, neg = neg[200000:], neg[:200000]
    texts = pos + neg; y = np.r_[np.ones(len(pos)), -np.ones(len(neg))]
    order = np.random.default_rng(0).permutation(len(texts)); texts = [texts[i] for i in order]; y = y[order]
    cut = int(.9 * len(texts))
    X = matrix(texts); Xtr, Xte, ytr, yte = X[:cut], X[cut:], y[:cut], y[cut:]
    lam = 1e-5

    def f(p):
        w, b = p[:-1], p[-1]; z = ytr * (Xtr @ w + b)
        loss = np.mean(np.logaddexp(0, -z)) + lam * w @ w
        s = -ytr / (1 + np.exp(z)) / len(ytr)
        return loss, np.r_[Xtr.T @ s + 2 * lam * w, s.sum()]
    t0 = time.time()
    r = minimize(f, np.zeros(D + 1), jac=True, method='L-BFGS-B', options=dict(maxiter=300))
    w, b = r.x[:-1].astype(np.float32), float(r.x[-1])
    s = Xte @ w + b
    rank = np.argsort(np.argsort(s)); npos = (yte > 0).sum(); nneg = len(yte) - npos
    auc = (rank[yte > 0].sum() - npos * (npos - 1) / 2) / (npos * nneg)
    cs = np.asarray([score(t, w, b) for t in cal])
    thr = float(np.quantile(cs, 1 - a.keep))
    np.savez(a.model, w=w, b=b, thr=thr)
    print('TRAINED pos', len(pos), 'neg', len(neg), 'auc', round(float(auc), 4), 'iters', r.nit, 'sec', round(time.time() - t0),
          'thr', round(thr, 3), flush=True)
    order = np.argsort(-cs)
    with open(a.model + '.audit.txt', 'w') as fh:
        for name, ids in (('TOP', order[:15]), ('AT_THRESHOLD', order[int(a.keep * len(cs)) - 15:int(a.keep * len(cs))]),
                          ('JUST_BELOW', order[int(a.keep * len(cs)):int(a.keep * len(cs)) + 10])):
            for i in ids:
                fh.write(f'#### {name} score={cs[i]:.3f}\n{cal[i][:1200]}\n\n')
    print('model saved', a.model, flush=True)
    for p in spool:
        os.remove(p)


class J:
    w = b = thr = None


def init(model, tokenizer, table):
    import build_reels_v12 as B
    B.setup(tokenizer, table, '', '')
    m = np.load(model); J.w, J.b, J.thr = m['w'], float(m['b']), float(m['thr'])


def run(job):
    import build_reels_v12 as B
    from build_text14 import bad_crawl
    local, groups, target = job
    if os.path.exists(target):
        return 0
    st = dict(tokens=0, bytes=0, docs=0, rows=0, wikihow=0, length=0, lang=0, below=0, empty=0, eval_13gram=0,
              duplicate_local=0, duplicate_global=0, adult=0, spam=0, repeated_lines=0, list_like=0)
    p, seen, keep = pq.ParquetFile(local), set(), []
    with open(target + '.tmp', 'wb') as fh:
        for g in groups:
            t = p.read_row_group(g, columns=['text', 'url', 'language_score'])
            for text, url, ls in zip(t.column('text').to_pylist(), t.column('url').to_pylist(), t.column('language_score').to_pylist()):
                st['rows'] += 1
                if 'wikihow' in (url or '').lower():
                    st['wikihow'] += 1; continue
                if not text or not (600 <= len(text) <= 30000):
                    st['length'] += 1; continue
                if (ls or 0) < .80:
                    st['lang'] += 1; continue
                if score(text, J.w, J.b) < J.thr:
                    st['below'] += 1; continue
                if bad_crawl(text, st):
                    continue
                if B.accept(text, st, seen):
                    keep.append(text.strip())
                if len(keep) >= 256:
                    B.flush(keep, fh, [], st)
        B.flush(keep, fh, [], st)
    os.replace(target + '.tmp', target)
    return st


def score_all(a):
    files = sorted(glob.glob(f'{a.web}/**/*.parquet', recursive=True))
    os.makedirs(f'{a.out}/{DOM}', exist_ok=True); os.makedirs('/opt/data16/spool', exist_ok=True)
    total = {}
    with Pool(a.workers, initializer=init, initargs=(a.model, a.tokenizer, a.table)) as pool:
        for i, f in enumerate(files):
            local = f'/opt/data16/spool/web_{i}.parquet'
            shutil.copyfile(f, local)
            n = pq.ParquetFile(local).num_row_groups
            name = os.path.basename(f).split('.')[0]
            jobs = [(local, list(range(s, min(n, s + 16))), f'{a.out}/{DOM}/{name}_{s:05d}.u16') for s in range(0, n, 16)]
            for st in pool.imap_unordered(run, jobs):
                if st:
                    for k, v in st.items():
                        total[k] = total.get(k, 0) + v
            os.remove(local)
            print('FILE', name, json.dumps(total), flush=True)
    json.dump(total, open(f'{a.out}/{DOM}/report.json', 'w'), indent=1)
    print('CS16_DONE', json.dumps(total), flush=True)


if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['train', 'score'])
    for k in ('wikihow', 'web', 'model', 'out', 'table', 'tokenizer'):
        ap.add_argument('--' + k)
    ap.add_argument('--keep', type=float, default=.07); ap.add_argument('--workers', type=int, default=128)
    a = ap.parse_args()
    os.makedirs('/opt/data16/spool', exist_ok=True)
    train(a) if a.cmd == 'train' else score_all(a)
