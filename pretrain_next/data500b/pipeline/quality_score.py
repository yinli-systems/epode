#!/usr/bin/env python3
"""quality_score.py - fast document-quality classifier for en / zh / ar (CPU; fastText), score per document, yield curves.

Prototype labels that need no GPU today (one model per language, 6 classes 0..5, score = expected class in [0, 5]):
  en  HuggingFaceFW/fineweb-edu-llama3-annotations: 467k FineWeb pages rated 0-5 for educational value by Llama-3-70B
      (the labels behind FineWeb-Edu). Downloaded to clf/labels/fwedu_llama3.
  zh, ar  no usable public LLM ratings (CCI4 zh ships qwen/deepseek scores but only for its >= 4 slice, all labels 4-5).
      Weak membership labels: 5 = Wikipedia (+ Arabic books passages); 4 = FineWeb2-HQ (top 10% of FineWeb-2 by the EPFL
      classifier); 1 = raw FineWeb-2 of the same language minus the HQ docs. This measures "curated-like vs web-like",
      NOT educational value; the teacher-labelled version (teacher_label.py) replaces it.
Text features: NFKC, lower case, Arabic diacritics / tatweel removed, Chinese split into characters; first 3,000 chars + last 500.

  quality_score.py build-labels --lang en|zh|ar --out clf/train_<lang>.txt [--max 300000]
  quality_score.py train --lang en --data clf/train_en.txt --model clf/qs_en.bin        (prints held-out metrics, writes .eval.json)
  quality_score.py score --in-root /opt/pretrain_next/data500b/clean --work /opt/pretrain_next/data500b/qscore [--groups zh] [--procs 24]
      -> work/<group>__<source>__<shard>.npy (float16 score per doc, file order) and work/<group>__<source>.hist.json
  quality_score.py curve --work /opt/pretrain_next/data500b/qscore        -> work/YIELD_CURVES.tsv (threshold -> docs / bytes / est tokens per source)
  quality_score.py --selftest
Models: clf/qs_en.bin, clf/qs_zh.bin, clf/qs_ar.bin. Scoring uses the model of the record's lang; code (lang code:*) is not scored.
"""
import argparse, collections, glob, io, json, os, random, re, sys, time, unicodedata, multiprocessing as mp
import numpy as np

ROOT = '/opt/pretrain_next/data500b'
AR_DIAC = re.compile('[ؐ-ًؚ-ٰٟۖ-ۭـ]')
CJK = re.compile('([㐀-鿿豈-﫿　-〿＀-￯])')
TOK_PER = dict(en=('bytes', 4.2), zh=('chars', 1.5), ar=('chars', 3.5))      # DATA_SPEC section 6 estimates


def feats(text, lang):
    t = text if len(text) <= 3500 else text[:3000] + ' ' + text[-500:]
    t = unicodedata.normalize('NFKC', t).lower()
    if lang == 'ar':
        t = AR_DIAC.sub('', t)
    if lang == 'zh':
        t = CJK.sub(r' \1 ', t)
    return re.sub(r'\s+', ' ', re.sub(r'([.,!?;:()"\'\[\]{}])', r' \1 ', t)).strip()


def read_lines(path):
    import zstandard as zstd
    with open(path, 'rb') as fh:
        yield from io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding='utf-8', errors='replace')


def norm_docs(pattern, limit, rng):
    files = sorted(glob.glob(pattern)); rng.shuffle(files); n = 0
    for f in files:
        for line in read_lines(f):
            if rng.random() < 0.5:
                continue
            yield json.loads(line); n += 1
            if n >= limit:
                return


def build_labels(a):
    rng = random.Random(11); rows = []
    if a.lang == 'en':
        import pyarrow.parquet as pq
        for f in sorted(glob.glob(f'{ROOT}/clf/labels/fwedu_llama3/data/*.parquet')):
            t = pq.read_table(f, columns=['text', 'score']).to_pylist()
            rows += [(int(r['score']), r['text']) for r in t if r['text'] and r['score'] is not None]
    else:                                   # zh / ar: curated-vs-web membership (weak labels; see module docstring)
        import pyarrow.parquet as pq
        code = dict(zh='cmn_Hani', ar='arb_Arab')[a.lang]; q = a.max // 3
        cur = []
        srcs = ('wikipedia_zh',) if a.lang == 'zh' else ('wikipedia_ar', 'open_arabic_books')
        for src in srcs:
            for r in norm_docs(f'{ROOT}/norm/{a.lang}/{src}/part-*.jsonl.zst', q, rng):
                t = r['text']
                if len(t) > 6000:
                    for _ in range(3):
                        st = rng.randrange(0, len(t) - 3000); cur.append(t[st:st + 3000])
                else:
                    cur.append(t)
        rng.shuffle(cur); rows += [(5, t) for t in cur[:q]]
        hq = []
        for f in sorted(glob.glob(f'{ROOT}/clf/labels/fw2hq/{code}/*.parquet')):
            hq += [r['text'] for r in pq.read_table(f, columns=['text']).to_pylist()]
        rng.shuffle(hq); rows += [(4, t) for t in hq[:q]]; hq_set = set(hash(t) for t in hq)
        raw = []
        for f in sorted(glob.glob(f'{ROOT}/clf/labels/fw2raw/data/{code}/train/*.parquet')):
            raw += [r['text'] for r in pq.read_table(f, columns=['text']).to_pylist() if hash(r['text']) not in hq_set]
        rng.shuffle(raw); rows += [(1, t) for t in raw[:q]]
    rng.shuffle(rows); rows = rows[:a.max] if a.lang != 'en' else rows
    with open(a.out, 'w') as f:
        for y, t in rows:
            f.write(f'__label__{y} {feats(t, a.lang)}\n')
    c = collections.Counter(y for y, _ in rows)
    print('LABELS', a.lang, len(rows), dict(sorted(c.items())))


def expected(labels, probs):
    return sum(int(l.replace('__label__', '')) * p for l, p in zip(labels, probs))


def train(a):
    import fasttext
    lines = open(a.data).read().splitlines(); rng = random.Random(5); rng.shuffle(lines)
    nte = min(20000, len(lines) // 10); te, tr = lines[:nte], lines[nte:]
    trp = a.data + '.train'; open(trp, 'w').write('\n'.join(tr) + '\n')
    m = fasttext.train_supervised(trp, dim=64, wordNgrams=2, epoch=a.epoch, lr=0.3, minCount=3, bucket=2_000_000, loss='softmax', thread=a.threads)
    m.save_model(a.model)
    ys = np.array([int(l.split(' ', 1)[0].replace('__label__', '')) for l in te]); texts = [l.split(' ', 1)[1] if ' ' in l else '' for l in te]
    labs, probs = m.predict(texts, k=6)
    sc = np.array([expected(l, p) for l, p in zip(labs, probs)])
    out = dict(lang=a.lang, n_train=len(tr), n_test=len(te), label_hist={int(k): int(v) for k, v in zip(*np.unique(ys, return_counts=True))})
    out['spearman'] = float(spearman(sc, ys)); out['mae'] = float(np.abs(sc - ys).mean())
    thr_pos = dict(en=3, zh=4, ar=4)[a.lang]
    pos = ys >= thr_pos; out['positive_rule'] = f'label >= {thr_pos}'; out['positive_share'] = float(pos.mean())
    curve = []
    for t in np.arange(1.0, 4.6, 0.25):
        sel = sc >= t
        prec = float(pos[sel].mean()) if sel.any() else None; rec = float(sel[pos].mean()) if pos.any() else None
        curve.append(dict(threshold=round(float(t), 2), kept=float(sel.mean()), precision=prec, recall=rec))
    out['threshold_curve'] = curve
    out['auc'] = float(auc(sc, pos))
    json.dump(out, open(a.model + '.eval.json', 'w'), indent=1)
    print('EVAL', json.dumps({k: out[k] for k in ('lang', 'n_train', 'n_test', 'spearman', 'mae', 'auc', 'positive_share')}))


def spearman(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y + np.random.default_rng(0).random(len(y)) * 1e-6))
    return np.corrcoef(rx, ry)[0, 1]


def auc(s, pos):
    if pos.all() or (~pos).all(): return float('nan')
    r = np.argsort(np.argsort(s)) + 1
    return (r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum())


class M:
    models = {}


def load_models():
    import fasttext
    fasttext.FastText.eprint = lambda *a, **k: None
    for l in ('en', 'zh', 'ar'):
        p = f'{ROOT}/clf/qs_{l}.bin'
        if os.path.exists(p): M.models[l] = fasttext.load_model(p)


def lang_of(rec):
    l = rec.get('lang') or ''
    return 'zh' if l.startswith('zh') else 'ar' if l.startswith('ar') else 'en' if l.startswith('en') else None


def score_shard(args):
    path, out = args
    if os.path.exists(out):
        return out, None
    sc = []; sizes = []
    for line in read_lines(path):
        rec = json.loads(line); l = lang_of(rec)
        if l in M.models:
            labs, probs = M.models[l].predict(feats(rec['text'], l), k=6); sc.append(expected(labs, probs))
        else:
            sc.append(-1.0)
        t = rec['text']; sizes.append((len(t.encode('utf-8')), len(t), l or 'code'))
    np.save(out + '.tmp.npy', np.array(sc, np.float16)); os.replace(out + '.tmp.npy', out)
    json.dump(sizes, open(out[:-4] + '.sizes.json', 'w'))
    return out, len(sc)


def score(a):
    load_models(); os.makedirs(a.work, exist_ok=True)
    groups = a.groups.split(',') if a.groups else None; jobs = []
    for d in sorted(glob.glob(f'{a.in_root}/*/*')):
        g, s = d.rstrip('/').split('/')[-2:]
        if groups and g not in groups: continue
        for p in sorted(glob.glob(f'{d}/part-*.jsonl.zst')):
            if os.path.exists(p + '.fdone') or os.path.exists(p + '.ddone') or os.path.exists(p + '.cdone'):
                jobs.append((p, f'{a.work}/{g}__{s}__{os.path.basename(p)}.npy'))
    print('SCORE jobs', len(jobs), 'models', sorted(M.models), flush=True)
    with mp.get_context('fork').Pool(a.procs) as pool:
        for i, (o, n) in enumerate(pool.imap_unordered(score_shard, jobs)):
            if i % 20 == 0 or i == len(jobs) - 1: print(f'[{time.strftime("%H:%M:%S")}] {i + 1}/{len(jobs)} {os.path.basename(o)} {n}', flush=True)
    curve(a)


def curve(a):
    by = collections.defaultdict(lambda: ([], []))
    for f in sorted(glob.glob(f'{a.work}/*.npy')):
        g, s, _ = os.path.basename(f).split('__', 2)
        sz = json.load(open(f[:-4] + '.sizes.json')); sc = np.load(f).astype(np.float32)
        by[(g, s)][0].append(sc); by[(g, s)][1].extend(sz)
    with open(f'{a.work}/YIELD_CURVES.tsv', 'w') as fo:
        fo.write('group\tsource\tthreshold\tdocs\tdocs_share\tbytes\tchars\test_tokens\n')
        for (g, s), (scs, sz) in sorted(by.items()):
            sc = np.concatenate(scs); b = np.array([x[0] for x in sz]); c = np.array([x[1] for x in sz]); l = [x[2] for x in sz]
            tok = np.array([(bb / 4.2 if ll == 'en' else cc / 1.5 if ll == 'zh' else cc / 3.5 if ll == 'ar' else bb / 3.5) for bb, cc, ll in zip(b, c, l)])
            hist = np.histogram(sc[sc >= 0], bins=20, range=(0, 5))[0].tolist()
            json.dump(dict(docs=int(len(sc)), hist_0_5_by_0p25=hist, mean=float(sc[sc >= 0].mean()) if (sc >= 0).any() else None),
                      open(f'{a.work}/{g}__{s}.hist.json', 'w'))
            for t in np.arange(0, 5.01, 0.25):
                sel = sc >= t
                fo.write(f'{g}\t{s}\t{t:.2f}\t{int(sel.sum())}\t{sel.mean():.4f}\t{int(b[sel].sum())}\t{int(c[sel].sum())}\t{int(tok[sel].sum())}\n')
    print('CURVES', f'{a.work}/YIELD_CURVES.tsv')


def selftest():
    assert feats('线粒体是细胞', 'zh') == '线 粒 体 是 细 胞'
    assert 'ُ' not in feats('الْكِتَابُ', 'ar')
    s = np.array([0.1, 0.4, 0.35, 0.8]); p = np.array([False, False, True, True])
    assert abs(auc(s, p) - 0.75) < 1e-9
    print('quality_score selftest OK')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', nargs='?', choices=['build-labels', 'train', 'score', 'curve'])
    ap.add_argument('--lang'); ap.add_argument('--out'); ap.add_argument('--max', type=int, default=300000)
    ap.add_argument('--data'); ap.add_argument('--model'); ap.add_argument('--epoch', type=int, default=5); ap.add_argument('--threads', type=int, default=24)
    ap.add_argument('--in-root', default=f'{ROOT}/clean'); ap.add_argument('--work', default=f'{ROOT}/qscore'); ap.add_argument('--groups', default='')
    ap.add_argument('--procs', type=int, default=24); ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest: return selftest()
    {'build-labels': build_labels, 'train': train, 'score': score, 'curve': curve}[a.cmd](a)


if __name__ == '__main__':
    main()
