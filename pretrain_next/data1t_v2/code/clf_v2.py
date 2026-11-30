#!/usr/bin/env python3
"""clf_v2.py - cheap fastText quality classifier per key (en / zh / math / code) trained on judge-v2 labels (0-9 expected score).

  clf_v2.py build PROMPTS_DIR[,DIR2...] LABEL_DIR[,DIR2...] OUT      -> OUT/<key>.{train,valid}.txt (90/10 split by md5(id))
  clf_v2.py train OUT KEY                                           -> OUT/<key>.bin + OUT/<key>.eval.json (held-out agreement)
  clf_v2.py score MODEL_DIR IN.jsonl.zst OUT.npy                     (used by the scoring stage; reads lang/group to choose key)
Label = round(judge score) clipped 0..9. Predicted score = expectation over the 10 class probabilities.
Held-out report: Spearman, Pearson, MAE, and precision of the classifier's top 30% at judge>=6 vs base rate; per source too.
"""
import sys, os, glob, json, re, hashlib, unicodedata, collections
CJK = re.compile('([㐀-鿿豈-﫿　-〿＀-￯])')


def feats(t):
    t = unicodedata.normalize('NFKC', t).lower(); t = t[:3000] + ' ' + t[-600:]
    t = CJK.sub(r' \1 ', t); return ' '.join(t.split())


def key_of(rec):
    g = rec.get('group', ''); l = rec.get('lang', '')
    if g == 'code' or str(l).startswith('code'): return 'code'
    if g == 'math': return 'math'
    if l == 'zh' or g == 'zh': return 'zh'
    return 'en'


def build(pds, lds, out, maxc=9):
    os.makedirs(out, exist_ok=True); lab = {}
    for ld in lds.split(','):
        for f in glob.glob(f'{ld}/v[23]_*.jsonl'):
            for l in open(f):
                r = json.loads(l); lab[r['id']] = r
    fo = {}; n = collections.Counter()
    for pd in pds.split(','):
        for f in glob.glob(f'{pd}/*/part-*.jsonl'):
            key = f.split('/')[-2]
            for l in open(f):
                r = json.loads(l); L = lab.get(r['id'])
                if not L or L.get('pmass', 1) < 0.5: continue
                doc = r['prompt'].split('<document>\n', 1)[1].rsplit('\n</document>', 1)[0]
                split = 'valid' if int(hashlib.md5(r['id'].encode()).hexdigest(), 16) % 10 == 0 else 'train'
                k = (key, split)
                if k not in fo: fo[k] = open(f'{out}/{key}.{split}.txt', 'w')
                fo[k].write(f"__label__{int(round(min(maxc, max(0, L['score']))))} {r['source']}\t{feats(doc)}\n"); n[k] += 1
    print(dict(n))


def train(out, key):
    import numpy as np, fasttext
    from scipy.stats import spearmanr, pearsonr
    tr = f'{out}/{key}.train.ft'
    with open(tr, 'w') as fo:
        for l in open(f'{out}/{key}.train.txt'):
            lab, rest = l.split(' ', 1); fo.write(lab + ' ' + rest.split('\t', 1)[1])
    m = fasttext.train_supervised(tr, epoch=8, lr=0.25, wordNgrams=2, dim=96, minCount=3, loss='softmax', thread=32, bucket=4000000)
    m.save_model(f'{out}/{key}.bin')
    y, p, src = [], [], []
    for l in open(f'{out}/{key}.valid.txt'):
        lab, rest = l.split(' ', 1); s, txt = rest.split('\t', 1); y.append(int(lab[9:])); src.append(s)
        ls, ps = m.predict(txt.strip(), k=10); p.append(sum(int(a[9:]) * b for a, b in zip(ls, ps)) / max(1e-9, sum(ps)))
    y, p, src = np.array(y), np.array(p), np.array(src)
    top = p >= np.quantile(p, 0.7); hi, lo = (6, 3) if y.max() > 3 else (2, 1)   # 0-9 (v2) or A..D=3..0 (v3)
    ev = dict(key=key, n_train=sum(1 for _ in open(tr)), n_valid=int(len(y)), spearman=float(spearmanr(y, p).correlation),
              pearson=float(pearsonr(y, p)[0]), mae=float(np.abs(y - p).mean()),
              top30_precision_judge_hi=float((y[top] >= hi).mean()), base_rate_judge_hi=float((y >= hi).mean()), hi=hi, lo=lo,
              bottom30_rate_judge_lo=float((y[p <= np.quantile(p, 0.3)] <= lo).mean()), base_rate_judge_lo=float((y <= lo).mean()),
              per_source={s: dict(n=int((src == s).sum()), judge_mean=float(y[src == s].mean()), clf_mean=float(p[src == s].mean()),
                                  spearman=float(spearmanr(y[src == s], p[src == s]).correlation) if (src == s).sum() > 30 else None)
                          for s in sorted(set(src))})
    json.dump(ev, open(f'{out}/{key}.eval.json', 'w'), indent=1); print(json.dumps({k: v for k, v in ev.items() if k != 'per_source'}))


if __name__ == '__main__':
    if sys.argv[1] == 'build': build(*sys.argv[2:5], maxc=int(sys.argv[5]) if len(sys.argv) > 5 else 9)
    elif sys.argv[1] == 'train': train(*sys.argv[2:4])
