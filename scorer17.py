"""Document quality scorer for the 7B data, trained on the DeepSeek document labels (annotate17, 11,100 docs).

Target q per document (higher = better to train on):
  text  q = (edu + knowledge) / 2 - min(factual_errors, 3) - 3 * junk
  code  q = (edu + 5 * correctness / 3) / 2 - 3 * junk
  math  q = edu - 5 * wrong / max(problems, 1) - 2 * (ill_posed > 0) - 3 * junk
Model: hashed word 1-2-grams + character 2-4-grams (Chinese and code have no reliable word boundaries) on the first
4000 characters, ridge regression per kind, domain one-hot added so the text features only have to rank documents
within a domain. Reports 5-fold out-of-fold Spearman (overall and mean within-domain) and how well the top 30% by
score matches the top 30% by label. usage: scorer17.py train <out_dir>
"""
import glob, json, os, sys, pickle, collections
import numpy as np
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

WORD = HashingVectorizer(n_features=2**20, ngram_range=(1, 2), alternate_sign=False, norm='l2', lowercase=True)
CHAR = HashingVectorizer(n_features=2**20, analyzer='char_wb', ngram_range=(2, 4), alternate_sign=False, norm='l2', lowercase=True)


def target(kind, l):
    j = 3.0 * bool(l.get('junk'))
    if kind == 'text':
        return (l.get('edu', 0) + l.get('knowledge', 0)) / 2 - min(l.get('factual_errors', 0) or 0, 3) - j
    if kind == 'code':
        return (l.get('edu', 0) + 5 * (l.get('correctness', 0) or 0) / 3) / 2 - j
    p = max(1, l.get('problems', 0) or 0)
    return l.get('edu', 0) - 5 * (l.get('wrong', 0) or 0) / p - 2 * ((l.get('ill_posed', 0) or 0) > 0) - j


def feats(texts, doms, dom_index):
    t = [x[:4000] for x in texts]
    d = sparse.csr_matrix((np.ones(len(doms)), (np.arange(len(doms)), [dom_index[x] for x in doms])), shape=(len(doms), len(dom_index)))
    return sparse.hstack([WORD.transform(t), CHAR.transform(t), d]).tocsr()


def load():
    rows = collections.defaultdict(list)
    for f in sorted(glob.glob('/opt/data16/ann17/*.jsonl')):
        for l in open(f):
            d = json.loads(l); lab = d.get('label') if isinstance(d.get('label'), dict) else d
            kind = d.get('kind') or ('math' if 'problems' in lab else 'code' if 'correctness' in lab else 'text')
            if 'edu' not in lab: continue
            rows[kind].append((d['text'], d['dom'], target(kind, lab)))
    return rows


def main(out):
    os.makedirs(out, exist_ok=True); rows = load(); report = {}; models = {}
    for kind, r in rows.items():
        texts, doms, y = [x[0] for x in r], [x[1] for x in r], np.array([x[2] for x in r], dtype=np.float64)
        dom_index = {d: i for i, d in enumerate(sorted(set(doms)))}
        X = feats(texts, doms, dom_index)
        oof = np.zeros(len(y))
        for tr, te in KFold(5, shuffle=True, random_state=17).split(X):
            oof[te] = Ridge(alpha=1.0).fit(X[tr], y[tr]).predict(X[te])
        within = [spearmanr(oof[[i for i, d in enumerate(doms) if d == dd]], y[[i for i, d in enumerate(doms) if d == dd]]).correlation
                  for dd in dom_index if sum(1 for d in doms if d == dd) >= 30 and np.std(y[[i for i, d in enumerate(doms) if d == dd]]) > 0]
        top_hit = []
        for dd in dom_index:                       # within each domain: share of the score's top 30% that the label also puts in its top 30%
            idx = np.array([i for i, d in enumerate(doms) if d == dd])
            if len(idx) < 30: continue
            k = max(1, int(.3 * len(idx)))
            a = set(idx[np.argsort(-oof[idx])[:k]]); b = set(idx[np.argsort(-y[idx])[:k]])
            top_hit.append(len(a & b) / k)
        report[kind] = dict(n=len(y), spearman_all=round(spearmanr(oof, y).correlation, 3), spearman_within_mean=round(float(np.nanmean(within)), 3),
                            top30_overlap=round(float(np.mean(top_hit)), 3), domains=len(dom_index))
        print('SCORER', kind, json.dumps(report[kind]), flush=True)
        models[kind] = dict(model=Ridge(alpha=1.0).fit(X, y), dom_index=dom_index)
    pickle.dump(models, open(f'{out}/scorer17.pkl', 'wb')); json.dump(report, open(f'{out}/scorer17_report.json', 'w'), indent=1)
    print('SCORER_DONE', flush=True)


if __name__ == '__main__':
    main(sys.argv[2])

