"""Train fastText per key and validate vs held-out judge labels: Spearman, MAE, and top-tier precision (judge score>=4 among docs
with predicted expected score in top 30%). Usage: train_eval_clf.py CLF_DIR KEY. Writes KEY.bin and KEY.eval.json."""
import sys, json, numpy as np, fasttext
d, key = sys.argv[1:3]
m = fasttext.train_supervised(f'{d}/{key}.train.txt', epoch=5, lr=0.3, wordNgrams=2, dim=64, minCount=3, loss='softmax', thread=24, bucket=2000000)
m.save_model(f'{d}/{key}.bin')
y, p = [], []
for l in open(f'{d}/{key}.valid.txt'):
    lab, txt = l.split(' ', 1); y.append(int(lab[9:]))
    ls, ps = m.predict(txt.strip(), k=6); p.append(sum(int(a[9:]) * b for a, b in zip(ls, ps)))
y, p = np.array(y), np.array(p)
from scipy.stats import spearmanr
top = p >= np.quantile(p, 0.7)
ev = dict(key=key, n_valid=int(len(y)), spearman=float(spearmanr(y, p).correlation), mae=float(np.abs(y - p).mean()),
          top30_precision_score_ge4=float((y[top] >= 4).mean()), base_rate_score_ge4=float((y >= 4).mean()),
          bottom30_rate_score_le1=float((y[p <= np.quantile(p, 0.3)] <= 1).mean()))
json.dump(ev, open(f'{d}/{key}.eval.json', 'w'), indent=1); print(ev)
