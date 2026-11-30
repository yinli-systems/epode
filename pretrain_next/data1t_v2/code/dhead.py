"""dhead.py TRAIN.npz GOLD_EMB.npz GOLD.jsonl OUT.pkl: 'harm head' = logistic regression on e5 embeddings predicting judge-v3 D (expected score < 0.75);
evaluates vs human-style gold (D vs not-D AUC) and the D-rate / A+B after dropping the top-k% P(D) within each gold source."""
import sys, json, pickle, numpy as np
from sklearn.linear_model import LogisticRegression
z = np.load(sys.argv[1]); X = z["X"].astype(np.float32); y = (z["y"] < 0.75).astype(int)
m = LogisticRegression(max_iter=2000, C=2.0, class_weight="balanced").fit(X, y); pickle.dump(m, open(sys.argv[4], "wb"))
g = np.load(sys.argv[2]); gx = g["X"].astype(np.float32); rows = [json.loads(l) for l in open(sys.argv[3])]
p = m.predict_proba(gx)[:, 1]; gr = np.array([r["grade"] for r in rows]); src = np.array([r["src"] for r in rows])
pos = p[gr == "D"]; neg = p[gr != "D"]; print("D-vs-rest AUC", round(float((pos[:, None] > neg[None]).mean()), 3), "train D rate", round(y.mean(), 3))
for s in sorted(set(src)):
    sel = src == s
    for drop in (0, 0.05, 0.1, 0.2):
        th = np.quantile(p[sel], 1 - drop) if drop else 9; k = sel & (p < th)
        print(f"{s:20s} drop{int(drop*100):2d}%  n={k.sum():3d}  AB={np.isin(gr[k], ['A','B']).mean():.1%}  D={(gr[k]=='D').mean():.1%}")
