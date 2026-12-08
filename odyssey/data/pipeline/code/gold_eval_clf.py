"""gold_eval_clf.py MODEL_DIR GOLD.jsonl: per source AUC (A/B vs C/D) and A/B, D share at classifier-score quantile cuts."""
import sys, json, os, collections, numpy as np, fasttext
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from clf_v2 import feats
K = {"stackv2_edu": "code", "megamath_web_pro": "math", "wiki_zh": "zh", "cci4_zh_high": "zh"}; M = {}
by = collections.defaultdict(list)
for l in open(sys.argv[2]):
    r = json.loads(l); k = K.get(r["src"], "en")
    if k not in M: M[k] = fasttext.load_model(f"{sys.argv[1]}/{k}.bin")
    ls, ps = M[k].predict(feats(r["text"]).replace("\n", " "), k=10); q = sum(int(a[9:]) * b for a, b in zip(ls, ps)) / sum(ps)
    by[r["src"]].append((r["grade"], q))
for s, xs in by.items():
    pos = [q for g, q in xs if g in "AB"]; neg = [q for g, q in xs if g in "CD"]
    auc = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / max(1, len(pos) * len(neg)); qs = np.array([q for _, q in xs])
    cuts = []
    for keep in (0.7, 0.5, 0.3):
        th = np.quantile(qs, 1 - keep); sel = [g for g, q in xs if q >= th]
        cuts.append(f"top{int(keep*100)}%: AB {sum(g in 'AB' for g in sel)/len(sel):.0%} D {sum(g=='D' for g in sel)/len(sel):.1%}")
    print(f"{s:18s} n={len(xs)} AUC={auc:.3f} | " + " | ".join(cuts))
