"""clf_vs_human.py MODEL READ.jsonl GRADES.tsv : classifier expected score vs human A/B/C/D grades (mean score per grade, AUC A/B vs C/D)."""
import sys, json, re, unicodedata, numpy as np, fasttext
sys.path.insert(0, __file__.rsplit('/', 1)[0]); from clf_v2 import feats
m = fasttext.load_model(sys.argv[1]); g = {l.split('\t')[0]: l.split('\t')[1].strip() for l in open(sys.argv[3]) if '\t' in l}
xs = []
for l in open(sys.argv[2]):
    r = json.loads(l); gr = g.get(r['id'])
    if gr not in ('A', 'B', 'C', 'D'): continue
    ls, ps = m.predict(feats(r['head'] + ' ' + r['tail']).replace('\n', ' '), k=10); q = sum(int(a[9:]) * b for a, b in zip(ls, ps)) / sum(ps)
    xs.append((gr, q))
for k in 'ABCD':
    v = [q for gg, q in xs if gg == k]; print(k, len(v), round(float(np.mean(v)), 2) if v else None)
pos = [q for gg, q in xs if gg in 'AB']; neg = [q for gg, q in xs if gg in 'CD']
auc = np.mean([p > n for p in pos for n in neg]) if pos and neg else None; print('AUC(AB vs CD)', round(float(auc), 3))
for th in (6.5, 7.0, 7.5, 8.0):
    sel = [gg for gg, q in xs if q >= th]; print(f'qs>={th}: keep {len(sel)}/{len(xs)}  A+B {sum(x in "AB" for x in sel)/max(1,len(sel)):.2%}  D {sum(x=="D" for x in sel)/max(1,len(sel)):.2%}')
