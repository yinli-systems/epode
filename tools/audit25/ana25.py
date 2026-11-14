#!/usr/bin/env python3
"""Read-only analysis of lm-eval *.samples.jsonl files (per-question model outputs).
usage: python3 ana25.py <dir> <out.json>"""
import glob, json, os, re, sys, statistics as st, collections
root, outp = sys.argv[1], sys.argv[2]
res = {}
def first_text(r):
    x = r.get('resps')
    while isinstance(x, list) and x: x = x[0]
    return x if isinstance(x, str) else None
for f in sorted(glob.glob(f'{root}/**/*.samples.jsonl', recursive=True)):
    task = os.path.basename(f).replace('.samples.jsonl', '')
    key = os.path.relpath(f, root)
    rows = [json.loads(l) for l in open(f)]
    if not rows: continue
    byf = collections.defaultdict(list)
    for r in rows: byf[r.get('filter', 'none')].append(r)
    info = {}
    for flt, rs in byf.items():
        mets = collections.defaultdict(list)
        for r in rs:
            for k, v in r.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in ('doc_id',) and not k.startswith('doc'):
                    mets[k].append(float(v))
                elif isinstance(v, bool):
                    mets[k].append(float(v))
        d = dict(n=len(rs), metrics={k: round(st.mean(v), 4) for k, v in mets.items() if len(v) == len(rs)})
        t0 = first_text(rs[0])
        if t0 is not None:   # generation task
            texts = [first_text(r) or '' for r in rs]
            L = sorted(len(t) for t in texts)
            rep = sum(1 for t in texts if any(c >= 3 for l, c in collections.Counter(x.strip() for x in t.split('\n') if len(x.strip()) > 15).items()))
            d.update(len_med=L[len(L)//2], len_p95=L[int(.95*len(L))], len_max=L[-1],
                     repeated_lines=rep / len(rs),
                     new_question=sum(1 for t in texts if re.search(r'\n(Question|Q|Problem):', t)) / len(rs),
                     fim_marker=sum(1 for t in texts if '<|fim' in t) / len(rs),
                     empty=sum(1 for t in texts if not t.strip()) / len(rs))
            # filtered answer vs target
            fr = [r.get('filtered_resps') for r in rs]
            d['invalid_extract'] = sum(1 for x in fr if (x == ['[invalid]'] or x == '[invalid]' or (isinstance(x, list) and x and x[0] == '[invalid]'))) / len(rs)
        else:                # log-likelihood multiple choice
            pred, gold = collections.Counter(), collections.Counter(); byg = collections.defaultdict(list)
            for r in rs:
                fr = r.get('filtered_resps') or r.get('resps')
                try:
                    lls = [float(x[0]) if isinstance(x, (list, tuple)) else float(x) for x in fr]
                except Exception:
                    continue
                p = max(range(len(lls)), key=lambda i: lls[i]); g = r.get('target')
                if isinstance(g, str) and len(g) == 1 and g.isalpha(): g = ord(g.upper()) - 65
                pred[p] += 1
                if isinstance(g, int): gold[g] += 1; byg[g].append(1.0 if p == g else 0.0)
            n = sum(pred.values()) or 1
            d.update(pred_dist={chr(65+k): round(v / n, 3) for k, v in sorted(pred.items())},
                     gold_dist={chr(65+k): round(v / n, 3) for k, v in sorted(gold.items())},
                     acc_by_gold={chr(65+k): round(st.mean(v), 3) for k, v in sorted(byg.items())})
        info[flt] = d
    res[key] = info
json.dump(res, open(outp, 'w'), indent=1)
print('ANA25_DONE', len(res))
