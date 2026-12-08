#!/usr/bin/env python3
"""olmo_fast summary: lm-eval-style avg8 (acc_norm except WG/BoolQ acc) + COPA + TQA mc2.
usage: ol22.py <res.json> [ref.json]  -> prints 'avg8 X copa Y tqa Z' ; with ref: 'OK maxdiff' or 'BAD ...'"""
import json, sys
A8 = ['hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'winogrande', 'boolq', 'openbookqa', 'sciq']
def row(p):
    r = json.load(open(p)); g = lambda t: r[t].get('acc_norm', r[t]['acc']) if t not in ('winogrande', 'boolq') else r[t]['acc']
    d = {t: g(t) for t in A8}; d['avg8'] = round(sum(d[t] for t in A8) / 8, 2); d['copa'] = r['copa']['acc']; d['tqa_mc2'] = r['truthfulqa_mc2']['acc']
    return d
a = row(sys.argv[1])
if len(sys.argv) > 2:
    b = row(sys.argv[2]); m = max(abs(a[k] - b[k]) for k in a)
    print(('OK' if m <= 0.6 else 'BAD') + f' maxdiff {m:.2f} avg8 {a["avg8"]} ref {b["avg8"]}')
else:
    print(' '.join(f'{k} {v}' for k, v in a.items()))
