#!/usr/bin/env python3
"""Per-item comparison of two fulleval7b.py runs of one task (<task>.samples.jsonl): items, identical model outputs,
score flips each way and both scores. Positive control: a file against itself must give 0 flips and all outputs identical.
usage: cmp_items.py A.samples.jsonl B.samples.jsonl [filter] [metric]   (gsm8k_cot: filter strict-match; loglikelihood
tasks: filter none, metric acc_norm or acc)"""
import json, sys

def load(p, flt):
    d = {}
    for line in open(p):
        r = json.loads(line)
        if flt and r.get('filter') != flt:
            continue
        d[(r['task'], r['doc_id'])] = r
    return d

flt = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] not in ('', 'none') else None
metric = sys.argv[4] if len(sys.argv) > 4 else None
a, b = load(sys.argv[1], flt), load(sys.argv[2], flt)
keys = sorted(set(a) & set(b))
score = lambda r: float((r.get(metric) if metric else r.get('exact_match', r.get('pass@1', r.get('pass@1,create_test', 0)))) or 0)
up = [k[1] for k in keys if score(b[k]) > score(a[k])]; down = [k[1] for k in keys if score(b[k]) < score(a[k])]
print(json.dumps(dict(a=sys.argv[1], b=sys.argv[2], filter=flt, metric=metric, items=len(keys), identical_outputs=sum(a[k]['resps'] == b[k]['resps'] for k in keys),
                      a_score=round(100 * sum(score(a[k]) for k in keys) / len(keys), 2), b_score=round(100 * sum(score(b[k]) for k in keys) / len(keys), 2),
                      b_gains=len(up), b_losses=len(down), only_a=len(set(a) - set(b)), only_b=len(set(b) - set(a)))))
