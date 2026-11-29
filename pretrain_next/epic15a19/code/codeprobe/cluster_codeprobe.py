#!/usr/bin/env python3
"""epic15a19: cluster-level view of the code-pair probe. Items from one (template, corrupted body) cluster differ only in function
name / inputs, so a model's choice is (almost) identical inside a cluster: the effective sample size is the number of clusters,
not the number of items. Per cluster: accuracy for each result; clusters where results differ; sign test over clusters.
usage: cluster_codeprobe.py SUITE_DIR NAME [NAME ...]"""
import gzip, json, sys, collections, math
W = '/opt/pretrain_next/epic15a19_20261129/results/valsuite'
suite, names = sys.argv[1], sys.argv[2:]
items = [json.loads(l) for l in open(f'{suite}/probes/code_pairs.jsonl')]
key = [(it['template'], it['bad']) for it in items]
cl = collections.OrderedDict()
for i, k in enumerate(key): cl.setdefault(k, []).append(i)
R = {n: json.load(gzip.open(f'{W}/{n}.items.json.gz'))['vs_code_pair_acc'] for n in names}
rows = []
for (t, bad), idx in cl.items():
    rows.append(dict(template=t, n=len(idx), **{n: round(sum(R[n][i] for i in idx) / len(idx), 3) for n in names}))
out = dict(n_items=len(items), n_clusters=len(rows), clusters=rows,
           cluster_mean={n: round(sum(r[n] for r in rows) / len(rows), 4) for n in names},
           item_mean={n: round(sum(R[n]) / len(R[n]), 4) for n in names})
ref = names[0]
for n in names[1:]:
    better = sum(1 for r in rows if r[n] > r[ref] + 0.25); worse = sum(1 for r in rows if r[n] < r[ref] - 0.25)
    k, m = min(better, worse), better + worse
    p = min(1.0, 2 * sum(math.comb(m, j) for j in range(k + 1)) / 2 ** m) if m else 1.0
    out[f'{n}_vs_{ref}'] = dict(clusters_better=better, clusters_worse=worse, sign_test_p_two_sided=round(p, 3))
print(json.dumps(out, indent=1))
