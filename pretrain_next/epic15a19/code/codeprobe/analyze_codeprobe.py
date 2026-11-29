#!/usr/bin/env python3
"""epic15a19: paired analysis of the code correct-vs-corrupted probe (and margin) between valsuite results on the SAME items.
acc_a, acc_b, paired diff b-a with SE = sd(per-item diff)/sqrt(n), discordant counts, per-template accuracy; also any other
summary metric diffs. usage: analyze_codeprobe.py SUITE_DIR REF_NAME NAME [NAME ...]   (names = results/valsuite/<name>)"""
import gzip, json, math, sys, collections
W = '/opt/pretrain_next/epic15a19_20261129/results/valsuite'
suite, ref, names = sys.argv[1], sys.argv[2], sys.argv[3:]
items = [json.loads(l) for l in open(f'{suite}/probes/code_pairs.jsonl')]
def load(n): return json.load(gzip.open(f'{W}/{n}.items.json.gz'))
R = load(ref); ra = R['vs_code_pair_acc']; rm = R['vs_code_pair_margin']; n = len(ra)
out = dict(suite=suite, ref=ref, n_items=n, ref_acc=sum(ra) / n, rows={})
tmpl = [it['template'] for it in items[:n]]
def by_t(acc):
    d = collections.defaultdict(list)
    for t, a in zip(tmpl, acc): d[t].append(a)
    return {t: round(sum(v) / len(v), 3) for t, v in sorted(d.items())}
out['ref_by_template'] = by_t(ra)
for nm in names:
    X = load(nm); xa = X['vs_code_pair_acc'][:n]; xm = X['vs_code_pair_margin'][:n]
    d = [b - a for a, b in zip(ra, xa)]; mu = sum(d) / n; sd = math.sqrt(sum((x - mu) ** 2 for x in d) / (n - 1))
    dm = [b - a for a, b in zip(rm, xm)]; mum = sum(dm) / n; sdm = math.sqrt(sum((x - mum) ** 2 for x in dm) / (n - 1))
    out['rows'][nm] = dict(acc=sum(xa) / n, diff_vs_ref=mu, se_paired=sd / math.sqrt(n), z=mu / (sd / math.sqrt(n)) if sd else None,
                           only_ref_right=sum(1 for a, b in zip(ra, xa) if a > b), only_this_right=sum(1 for a, b in zip(ra, xa) if b > a),
                           margin=sum(xm) / n, margin_diff=mum, margin_se=sdm / math.sqrt(n), by_template=by_t(xa))
print(json.dumps(out, indent=1))
