#!/usr/bin/env python3
"""Multi-layer drops, attention-only drops, expert pruning and merges (no training): table + quality-vs-parameters plots.
usage: analyze_multi.py  (reads ../results/ablate_{single,multi,merge}.jsonl; writes ablate_multi_table.csv, fig13, fig14)"""
import json, os, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(H, '..', 'results'); FIG = os.path.join(H, '..', 'figs')
rows = {}
for f in ('ablate_single.jsonl', 'ablate_multi.jsonl', 'ablate_merge.jsonl'):
    p = f'{RES}/{f}'
    if os.path.exists(p):
        for l in open(p):
            r = json.loads(l); rows[r['name']] = r
base = rows['x24q']; P0 = base['params_total']; A0 = base['params_active']
A8 = ['hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'winogrande', 'boolq', 'openbookqa', 'sciq']
fam = lambda n: re.sub(r'_(k|n|L|minus|e)?\d.*$', '', n).replace('merge_avg_route', 'merge_avg_route').strip('_')
out = []
for n, r in rows.items():
    if n.startswith(('zattn_L', 'zffn_L', 'zshared_L', 'zrouted_L')):
        continue
    out.append(dict(name=n, family=fam(n), spec=json.dumps(r['spec']), params=r['params_total'], removed_pct=100 * (1 - r['params_total'] / P0),
                    active_removed_pct=100 * (1 - r['params_active'] / A0), avg8=r['avg8'], d_avg8=r['avg8'] - base['avg8'],
                    mmlu=r['mmlu']['acc'], d_mmlu=r['mmlu']['acc'] - base['mmlu']['acc'], bpb7=r['bpb_mean7'],
                    rel_bpb=100 * (r['bpb_mean7'] / base['bpb_mean7'] - 1), **{f'bpb_{d}': r['bpb'][d] for d in r['bpb']}))
out.sort(key=lambda x: (x['family'], x['removed_pct']))
keys = list(out[0])
with open(f'{RES}/ablate_multi_table.csv', 'w') as f:
    f.write(','.join(keys) + '\n')
    for t in out:
        f.write(','.join(f'{t[k]:.4f}' if isinstance(t[k], float) else ('"' + t[k].replace('"', "'") + '"' if k == 'spec' else str(t[k])) for k in keys) + '\n')
fig, ax = plt.subplots(1, 3, figsize=(21, 6))
fams = sorted({t['family'] for t in out})
for fa in fams:
    sub = [t for t in out if t['family'] == fa]
    if fa == 'x24q':
        continue
    for a_, key in zip(ax, ('rel_bpb', 'd_avg8', 'd_mmlu')):
        a_.plot([t['removed_pct'] for t in sub], [t[key] for t in sub], marker='o', label=fa, lw=1)
for a_, lab in zip(ax, ('BPB increase (%, mean of 7 held-out domains)', 'avg8 change', 'MMLU change')):
    a_.set_xlabel('total parameters removed (%)'); a_.set_ylabel(lab); a_.axhline(0, color='k', lw=.5)
ax[0].set_yscale('symlog', linthresh=1); ax[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(f'{FIG}/fig13_quality_vs_params_removed.png', dpi=130); plt.close()
print('\n'.join(f"{t['name']:28s} -{t['removed_pct']:5.1f}% p  -{t['active_removed_pct']:5.1f}% act  avg8 {t['avg8']:6.2f} ({t['d_avg8']:+.2f})  MMLU {t['mmlu']:6.2f} ({t['d_mmlu']:+.2f})  BPB +{t['rel_bpb']:.1f}%  {t['spec'][:70]}" for t in out))
