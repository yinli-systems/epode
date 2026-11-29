#!/usr/bin/env python3
"""Single-layer ablation table + do the phase-1 similarity metrics predict the real damage? (Spearman rank correlations)
usage: analyze_ablate.py   (reads ../results/ablate_single.jsonl, ../results/diag_x24q_per_layer.csv; writes CSV / JSON / PNG)"""
import csv, json, os
import numpy as np
from scipy.stats import spearmanr, kendalltau
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(H, '..', 'results'); FIG = os.path.join(H, '..', 'figs')
rows = {}
for l in open(f'{RES}/ablate_single.jsonl'):
    r = json.loads(l); rows[r['name']] = r
base = rows['x24q']
DOM = list(base['bpb'])
A8 = ['hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'winogrande', 'boolq', 'openbookqa', 'sciq']
pick = lambda r, t: r[t].get('acc_norm', r[t]['acc']) if t not in ('winogrande', 'boolq') else r[t]['acc']
diag = {int(r['layer']): r for r in csv.DictReader(open(f'{RES}/diag_x24q_per_layer.csv'))}
L = 24
kinds = ['drop', 'zattn', 'zffn', 'zshared', 'zrouted']
tab = []
for k in kinds:
    for l in range(L):
        n = f'{k}_L{l:02d}'
        if n not in rows:
            continue
        r = rows[n]
        tab.append(dict(kind=k, layer=l, type=diag[l]['type'], d_bpb=r['bpb_mean7'] - base['bpb_mean7'], rel_bpb=r['bpb_mean7'] / base['bpb_mean7'] - 1,
                        d_avg8=r['avg8'] - base['avg8'], d_mmlu=r['mmlu']['acc'] - base['mmlu']['acc'],
                        **{f'd_bpb_{d}': r['bpb'][d] - base['bpb'][d] for d in DOM}, **{f'd_{t}': pick(r, t) - pick(base, t) for t in A8},
                        params=r['params_total'], active=r['params_active']))
keys = list(tab[0])
with open(f'{RES}/ablate_single_table.csv', 'w') as f:
    f.write(','.join(keys) + '\n')
    for t in tab:
        f.write(','.join(f'{t[k]:.5f}' if isinstance(t[k], float) else str(t[k]) for k in keys) + '\n')
noise = None
if 'x24q_again' in rows:
    noise = dict(d_bpb=rows['x24q_again']['bpb_mean7'] - base['bpb_mean7'], d_avg8=rows['x24q_again']['avg8'] - base['avg8'],
                 d_mmlu=rows['x24q_again']['mmlu']['acc'] - base['mmlu']['acc'])
# predictors: high value = predicted MORE damage
f_ = lambda l, c: float(diag[l][c]) if diag[l][c] not in ('', 'nan') else np.nan
pred = {
    'drop': {'BI_layer': lambda l: f_(l, 'BI_layer'), 'ang1 (all tokens)': lambda l: f_(l, 'ang1'), 'ang1 (last token)': lambda l: f_(l, 'ang1_last'),
             '1-CKA(in,out)': lambda l: 1 - f_(l, 'cka_in_out'), 'rel update attn+ffn': lambda l: f_(l, 'rel_attn') + f_(l, 'rel_ffn'),
             'tuned-lens KL drop': lambda l: f_(l, 'tuned_kl_drop'), 'logit-lens KL drop': lambda l: f_(l, 'lens_kl_in') - f_(l, 'lens_kl_out')},
    'zattn': {'BI_attn': lambda l: f_(l, 'BI_attn'), 'rel update attn': lambda l: f_(l, 'rel_attn')},
    'zffn': {'BI_ffn': lambda l: f_(l, 'BI_ffn'), 'rel update ffn': lambda l: f_(l, 'rel_ffn')},
    'zshared': {'rel update shared': lambda l: f_(l, 'rel_shared'), 'BI_ffn': lambda l: f_(l, 'BI_ffn')},
    'zrouted': {'rel update routed': lambda l: f_(l, 'rel_routed'), 'BI_ffn': lambda l: f_(l, 'BI_ffn')},
}
corr = {}
for k, P in pred.items():
    sub = [t for t in tab if t['kind'] == k]
    if len(sub) < 5:
        continue
    corr[k] = {}
    for target in ('d_bpb', 'd_avg8', 'd_mmlu'):
        y = np.array([t[target] for t in sub]) * (-1 if target != 'd_bpb' else 1)       # damage: + = worse
        for pn, fn in P.items():
            x = np.array([fn(t['layer']) for t in sub]); ok = ~np.isnan(x)
            rho = spearmanr(x[ok], y[ok]).correlation; tau = kendalltau(x[ok], y[ok]).correlation
            # same without the boundary layers 0, 1, 23 (they dominate every metric)
            mid = np.array([t['layer'] not in (0, 1, 23) for t in sub]) & ok
            rho_mid = spearmanr(x[mid], y[mid]).correlation if mid.sum() > 4 else np.nan
            corr[k][f'{pn} -> {target}'] = dict(spearman=round(float(rho), 3), kendall=round(float(tau), 3), spearman_without_0_1_23=round(float(rho_mid), 3), n=int(ok.sum()))
least = {k: sorted([(round(t['d_bpb'], 4), t['layer'], round(t['d_avg8'], 2), round(t['d_mmlu'], 2)) for t in tab if t['kind'] == k])[:8] for k in kinds}
out = dict(base=dict(bpb=base['bpb'], bpb_mean7=base['bpb_mean7'], avg8=base['avg8'], mmlu=base['mmlu']['acc']), noise_rerun=noise, correlations=corr,
           least_damaging=least)
json.dump(out, open(f'{RES}/ablate_single_summary.json', 'w'), indent=1)
# figures
fig, ax = plt.subplots(3, 1, figsize=(14, 11), sharex=True)
w = .16
for i, k in enumerate(kinds):
    sub = {t['layer']: t for t in tab if t['kind'] == k}
    xs = np.array(sorted(sub)) + (i - 2) * w
    for a_, key, lab in ((ax[0], 'rel_bpb', 'relative BPB increase (mean of 7 domains)'), (ax[1], 'd_avg8', 'avg8 change'), (ax[2], 'd_mmlu', 'MMLU change')):
        a_.bar(xs, [sub[l][key] * (100 if key == 'rel_bpb' else 1) for l in sorted(sub)], width=w, label=k)
        a_.set_ylabel(lab + (' (%)' if key == 'rel_bpb' else ''))
ax[0].set_yscale('symlog', linthresh=1); ax[0].legend(ncol=5)
for a_ in ax[1:]:
    a_.set_yscale('symlog', linthresh=1)
ax[2].set_xticks(range(L)); ax[2].set_xlabel('layer (0-1 dense, 3/7/11/15/19/23 global attention)')
plt.tight_layout(); plt.savefig(f'{FIG}/fig11_single_ablation_damage.png', dpi=130); plt.close()
fig, ax = plt.subplots(1, 4, figsize=(22, 5))
sub = [t for t in tab if t['kind'] == 'drop']
for a_, (pn, col) in zip(ax, (('BI_layer', 'BI_layer'), ('ang1 (last token)', 'ang1_last'), ('1-CKA(in,out)', None), ('tuned-lens KL drop', 'tuned_kl_drop'))):
    x = [pred['drop'][pn](t['layer']) for t in sub]; y = [100 * t['rel_bpb'] for t in sub]
    a_.scatter(x, y)
    for xi, yi, t in zip(x, y, sub):
        a_.annotate(str(t['layer']), (xi, yi), fontsize=8)
    a_.set_xscale('log'); a_.set_yscale('log'); a_.set_xlabel(pn); a_.set_ylabel('BPB increase when the layer is dropped (%)')
    a_.set_title(f"Spearman {corr['drop'][pn + ' -> d_bpb']['spearman']}")
plt.tight_layout(); plt.savefig(f'{FIG}/fig12_metric_vs_damage.png', dpi=130); plt.close()
print(json.dumps(dict(noise=noise, least_damaging=least, corr_drop={k: v['spearman'] for k, v in corr.get('drop', {}).items()}), indent=0))
