# -*- coding: utf-8 -*-
# Training loss, validation BPB and avg8 of Epode Saga 7B against tokens trained (three panels, one x axis).
# Data: reports/data/trend7b_35700.json (train loss binned per 250 steps (bin = step // 250 * 250, later run wins after a rollback) and val BPB from runs7b/main/log.jsonl on N and M;
# avg8 of the two-worker mean from runs17/avg8*/summary.jsonl and the eval pod; v_eq3 / v_b weight averages).
# usage: python chart_trend7b.py reports/charts/trend7b_35700.png [data json]   (needs matplotlib)
import json, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

for f in ['PingFang SC', 'Hiragino Sans GB', 'Heiti SC', 'Arial Unicode MS', 'STHeiti']:
    if any(f == x.name for x in fm.fontManager.ttflist):
        plt.rcParams['font.family'] = f
        break
plt.rcParams['axes.unicode_minus'] = False

H = os.path.dirname(os.path.abspath(__file__))   # repo root
d = json.load(open(sys.argv[2] if len(sys.argv) > 2 else os.path.join(H, 'reports/data/trend7b_35700.json')))
T = d['tps']
N, M, INK, MUTED, GRID, ACC = '#2a62c9', '#d27a1f', '#1d2330', '#6b7280', '#e5e7eb', '#b4235a'
name = {'N': 'worker 0 (N)', 'M': 'worker 1 (M)'}

fig, ax = plt.subplots(3, 1, figsize=(11, 10.5), sharex=True, gridspec_kw=dict(hspace=0.14))
tok = lambda s: s * T

for w, c in (('N', N), ('M', M)):
    L = d[w]['loss']
    ax[0].plot([tok(s) for s, _ in L], [v for _, v in L], color=c, lw=1.6, label=name[w])
    V = d[w]['val']
    ax[1].plot([tok(s) for s, _ in V], [v for _, v in V], color=c, lw=1.8, marker='o', ms=2.5, label=name[w])

A = d['avg8']
ax[2].plot([tok(s) for s, _, _ in A], [v for _, v, _ in A], color=INK, lw=2, zorder=3, label='mean of the two workers')
ax[2].scatter([tok(s) for s, _, k in A if k == 'half'], [v for _, v, k in A if k == 'half'], s=30,
              facecolor='white', edgecolor=INK, zorder=4, label='every 2nd item (before step 25,000)')
ax[2].scatter([tok(s) for s, _, k in A if k == 'all'], [v for _, v, k in A if k == 'all'], s=30,
              color=INK, zorder=4, label='all items')
for n, s, v in d['soups']:
    ax[2].scatter([tok(s)], [v], s=110, marker='*', color=ACC, zorder=5)
    ax[2].annotate(f'{n} {v:.2f}', (tok(s), v), xytext={'v_eq3': (-10, -16), 'v_a': (-10, 6), 'va9_t': (10, 6)}.get(n, (-10, 6)), textcoords='offset points', ha='left' if n == 'va9_t' else 'right',
                   fontsize=10, color=ACC, fontweight='bold')
ax[2].scatter([], [], s=110, marker='*', color=ACC, label='weight averages of several checkpoints')
s, v, _ = A[-1]
ax[2].annotate(f'{v:.2f}', (tok(s), v), xytext=(7, -4), textcoords='offset points', fontsize=10, color=INK)
s, v, _ = A[0]
ax[2].annotate(f'{v:.2f}', (tok(s), v), xytext=(-4, -16), textcoords='offset points', fontsize=9, color=INK)
s, v = d['N']['val'][-1]
ax[1].annotate(f'{v:.3f}', (tok(s), v), xytext=(-2, 9), textcoords='offset points', ha='right', fontsize=9.5, color=INK)

for s, lab in d['events']:
    for a in ax:
        a.axvline(tok(s), color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax[0].text(tok(s), 0.98, lab + ' ', transform=ax[0].get_xaxis_transform(), rotation=90, va='top', ha='right',
               fontsize=8.5, color=MUTED)

ax[0].set_ylabel('training loss\n(per token, mean of 250 steps)')
ax[1].set_ylabel('validation bits per byte\n(mean of 7 domains, lower is better)')
ax[2].set_ylabel('avg8 (%, higher is better)')
ax[2].set_xlabel('tokens trained (billions, both workers; about 2.1M per step)')
ax[0].set_ylim(1.5, 2.35)
ax[1].set_ylim(0.74, 1.0)
ax[2].set_ylim(60, 70.2)
for a in ax:
    a.grid(axis='y', color=GRID, lw=0.8)
    a.spines[['top', 'right']].set_visible(False)
    for sp in ('left', 'bottom'):
        a.spines[sp].set_color('#9ca3af')
    a.tick_params(colors=INK, labelsize=9)
ax[0].legend(loc='lower left', frameon=False, fontsize=9)
ax[1].legend(loc='upper right', frameon=False, fontsize=9)
ax[2].legend(loc='lower right', frameon=False, fontsize=9)
top = ax[0].secondary_xaxis('top', functions=(lambda x: x / T, lambda s: s * T))
top.set_xlabel('training step', fontsize=9, color=MUTED)
top.tick_params(labelsize=8, colors=MUTED)
fig.suptitle('Epode Saga 7B (MoE, 6.93B total / 1.39B active): training up to step {:,}'.format(d['N']['loss'][-1][0] + 250), fontsize=13,
             fontweight='bold', color=INK, x=0.07, ha='left', y=0.995)
fig.savefig(sys.argv[1], dpi=150, bbox_inches='tight', facecolor='white')
print('ok')
