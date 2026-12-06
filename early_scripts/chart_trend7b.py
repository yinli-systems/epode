# -*- coding: utf-8 -*-
# Training loss, validation BPB and avg8 of Epode Saga 7B against tokens trained, every phase (three panels, one x axis):
# two-worker pretraining and decay, mid39, stable3 (continued pretraining from mxs), mid41 (from the stable3 step-8,000
# state), and the two branches (stable3 anneal 8,000 -> 11,000, mid40 from xa11).
# Data: reports/data/trend7b_v2.json (build_trend7b_v2.py; sources and token accounting are documented there).
# usage: python chart_trend7b.py reports/charts/trend7b_v2.png [data json]   (needs matplotlib)
import json, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__))   # repo root
d = json.load(open(sys.argv[2] if len(sys.argv) > 2 else os.path.join(H, 'reports/data/trend7b_v2.json')))
L = d['lines']
N, M, LATE, BR, INK, MUTED, GRID, ACC = '#2a62c9', '#d27a1f', '#0f766e', '#9ca3af', '#1d2330', '#6b7280', '#e5e7eb', '#b4235a'

fig, ax = plt.subplots(3, 1, figsize=(12, 11.5), sharex=True, gridspec_kw=dict(hspace=0.12))
xy = lambda pts: ([p[0] for p in pts], [p[1] for p in pts])
STY = [('N', N, '-', 1.5, 'pretraining, worker 0 (N)'), ('M', M, '-', 1.5, 'pretraining and decay, worker 1 (M)'),
       ('later', LATE, '-', 2.2, 'one GPU: mid39, stable3 to step 8,000, mid41'),
       ('anneal', BR, '--', 1.5, 'branches: stable3 anneal, mid40'), ('mid40', BR, '--', 1.5, None)]
for k, c, ls, lw, lab in STY:
    ax[0].plot(*xy(L[k]['loss']), color=c, ls=ls, lw=lw, label=lab)
    ax[1].plot(*xy(L[k]['val']), color=c, ls=ls, lw=lw + 0.2, marker='o', ms=2.2, label=lab)

# zoom on the validation BPB after the decay
ins = ax[1].inset_axes([0.52, 0.30, 0.46, 0.66])
for k, c, ls, lw, _ in STY:
    v = [p for p in L[k]['val'] if p[0] >= 76]
    if v:
        ins.plot(*xy(v), color=c, ls=ls, lw=lw + 0.2, marker='o', ms=2.5)
for k, dx, dy, ha in (('later', 0, -11, 'right'), ('anneal', 4, 4, 'left'), ('mid40', 4, -10, 'left')):
    x, v = L[k]['val'][-1]
    ins.annotate(f'{v:.4f}', (x, v), xytext=(dx, dy), textcoords='offset points', ha=ha, fontsize=8.5, color=INK)
x, v = L['M']['val'][-1]
ins.annotate(f'decay end {v:.4f}', (x, v), xytext=(76.4, 0.7184), textcoords='data', ha='left', fontsize=8.5, color=INK,
             arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.8))
ins.set_xlim(76, L['later']['val'][-1][0] + 1.5); ins.set_ylim(0.716, 0.745)
ins.set_title('after the decay (zoom)', fontsize=9, color=MUTED)
ins.tick_params(labelsize=8, colors=INK); ins.grid(axis='y', color=GRID, lw=0.7)
ins.spines[['top', 'right']].set_visible(False)
ax[1].indicate_inset_zoom(ins, edgecolor=MUTED, alpha=0.6)

A = d['avg8']
ax[2].plot([a[0] for a in A], [a[1] for a in A], color=INK, lw=2, zorder=3, label='pretraining: mean of the two workers')
ax[2].scatter([a[0] for a in A if a[2] == 'half'], [a[1] for a in A if a[2] == 'half'], s=26, facecolor='white', edgecolor=INK, zorder=4,
              label='every 2nd item (before step 25,000)')
ax[2].scatter([a[0] for a in A if a[2] == 'all'], [a[1] for a in A if a[2] == 'all'], s=26, color=INK, zorder=4, label='all items')
P = d['points']
KIND = {'single': dict(s=30, marker='o', facecolor='white', edgecolor=LATE, label='later single checkpoints'),
        'run_avg': dict(s=40, marker='D', color=LATE, label='average of checkpoints within one phase'),
        'merge': dict(s=70, marker='*', color=ACC, alpha=0.45, label='merges across phases'),
        'release': dict(s=150, marker='*', color=ACC, label='released / headline weight averages')}
for k, kw in KIND.items():
    pk = [p for p in P if p[3] == k]
    ax[2].scatter([p[1] for p in pk], [p[2] for p in pk], zorder=5, **kw)
SHOW = {'va9_t': 'Saga-Pretrain', 'vx39': 'Saga-Decay', 'mxs': 'Saga v1', 'xa11': 'Saga-Anneal', 'x14m': 'Saga v2-preview'}
OFF = {'v_eq3': (-10, -16, 'right'), 'v_a': (-10, 6, 'right'), 'va9_t': (8, 6, 'left'), 'vx39': (-8, 6, 'right'),
       'mxs': (6, -16, 'left'), 'xa11': (-8, 10, 'right'), 'x14m': (6, 6, 'left')}
for n, x, v, k in P:
    if n in OFF:
        dx, dy, ha = OFF[n]
        ax[2].annotate(f'{SHOW.get(n, n)} {v:.2f}', (x, v), xytext=(dx, dy), textcoords='offset points', ha=ha, fontsize=10 if n == 'x14m' else 9,
                       color=ACC, fontweight='bold')

for x, lab in d['events']:
    for a in ax:
        a.axvline(x, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax[0].text(x, 0.98, lab + ' ', transform=ax[0].get_xaxis_transform(), rotation=90, va='top', ha='right', fontsize=8, color=MUTED)

ax[0].set_ylabel('training loss\n(per token, mean of 250 steps;\nlevel changes with each data mix)')
ax[1].set_ylabel('validation bits per byte\n(same 7 held-out domains\nthroughout, lower is better)')
ax[2].set_ylabel('avg8, lm-eval (%, higher is better)')
ax[2].set_xlabel('tokens trained (billions; 1,048,576 per worker step)')
ax[0].set_ylim(1.4, 2.35); ax[1].set_ylim(0.715, 0.96); ax[2].set_ylim(60, 71.3)
ax[2].set_xlim(0, L['later']['val'][-1][0] + 3)
for a in ax:
    a.grid(axis='y', color=GRID, lw=0.8)
    a.spines[['top', 'right']].set_visible(False)
    for sp in ('left', 'bottom'):
        a.spines[sp].set_color('#9ca3af')
    a.tick_params(colors=INK, labelsize=9)
ax[0].legend(loc='lower left', frameon=False, fontsize=9)
ax[1].text(0.01, 0.04, 'colours as in the panel above', transform=ax[1].transAxes, fontsize=8.5, color=MUTED)
ax[2].legend(loc='upper left', frameon=False, fontsize=8.5)
fig.suptitle('Epode Saga 7B (MoE, 6.93B total / 1.39B active): every training phase, up to mid41 step {:,} (about {:.0f}B tokens)'.format(
    d['last_mid41_step'], L['later']['val'][-1][0]), fontsize=13, fontweight='bold', color=INK, x=0.07, ha='left', y=0.995)
fig.subplots_adjust(top=0.955)
fig.savefig(sys.argv[1], dpi=150, bbox_inches='tight', facecolor='white')
print('ok')
