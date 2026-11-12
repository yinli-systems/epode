#!/usr/bin/env python3
"""Our 1B MoE vs every evaluated public model up to MAXP total parameters: avg8 and MMLU bars in one order (avg8),
same eval protocol for all. Post-trained checkpoints are hatched and tagged; pretraining tokens from train_budget.json.
usage: make_vs14.py [maxp_billions] [out.svg]"""
import json, sys
from html import escape as esc

MAXP = float(sys.argv[1]) if len(sys.argv) > 1 else 1.4
OUT = sys.argv[2] if len(sys.argv) > 2 else f'reports/charts/vs_le{str(MAXP).replace(".", "p")}b.svg'
POST = {'LiquidAI/LFM2-1.2B', 'LiquidAI/LFM2-700M', 'LiquidAI/LFM2-350M', 'openbmb/MiniCPM5-1B'}   # model cards
base = json.load(open('reports/data/baselines14.json'))
budget = json.load(open('reports/data/train_budget.json'))['models']
mid = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else None

rows = []
for k, v in base.items():
    if '@' in k or v.get('avg8') is None or not 0 < (v.get('params') or 0) <= MAXP * 1e9:
        continue
    t = budget.get(k, {}).get('tokens')
    rows.append(dict(name=v['model'].split('/')[-1], avg8=v['avg8'], mmlu=v['mmlu'], p=v['params'], tok=t,
                     post=v['model'] in POST, ours=False))
rows.append(dict(name='Ours 1B MoE · after mid-training (final)', avg8=63.18, mmlu=43.05, p=1.12e9, tok=54.2e9, post=False, ours=2))
rows.append(dict(name='Ours 1B MoE · end of pretraining (step 24000)', avg8=61.62, mmlu=41.1, p=1.12e9, tok=50.0e9, post=False, ours=1))
rows.sort(key=lambda r: -r['avg8'])

def tok(t):
    return '—' if not t else ((f'{t / 1e12:.1f}T' if t < 1e13 and t % 1e12 else f'{t / 1e12:.0f}T') if t >= 1e12 else f'{t / 1e9:.0f}B')

W, top, bh, gap = 1120, 120, 26, 6
nx, px, tx = 24, 372, 432          # name, params, tokens columns
a0, aw = 492, 300                  # avg8 panel: x0, width, scale 40..70
m0, mw = 830, 220                  # MMLU panel: scale 20..65
H = top + len(rows) * (bh + gap) + 70
AX, AY = lambda v: a0 + (v - 40) / 30 * aw, None
MX = lambda v: m0 + (v - 20) / 45 * mw
s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="-apple-system,Segoe UI,Helvetica,Arial,sans-serif">',
     '''<style>
 .bg{fill:#fcfcfb}.t1{fill:#0b0b0b}.t2{fill:#52514e}.t3{fill:#8a8984}.grid{stroke:#e6e5e0}.bar{fill:#b9b8b2}
 .ours{fill:#2a78d6}.ours1{fill:#8db6ea}.hl{fill:#eaf2fc}
 @media (prefers-color-scheme: dark){.bg{fill:#1a1a19}.t1{fill:#f0efec}.t2{fill:#c3c2b7}.t3{fill:#8f8e86}.grid{stroke:#33332f}
  .bar{fill:#5c5b56}.ours{fill:#3987e5}.ours1{fill:#2b5f9e}.hl{fill:#1f2a38}}
</style>''',
     '<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
     '<rect width="6" height="6" class="bar"/><line x1="0" y1="0" x2="0" y2="6" stroke="#fcfcfb" stroke-width="2.2" opacity=".85"/></pattern></defs>',
     f'<rect width="{W}" height="{H}" class="bg"/>',
     f'<text x="{nx}" y="34" font-size="19" font-weight="650" class="t1">Our 1B MoE vs every public model up to {MAXP:g}B parameters</text>',
     f'<text x="{nx}" y="56" font-size="12.5" class="t2">Same eval protocol for every model. avg8 = mean of ARC-C, ARC-E, BoolQ, HellaSwag, OBQA, PIQA, SciQ, WinoGrande.</text>',
     f'<text x="{nx}" y="74" font-size="12.5" class="t2">Hatched = post-trained checkpoint (SFT/DPO/RL, per its model card); all others are base models. Sorted by avg8.</text>',
     f'<text x="{px}" y="{top - 12}" font-size="11" class="t3" text-anchor="end">params</text>',
     f'<text x="{tx}" y="{top - 12}" font-size="11" class="t3" text-anchor="end">tokens</text>',
     f'<text x="{a0}" y="{top - 12}" font-size="12" font-weight="600" class="t1">avg8</text>',
     f'<text x="{m0}" y="{top - 12}" font-size="12" font-weight="600" class="t1">MMLU (0-shot letter, 2,000 questions)</text>']
yb = top + len(rows) * (bh + gap)
for v in range(40, 71, 5):
    s.append(f'<line x1="{AX(v):.1f}" y1="{top - 4}" x2="{AX(v):.1f}" y2="{yb}" class="grid"/>'
             f'<text x="{AX(v):.1f}" y="{yb + 16}" font-size="10.5" class="t3" text-anchor="middle">{v}</text>')
for v in range(20, 66, 15):
    s.append(f'<line x1="{MX(v):.1f}" y1="{top - 4}" x2="{MX(v):.1f}" y2="{yb}" class="grid"/>'
             f'<text x="{MX(v):.1f}" y="{yb + 16}" font-size="10.5" class="t3" text-anchor="middle">{v}</text>')
for i, r in enumerate(rows):
    y = top + i * (bh + gap)
    cls = 'ours' if r['ours'] == 2 else 'ours1' if r['ours'] == 1 else None
    fill = f'class="{cls}"' if cls else ('fill="url(#hatch)"' if r['post'] else 'class="bar"')
    if r['ours']:
        s.append(f'<rect x="{nx - 8}" y="{y - 3}" width="{W - 2 * nx + 16}" height="{bh + 6}" rx="5" class="hl"/>')
    wt = '650' if r['ours'] else '400'
    name = r['name'] + ('  · post-trained' if r['post'] else '')
    s.append(f'<text x="{nx}" y="{y + bh / 2 + 4.5}" font-size="12.5" font-weight="{wt}" class="t1">{esc(name)}</text>')
    s.append(f'<text x="{px}" y="{y + bh / 2 + 4.5}" font-size="11.5" class="t2" text-anchor="end">{r["p"] / 1e9:.2f}B</text>')
    s.append(f'<text x="{tx}" y="{y + bh / 2 + 4.5}" font-size="11.5" class="t2" text-anchor="end">{tok(r["tok"])}</text>')
    for x0, X, v in ((a0, AX, r['avg8']), (m0, MX, r['mmlu'])):
        w = max(X(v) - x0, 2)
        s.append(f'<rect x="{x0}" y="{y + 3}" width="{w:.1f}" height="{bh - 6}" rx="4" {fill}><title>{esc(r["name"])}: {v:.2f}</title></rect>')
        s.append(f'<text x="{x0 + w + 5:.1f}" y="{y + bh / 2 + 4.5}" font-size="11.5" font-weight="{wt}" class="t1">{v:.2f}</text>')
s.append(f'<text x="{nx}" y="{H - 22}" font-size="11.5" class="t2">Ours: 1.12B total, 0.31B active per token, about 50B pretraining tokens + 4.2B mid-training. '
         'Token counts are as stated by each model\'s authors; — = not stated.</text>')
s.append('</svg>')
open(OUT, 'w').write('\n'.join(s))
print(OUT, len(rows), 'rows')
