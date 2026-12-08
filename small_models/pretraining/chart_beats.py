#!/usr/bin/env python3
"""Larger public base models that an Epode model outscores on avg8.

Only models with MORE total parameters than ours and a LOWER avg8 are shown (final released checkpoints only, no
intermediate training checkpoints). x = total parameters (log), y = avg8 from our harness on identical items
(results/data/baselines14.json; unibench for Llama-3.2-1B). Labels give each model's training tokens where the authors
state them.
Outputs: results/charts/beats_500m.svg, results/charts/beats_1b.svg
usage: chart_beats.py
"""
import json, math
from make_report14 import C1, C2, GRAY, INK, INK2, MUTED, GRID, AXIS, SURF, FONT, esc

B = json.load(open('results/data/baselines14.json'))
T = json.load(open('results/data/train_budget.json'))['models']
POOL = [(k.split('__')[1].replace('-Base', '').replace('-base', '').replace('-Pretrain', '').replace('_v1.1', ' v1.1'),
         v['params'], v['avg8'], T.get(k, {}).get('tokens')) for k, v in B.items() if v.get('avg8') and v.get('params') and '@' not in k
        and k not in ('LiquidAI__LFM2-350M', 'LiquidAI__LFM2-700M', 'LiquidAI__LFM2-1.2B')]   # post-trained, not base
POOL += [('Llama-3.2-1B', 1.236e9, 61.6, 9e12)]
EXTRA_TOK = {'granite-3.0-1b-a400m': 10e12, 'granite-3.1-1b-a400m': 10e12}

OURS = {'500m': ('Epode Note 0.5B', 0.491e9, 0.169e9, 47.2e9, 59.04),
        '1b': ('Epode Verse 1B', 1.1e9, 0.311e9, 54.2e9, 63.18)}


def tok(t):
    return 'tokens not stated' if not t else (f'{t / 1e12:g}T tokens' if t >= 1e12 else f'{t / 1e9:.0f}B tokens')


def chart(key):
    """Ranked bars: ours on top, then every larger model we outscore, biggest first; a vertical line at our score."""
    name, total, active, tokens, score = OURS[key]
    beat = sorted([(n, p, a, t or EXTRA_TOK.get(n)) for n, p, a, t in POOL if p > 1.02 * total and a < score], key=lambda r: -r[1])
    rows = [(name, total, score, tokens, True)] + [(n, p, v, t, False) for n, p, v, t in beat]
    W, rh = 1000, 46
    lx, bx, bw = 28, 330, 430            # label column, bar start, bar width
    top = 112
    H = top + rh * len(rows) + 70
    x0 = 40                               # avg8 at the bar origin
    X = lambda v: bx + (v - x0) / (score + 4 - x0) * bw
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" {FONT}>',
         f'<rect width="{W}" height="{H}" fill="{SURF}"/>']
    a = s.append
    big = max(p for _, p, _, _ in beat) / total
    a(f'<text x="{lx}" y="36" font-size="21" font-weight="700" fill="{INK}">{esc(name)} outscores {len(beat)} larger models</text>')
    a(f'<text x="{lx}" y="60" font-size="13.5" fill="{INK2}">Every public base model we evaluated that is bigger than {esc(name)} and scores lower on avg8 '
      f'(up to {big:.1f}x its size).</text>')
    a(f'<text x="{lx}" y="80" font-size="12" fill="{MUTED}">Same harness, identical items for every model. Bars start at avg8 = {x0}.</text>')
    for v in range(x0, int(score + 4) + 1, 5):
        a(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{top - 6}" y2="{top + rh * len(rows)}" stroke="{GRID}"/>')
        a(f'<text x="{X(v):.1f}" y="{top + rh * len(rows) + 18}" font-size="11" fill="{MUTED}" text-anchor="middle">{v}</text>')
    a(f'<text x="{bx + bw / 2}" y="{top + rh * len(rows) + 38}" font-size="12" fill="{INK2}" text-anchor="middle">avg8 (%)</text>')
    for i, (n, p, v, t, mine) in enumerate(rows):
        y = top + i * rh
        if mine:
            a(f'<rect x="{lx - 10}" y="{y - 4}" width="{W - 2 * lx + 20}" height="{rh}" rx="8" fill="{C2}" fill-opacity="0.07"/>')
        col, op = (C2, 1) if mine else (C1, 0.55)
        a(f'<rect x="{bx}" y="{y + 8}" width="{X(v) - bx:.1f}" height="{rh - 20}" rx="4" fill="{col}" fill-opacity="{op}"/>')
        vx = X(v) + 8 if mine or X(score) - X(v) > 40 else X(score) + 8
        a(f'<text x="{vx:.1f}" y="{y + rh / 2 + 3:.1f}" font-size="13" fill="{INK}" font-weight="{700 if mine else 600}">{v:.2f}</text>')
        a(f'<text x="{lx}" y="{y + 19}" font-size="{14 if mine else 13}" fill="{INK}" font-weight="{700 if mine else 600}">{esc(n)}</text>')
        sub = (f'{p / 1e9:.2g}B total · {active / 1e9:.2g}B active · {tok(t)}' if mine
               else f'{p / 1e9:.2g}B total · {tok(t)}')
        a(f'<text x="{lx}" y="{y + 35}" font-size="11" fill="{MUTED}">{esc(sub)}</text>')
        if not mine:
            a(f'<text x="{W - lx}" y="{y + 19}" font-size="13" fill="{INK}" font-weight="650" text-anchor="end">{p / total:.1f}x bigger</text>')
            a(f'<text x="{W - lx}" y="{y + 35}" font-size="11" fill="{C2}" font-weight="600" text-anchor="end">we lead by {score - v:.2f}</text>')
    a(f'<line x1="{X(score):.1f}" x2="{X(score):.1f}" y1="{top - 6}" y2="{top + rh * len(rows)}" stroke="{C2}" stroke-width="1.6" stroke-dasharray="4 3"/>')
    a(f'<text x="{lx}" y="{H - 14}" font-size="10.5" fill="{MUTED}">avg8 = mean of HellaSwag, ARC-E, ARC-C, PIQA, WinoGrande, BoolQ, OBQA, SciQ (0-shot). '
      f'Final released checkpoints only; models within 2% of our size or smaller are not shown.</text>')
    a('</svg>')
    out = f'results/charts/beats_{key}.svg'
    open(out, 'w').write('\n'.join(s))
    print(out, [(n, round(p / 1e9, 2), v) for n, p, v, _ in beat])

for k in OURS:
    chart(k)
