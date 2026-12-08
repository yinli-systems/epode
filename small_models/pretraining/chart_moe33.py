#!/usr/bin/env python3
"""MoE models up to 3.3B total parameters: tokens trained (log x) against avg8 (y), marker area = active parameters.

All avg8 scores come from our harness on identical items (results/data/baselines14.json for public models,
reports/e06_mid16_eval/*.json and the 500M/1B reports for ours). Token counts are the authors' stated pretraining budgets;
models without one (EuroMoE-2.6B-A0.6B) are left out and named in the footnote.
Output: results/charts/moe_le3p3b_tokens_vs_avg8.svg
usage: chart_moe33.py
"""
import json, math
from make_report14 import C1, C2, GRAY, INK, INK2, MUTED, GRID, AXIS, SURF, FONT, esc

E06_PRE = 107.81e9          # global_tokens in r84_best_score9.pt, the pretraining checkpoint E06 starts from
MID = 4.19e9                # e06mid16x2 mid-training: 2000 steps on each of 2 DiLoCo workers, ~1.05M tokens per step
B = json.load(open('results/data/baselines14.json'))
SOUP = json.load(open('reports/e06_mid16_eval/soup_1000_2000.json'))['mc']['avg8']
BASE = json.load(open('reports/e06_mid16_eval/baseline.json'))['mc']['avg8']

# name, tokens, active params, total params, avg8, ours
PTS = [
    ('granite-3.1-3b-a800m', 10e12, 0.80e9, 3.30e9, B['ibm-granite__granite-3.1-3b-a800m-base']['avg8'], False),
    ('granite-3.0-1b-a400m', 10e12, 0.40e9, 1.33e9, B['ibm-granite__granite-3.0-1b-a400m-base']['avg8'], False),
    ('granite-3.1-1b-a400m', 10e12, 0.40e9, 1.33e9, B['ibm-granite__granite-3.1-1b-a400m-base']['avg8'], False),
    ('Epode Note 0.5B', 47.2e9, 0.169e9, 0.49e9, 59.04, True),
    ('Epode Verse 1B', 54.2e9, 0.311e9, 1.1e9, 63.18, True),
    ('Canto before mid-training', E06_PRE, 0.87e9, 3.30e9, BASE, True),
    ('Epode Canto 3.3B', E06_PRE + MID, 0.87e9, 3.30e9, SOUP, True),
]

W, H = 1080, 660
px, py, pw, ph = 90, 110, 760, 430
xr, yr = (10.5, 13.3), (57, 70)
X = lambda t: px + (math.log10(t) - xr[0]) / (xr[1] - xr[0]) * pw
Y = lambda v: py + ph - (v - yr[0]) / (yr[1] - yr[0]) * ph
R = lambda act: 4 + 13 * math.sqrt(act / 0.87e9)          # marker area proportional to active parameters

s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" {FONT}>',
     f'<rect width="{W}" height="{H}" fill="{SURF}"/>',
     f'<text x="24" y="32" font-size="19" font-weight="700" fill="{INK}">MoE models up to 3.3B: avg8 vs tokens trained</text>',
     f'<text x="24" y="54" font-size="12.5" fill="{INK2}">Epode Canto matches the best public MoE in this class (granite-3.1-3b-a800m) '
     f'with about {10e12 / (E06_PRE + MID):.0f}x fewer training tokens</text>',
     f'<text x="24" y="72" font-size="11.5" fill="{MUTED}">Same harness, same items for every model. Marker area = active parameters per token.</text>']
a = s.append
# grid and axes
for v in range(58, 71, 2):
    a(f'<line x1="{px}" x2="{px + pw}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}"/>')
    a(f'<text x="{px - 8}" y="{Y(v) + 4:.1f}" font-size="11" fill="{MUTED}" text-anchor="end">{v}</text>')
for t, lab in ((3e10, '30B'), (1e11, '100B'), (3e11, '300B'), (1e12, '1T'), (3e12, '3T'), (1e13, '10T')):
    a(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{py}" y2="{py + ph}" stroke="{GRID}"/>')
    a(f'<text x="{X(t):.1f}" y="{py + ph + 18}" font-size="11" fill="{MUTED}" text-anchor="middle">{lab}</text>')
a(f'<line x1="{px}" x2="{px + pw}" y1="{py + ph}" y2="{py + ph}" stroke="{AXIS}"/>')
a(f'<text x="{px + pw / 2}" y="{py + ph + 40}" font-size="12" fill="{INK2}" text-anchor="middle">tokens trained (log scale)</text>')
a(f'<text x="{px - 50}" y="{py + ph / 2}" font-size="12" fill="{INK2}" text-anchor="middle" '
  f'transform="rotate(-90 {px - 50} {py + ph / 2})">avg8 (8 zero-shot tasks, %)</text>')

# shaded "our token budget" band
a(f'<rect x="{X(4e10):.1f}" y="{py}" width="{X(1.3e11) - X(4e10):.1f}" height="{ph}" fill="{C2}" fill-opacity="0.06"/>')
a(f'<text x="{(X(4e10) + X(1.3e11)) / 2:.1f}" y="{py + 16}" font-size="10.5" fill="{C2}" text-anchor="middle" font-weight="600">Epode budget: 47-112B tokens</text>')

# gap annotation: E06 final vs granite-3.1-3b at 10T
g = PTS[0]; e = PTS[-1]
yb = Y(max(g[4], e[4])) - 30
a(f'<line x1="{X(e[1]) + 16:.1f}" x2="{X(g[1]) - 16:.1f}" y1="{yb:.1f}" y2="{yb:.1f}" stroke="{INK2}" stroke-width="1.2" stroke-dasharray="4 3"/>')
for xx in (X(e[1]) + 16, X(g[1]) - 16):
    a(f'<line x1="{xx:.1f}" x2="{xx:.1f}" y1="{yb - 5:.1f}" y2="{yb + 5:.1f}" stroke="{INK2}" stroke-width="1.2"/>')
a(f'<text x="{(X(e[1]) + X(g[1])) / 2:.1f}" y="{yb - 8:.1f}" font-size="12" fill="{INK}" text-anchor="middle" font-weight="650">'
  f'{g[1] / e[1]:.0f}x fewer tokens, {e[4] - g[4]:+.2f} avg8</text>')

# arrows for our trajectories: 500M -> 1B is not a trajectory; E06 start -> final is
x0, y0, x1, y1 = X(PTS[5][1]), Y(PTS[5][4]), X(PTS[6][1]), Y(PTS[6][4])
a(f'<defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
  f'<path d="M0,0 L10,5 L0,10 z" fill="{C2}"/></marker></defs>')
a(f'<path d="M{x0 + 6:.1f},{y0 - 14:.1f} C{x0 + 30:.1f},{(y0 + y1) / 2:.1f} {x1 + 40:.1f},{(y0 + y1) / 2:.1f} {x1 + 14:.1f},{y1 + 12:.1f}" '
  f'fill="none" stroke="{C2}" stroke-width="2" marker-end="url(#ah)"/>')
a(f'<text x="{x1 + 48:.1f}" y="{(y0 + y1) / 2 + 14:.1f}" font-size="11" fill="{C2}" font-weight="600">mid-training +4.2B tokens: +{PTS[6][4] - PTS[5][4]:.2f}</text>')

# markers: public first, ours on top
LAB = {  # dx, dy, anchor
    'granite-3.1-3b-a800m': (-22, 4, 'end'), 'granite-3.0-1b-a400m': (-18, -4, 'end'), 'granite-3.1-1b-a400m': (-18, 14, 'end'),
    'Epode Note 0.5B': (16, 4, 'start'), 'Epode Verse 1B': (18, 4, 'start'),
    'Canto before mid-training': (22, 6, 'start'), 'Epode Canto 3.3B': (26, 2, 'start')}
for name, tok, act, tot, v, mine in sorted(PTS, key=lambda p: p[5]):
    cx, cy, r = X(tok), Y(v), R(act)
    if mine:
        a(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{C2}" fill-opacity="0.92" stroke="{SURF}" stroke-width="2"/>')
    else:
        a(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{C1}" fill-opacity="0.55" stroke="{SURF}" stroke-width="2"/>')
    dx, dy, anc = LAB[name]
    fw, col, fs = ('700', INK, 12.5) if mine else ('500', INK2, 11.5)
    a(f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" font-size="{fs}" fill="{col}" font-weight="{fw}" text-anchor="{anc}">{esc(name)} '
      f'<tspan font-weight="700">{v:.2f}</tspan></text>')
    a(f'<text x="{cx + dx:.1f}" y="{cy + dy + 14:.1f}" font-size="10.5" fill="{MUTED}" text-anchor="{anc}">'
      f'{act / 1e9:.2f}B active / {tot / 1e9:.1f}B total, {tok / 1e9:.0f}B tok</text>' if tok < 1e12 else
      f'<text x="{cx + dx:.1f}" y="{cy + dy + 14:.1f}" font-size="10.5" fill="{MUTED}" text-anchor="{anc}">'
      f'{act / 1e9:.2f}B active / {tot / 1e9:.1f}B total, {tok / 1e12:.0f}T tok</text>')

# legend (right column)
lx, ly = px + pw + 30, py + 10
a(f'<circle cx="{lx + 8}" cy="{ly}" r="7" fill="{C2}"/><text x="{lx + 22}" y="{ly + 4}" font-size="12" fill="{INK}" font-weight="650">Epode (ours)</text>')
a(f'<circle cx="{lx + 8}" cy="{ly + 26}" r="7" fill="{C1}" fill-opacity="0.55"/><text x="{lx + 22}" y="{ly + 30}" font-size="12" fill="{INK2}">public MoE base model</text>')
a(f'<text x="{lx}" y="{ly + 66}" font-size="11.5" fill="{INK2}" font-weight="600">active params</text>')
yy = ly + 92
for act in (0.2e9, 0.4e9, 0.87e9):
    r = R(act)
    a(f'<circle cx="{lx + 16}" cy="{yy:.1f}" r="{r:.1f}" fill="none" stroke="{GRAY}" stroke-width="1.5"/>')
    a(f'<text x="{lx + 40}" y="{yy + 4:.1f}" font-size="11" fill="{INK2}">{act / 1e9:g}B</text>')
    yy += 2 * r + 12

a(f'<text x="24" y="{H - 34}" font-size="10.5" fill="{MUTED}">avg8 = mean of HellaSwag, ARC-E, ARC-C, PIQA, WinoGrande, BoolQ, OBQA, SciQ. '
  f'Canto before mid-training = the released E06 checkpoint, which had a short SFT stage; Epode Canto = weight average of steps 1000 and 2000.</text>')
a(f'<text x="24" y="{H - 19}" font-size="10.5" fill="{MUTED}">Tokens: authors\' stated budgets; Epode Canto = 107.8B pretraining tokens (round-84 checkpoint) + 4.2B mid-training. '
  f'EuroMoE-2.6B-A0.6B (avg8 57.26) is left out: no stated token count.</text>')
a('</svg>')
open('results/charts/moe_le3p3b_tokens_vs_avg8.svg', 'w').write('\n'.join(s))
print('wrote results/charts/moe_le3p3b_tokens_vs_avg8.svg', [(p[0], p[4]) for p in PTS])
