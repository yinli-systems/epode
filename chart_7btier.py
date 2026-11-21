#!/usr/bin/env python3
"""Epode Saga 7B (newest scored average, x14m; mxs drawn hollow) against the 7B tier, all scored with the same harness (runs17/v10/bench26, lm-eval 0.4.13):
avg8 against tokens trained (log x), marker area = active parameters per token. Static SVG for the README.
Data: reports/data/bench26_7b.json. Models without a stated / checked token count are left out and named in the footnote.
Positive control: mxs avg8 must be the 70.03 of reports/mid39_result.md; x14m 70.63 from the eval pod (2026-11-21).
Output: reports/charts/readme_7btier_tokens_vs_avg8.svg
usage: chart_7btier.py   (stdlib only)"""
import json, math
from make_report14 import C1, GRAY, INK, INK2, MUTED, GRID, AXIS, SURF, FONT, esc

D = json.load(open('reports/data/bench26_7b.json'))
S0, S = D['saga'], D['saga_latest']
assert abs(S0['avg8'] - 70.03) < 0.005 and abs(S['avg8'] - 70.63) < 0.005, (S0['avg8'], S['avg8'])
PUB = sorted([p for p in D['public'] if p['tokens']], key=lambda p: -p['avg8'])
OUT = [p for p in D['public'] if not p['tokens']]
ahead = [p for p in D['public'] if p['avg8'] < S['avg8'] - 0.005]
level = [p for p in D['public'] if abs(p['avg8'] - S['avg8']) <= 0.005]
lead = sorted(p['avg8'] - S['avg8'] for p in D['public'] if p['avg8'] > S['avg8'] + 0.005)

W, H = 1000, 640
px, py, pw, ph = 80, 132, 600, 390
xr, yr = (10.7, 13.7), (66, 76)
X = lambda t: px + (math.log10(t) - xr[0]) / (xr[1] - xr[0]) * pw
Y = lambda v: py + ph - (v - yr[0]) / (yr[1] - yr[0]) * ph
R = lambda act: 5 + 10 * math.sqrt(act / 8e9)
lo = min(p['tokens'] for p in PUB) / S['tokens']; hi = max(p['tokens'] for p in PUB) / S['tokens']
s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" {FONT}>',
     f'<rect width="{W}" height="{H}" fill="{SURF}"/>',
     f'<text x="24" y="34" font-size="20" font-weight="700" fill="{INK}">Epode Saga 7B against the 7B tier, same harness</text>',
     f'<text x="24" y="57" font-size="13" fill="{INK2}">Saga: {S["avg8"]:.2f} avg8 with 1.39B active parameters and about {S["tokens"] / 1e9:.0f}B tokens. '
     f'The plotted public models trained on {lo:.0f}x to {hi:.0f}x as many tokens.</text>',
     f'<text x="24" y="76" font-size="11.5" fill="{MUTED}">All models scored by us with lm-eval 0.4.13 on the same 8 zero-shot tasks. Marker area = active parameters per token.</text>']
a = s.append
a(f'<circle cx="34" cy="102" r="8" fill="{C1}"/><text x="48" y="106" font-size="12" fill="{INK}" font-weight="650">Epode Saga 7B (ours), MoE</text>')
a(f'<circle cx="250" cy="102" r="8" fill="{GRAY}" fill-opacity="0.5"/><text x="264" y="106" font-size="12" fill="{INK2}">public base model</text>')
for v in range(66, 77, 2):
    a(f'<line x1="{px}" x2="{px + pw}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}"/>')
    a(f'<text x="{px - 8}" y="{Y(v) + 4:.1f}" font-size="11" fill="{MUTED}" text-anchor="end">{v}</text>')
for t, lab in ((1e11, '100B'), (3e11, '300B'), (1e12, '1T'), (3e12, '3T'), (1e13, '10T'), (3e13, '30T')):
    a(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{py}" y2="{py + ph}" stroke="{GRID}"/>')
    a(f'<text x="{X(t):.1f}" y="{py + ph + 18}" font-size="11" fill="{MUTED}" text-anchor="middle">{lab}</text>')
a(f'<line x1="{px}" x2="{px + pw}" y1="{py + ph}" y2="{py + ph}" stroke="{AXIS}"/>')
a(f'<text x="{px + pw / 2}" y="{py + ph + 40}" font-size="12" fill="{INK2}" text-anchor="middle">tokens trained (log scale)</text>')
a(f'<text x="{px - 46}" y="{py + ph / 2}" font-size="12" fill="{INK2}" text-anchor="middle" transform="rotate(-90 {px - 46} {py + ph / 2})">avg8 (%)</text>')
ys = []
for p in PUB:
    a(f'<circle cx="{X(p["tokens"]):.1f}" cy="{Y(p["avg8"]):.1f}" r="{R(p["active"]):.1f}" fill="{GRAY}" fill-opacity="0.45" stroke="{SURF}" stroke-width="1.5"/>')
for p in PUB:
    y = max(Y(p['avg8']) + 4, (ys[-1] + 18) if ys else 0); ys.append(y)
    a(f'<polyline points="{X(p["tokens"]):.1f},{Y(p["avg8"]):.1f} {px + pw + 14},{y - 4:.1f} {px + pw + 22},{y - 4:.1f}" fill="none" stroke="{GRAY}" stroke-width="0.8"/>')
    a(f'<text x="{px + pw + 26}" y="{y:.1f}" font-size="11.5" fill="{INK2}">{esc(p["name"])} <tspan font-weight="650">{p["avg8"]:.2f}</tspan>'
      f'<tspan fill="{MUTED}">, {p["tokens"] / 1e12:.3g}T, {p["active"] / 1e9:.2g}B act.</tspan></text>')
ox, oy = X(S0['tokens']), Y(S0['avg8'])
sx, sy = X(S['tokens']), Y(S['avg8'])
a(f'<circle cx="{ox:.1f}" cy="{oy:.1f}" r="{R(S0["active"]) + 1:.1f}" fill="{SURF}" stroke="{C1}" stroke-width="2"/>')
a(f'<line x1="{ox + 9:.1f}" y1="{oy - 4:.1f}" x2="{sx - 13:.1f}" y2="{sy + 5:.1f}" stroke="{C1}" stroke-width="1.6"/>')
a(f'<text x="{ox - 12:.1f}" y="{oy + 26:.1f}" font-size="11" fill="{INK2}" text-anchor="middle">Saga v1 {S0["avg8"]:.2f}, {S0["tokens"] / 1e9:.0f}B</text>')
a(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="{R(S["active"]) + 5:.1f}" fill="{C1}" stroke="{SURF}" stroke-width="2.5"/>')
a(f'<text x="{sx - 14:.1f}" y="{sy - 40:.1f}" font-size="15" fill="{INK}" font-weight="750">Epode Saga 7B (v2-preview)  {S["avg8"]:.2f}</text>')
a(f'<text x="{sx - 14:.1f}" y="{sy - 24:.1f}" font-size="11" fill="{INK2}">1.39B active / 6.93B total, about {S["tokens"] / 1e9:.0f}B tokens</text>')
a(f'<text x="{sx - 14:.1f}" y="{sy - 80:.1f}" font-size="12" fill="{C1}" font-weight="650">ahead of {len(ahead)} and level with {len(level)} of the {len(D["public"])} models scored so far;</text>')
a(f'<text x="{sx - 14:.1f}" y="{sy - 64:.1f}" font-size="12" fill="{C1}">the 2024-2025 dense 7B models lead by {lead[0]:.1f} to {lead[-1]:.1f}</text>')
outs = ', '.join(f'{p["name"]} {p["avg8"]:.2f}' for p in OUT)
a(f'<text x="24" y="{H - 56}" font-size="10.5" fill="{MUTED}">avg8 = HellaSwag, ARC-Challenge, ARC-Easy, PIQA, WinoGrande, BoolQ, OpenBookQA, SciQ (acc_norm; WinoGrande, BoolQ acc).</text>')
a(f'<text x="24" y="{H - 41}" font-size="10.5" fill="{MUTED}">Saga = Saga v2-preview: Saga v1 1/2 + the mean of continued-pretraining steps 12,000-14,000 1/2 (tokens of its newest part). '
  f'Hollow marker = Saga v1, the earlier release.</text>')
a(f'<text x="24" y="{H - 26}" font-size="10.5" fill="{MUTED}">Not plotted (no stated pretraining token count): {esc(outs)}. 14B / 20B tier in progress.</text>')
a('</svg>')
open('reports/charts/readme_7btier_tokens_vs_avg8.svg', 'w').write('\n'.join(s))
print('7BTIER saga %.2f ahead of %d, level %d / %d, plotted %d, lead %.2f..%.2f' % (S['avg8'], len(ahead), len(level), len(D['public']), len(PUB), lead[0], lead[-1]))
