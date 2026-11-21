#!/usr/bin/env python3
"""Epode Saga 7B against the 7B tier on training compute (2026-11-21): avg8 (lm-eval 0.4.13, same harness for every
model) against training FLOPs estimated as 6 x active parameters x training tokens (log x); marker area = active
parameters per token. Saga's compute is the logged lineage of Saga v2-preview (internal name x14m): 95.4B tokens,
N = 1.3946B active parameters including the tied output head (6ND = 7.98e20; ~276 B300 GPU-hours, see
reports/data/compute_phases_1121.json). Saga v1 (mxs) is drawn hollow. Public models: authors' stated token counts;
models without one are left out and named in the footnote.
Output: reports/charts/readme_7btier_flops_vs_avg8.svg
usage: chart_flops7b.py   (stdlib only)"""
import json, math
from make_report14 import C1, GRAY, INK, INK2, MUTED, GRID, AXIS, SURF, FONT, esc

D = json.load(open('reports/data/bench26_7b.json'))
S0, S = D['saga'], D['saga_latest']
assert abs(S0['avg8'] - 70.03) < 0.005 and abs(S['avg8'] - 70.63) < 0.005
NACT = 1.3946e9
F = lambda act, tok: 6 * act * tok
fs, f0 = F(NACT, S['tokens']), F(NACT, S0['tokens'])
PUB = sorted([p for p in D['public'] if p['tokens']], key=lambda p: -p['avg8'])
OUT = [p for p in D['public'] if not p['tokens']]
lo = min(F(p['active'], p['tokens']) for p in PUB) / fs; hi = max(F(p['active'], p['tokens']) for p in PUB) / fs

W, H = 1000, 640
px, py, pw, ph = 80, 132, 600, 390
xr, yr = (20.3, 24.6), (66, 76)
X = lambda f: px + (math.log10(f) - xr[0]) / (xr[1] - xr[0]) * pw
Y = lambda v: py + ph - (v - yr[0]) / (yr[1] - yr[0]) * ph
R = lambda act: 5 + 10 * math.sqrt(act / 8e9)
s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" {FONT}>',
     f'<rect width="{W}" height="{H}" fill="{SURF}"/>',
     f'<text x="24" y="34" font-size="20" font-weight="700" fill="{INK}">Epode Saga 7B against the 7B tier: score per unit of training compute</text>',
     f'<text x="24" y="57" font-size="13" fill="{INK2}">Saga v2-preview: {S["avg8"]:.2f} avg8 from about {fs:.1e} training FLOPs. '
     f'The plotted public models used {lo:.0f}x to {hi:,.0f}x as much compute.</text>',
     f'<text x="24" y="76" font-size="11.5" fill="{MUTED}">FLOPs = 6 x active parameters x training tokens. All models scored by us with lm-eval 0.4.13 on the same 8 zero-shot tasks. Marker area = active parameters.</text>']
a = s.append
a(f'<circle cx="34" cy="102" r="8" fill="{C1}"/><text x="48" y="106" font-size="12" fill="{INK}" font-weight="650">Epode Saga 7B (ours), MoE</text>')
a(f'<circle cx="250" cy="102" r="8" fill="{GRAY}" fill-opacity="0.5"/><text x="264" y="106" font-size="12" fill="{INK2}">public base model</text>')
for v in range(66, 77, 2):
    a(f'<line x1="{px}" x2="{px + pw}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}"/>')
    a(f'<text x="{px - 8}" y="{Y(v) + 4:.1f}" font-size="11" fill="{MUTED}" text-anchor="end">{v}</text>')
for e in range(21, 25):
    a(f'<line x1="{X(10 ** e):.1f}" x2="{X(10 ** e):.1f}" y1="{py}" y2="{py + ph}" stroke="{GRID}"/>')
    a(f'<text x="{X(10 ** e):.1f}" y="{py + ph + 18}" font-size="11" fill="{MUTED}" text-anchor="middle">1e{e}</text>')
a(f'<line x1="{px}" x2="{px + pw}" y1="{py + ph}" y2="{py + ph}" stroke="{AXIS}"/>')
a(f'<text x="{px + pw / 2}" y="{py + ph + 40}" font-size="12" fill="{INK2}" text-anchor="middle">training compute, FLOPs (log scale)</text>')
a(f'<text x="{px - 46}" y="{py + ph / 2}" font-size="12" fill="{INK2}" text-anchor="middle" transform="rotate(-90 {px - 46} {py + ph / 2})">avg8 (%)</text>')
ys = []
for p in PUB:
    a(f'<circle cx="{X(F(p["active"], p["tokens"])):.1f}" cy="{Y(p["avg8"]):.1f}" r="{R(p["active"]):.1f}" fill="{GRAY}" fill-opacity="0.45" stroke="{SURF}" stroke-width="1.5"/>')
for p in PUB:
    f = F(p['active'], p['tokens'])
    y = max(Y(p['avg8']) + 4, (ys[-1] + 18) if ys else 0); ys.append(y)
    a(f'<polyline points="{X(f):.1f},{Y(p["avg8"]):.1f} {px + pw + 14},{y - 4:.1f} {px + pw + 22},{y - 4:.1f}" fill="none" stroke="{GRAY}" stroke-width="0.8"/>')
    a(f'<text x="{px + pw + 26}" y="{y:.1f}" font-size="11.5" fill="{INK2}">{esc(p["name"])} <tspan font-weight="650">{p["avg8"]:.2f}</tspan>'
      f'<tspan fill="{MUTED}">, {f:.1e} FLOPs ({f / fs:,.0f}x)</tspan></text>')
ox, oy, sx, sy = X(f0), Y(S0['avg8']), X(fs), Y(S['avg8'])
a(f'<circle cx="{ox:.1f}" cy="{oy:.1f}" r="{R(NACT) + 1:.1f}" fill="{SURF}" stroke="{C1}" stroke-width="2"/>')
a(f'<text x="{ox - 6:.1f}" y="{oy + 26:.1f}" font-size="11" fill="{INK2}" text-anchor="middle">Saga v1 {S0["avg8"]:.2f}</text>')
a(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="{R(NACT) + 5:.1f}" fill="{C1}" stroke="{SURF}" stroke-width="2.5"/>')
a(f'<text x="{sx - 14:.1f}" y="{sy - 40:.1f}" font-size="15" fill="{INK}" font-weight="750">Epode Saga 7B (v2-preview)  {S["avg8"]:.2f}</text>')
a(f'<text x="{sx - 14:.1f}" y="{sy - 24:.1f}" font-size="11" fill="{INK2}">1.39B active / 6.93B total, {S["tokens"] / 1e9:.0f}B tokens, {fs:.1e} FLOPs, ~276 GPU-hours</text>')
outs = ', '.join(f'{p["name"]} {p["avg8"]:.2f}' for p in OUT)
a(f'<text x="24" y="{H - 56}" font-size="10.5" fill="{MUTED}">avg8 = HellaSwag, ARC-Challenge, ARC-Easy, PIQA, WinoGrande, BoolQ, OpenBookQA, SciQ (acc_norm; WinoGrande, BoolQ acc).</text>')
a(f'<text x="24" y="{H - 41}" font-size="10.5" fill="{MUTED}">6ND ignores attention (about 4% for Saga) and the compute behind synthetic training data made by other models; '
  f'Saga\'s count is from its training logs.</text>')
a(f'<text x="24" y="{H - 26}" font-size="10.5" fill="{MUTED}">Not plotted (no stated pretraining token count): {esc(outs)}.</text>')
a('</svg>')
open('reports/charts/readme_7btier_flops_vs_avg8.svg', 'w').write('\n'.join(s))
print('FLOPS saga %.2e, public %.0fx..%.0fx' % (fs, lo, hi))
