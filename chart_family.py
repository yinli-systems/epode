#!/usr/bin/env python3
"""The Epode family (Note 0.5B, Verse 1B, Canto 3.3B, Saga 7B) against public small base models: avg8 against tokens
trained (log x), marker area = active parameters per token. Static SVG for the README (no script, no hover).

avg8 = mean of HellaSwag, ARC-Easy, ARC-Challenge, PIQA, WinoGrande, BoolQ, OpenBookQA, SciQ, 0-shot.
  Note / Verse / Canto and every public model: our v13 harness on identical items (eval_kf12.py / eval_hf14.py,
  reports/data/baselines14.json; Note and Verse as in chart_moe33.py, Canto = reports/e06_mid16_eval/soup_1000_2000.json).
  Saga: lm-eval 0.4.13 (acc_norm), newest scored weight average x14m (reports/data/bench26_7b.json saga_latest: mxs 1/2 +
  mean of continued-pretraining steps 12k-14k 1/2); the earlier release mxs (reports/mid39_result.md, 70.03) is not drawn here. The two harnesses were compared on the one model
  scored with both, OLMoE-1B-7B-0125: 69.86 (v13 harness) vs 70.12 (lm-eval), within 0.3; the footnote says so.
Tokens: authors' stated pretraining budgets (reports/data/train_budget.json); ours include mid-training.
Output: reports/charts/epode_family_tokens_vs_avg8.svg
usage: chart_family.py   (stdlib only)"""
import json, math
from make_report14 import C1, GRAY, INK, INK2, MUTED, GRID, AXIS, SURF, FONT, esc

B = json.load(open('reports/data/baselines14.json')); TB = json.load(open('reports/data/train_budget.json'))['models']
CANTO = json.load(open('reports/e06_mid16_eval/soup_1000_2000.json'))['mc']['avg8']
S7 = json.load(open('reports/data/bench26_7b.json')); S0, S1 = S7['saga'], S7['saga_latest']
assert abs(S0['avg8'] - 70.03) < 0.005 and abs(S1['avg8'] - 70.63) < 0.005
assert abs(CANTO - 67.89) < 0.005 and abs(B['allenai__OLMoE-1B-7B-0125']['avg8'] - 69.86) < 0.005   # positive control (memory / reports)
# ours: name, tokens, active, total, avg8
OURS = [('Epode Note 0.5B', 47.2e9, 0.169e9, 0.49e9, 59.04),
        ('Epode Verse 1B', 54.2e9, 0.311e9, 1.1e9, 63.18),
        ('Epode Canto 3.3B', 107.81e9 + 4.19e9, 0.87e9, 3.30e9, CANTO),
        ('Epode Saga 7B', S1['tokens'], 1.39e9, 6.93e9, S1['avg8'])]   # x14m (mxs = 1048576 * (2 * 39000 - 2512) + 1.57e9 tokens)
PUBK = [('OLMoE-1B-7B', 'allenai__OLMoE-1B-7B-0125', None), ('granite-3.1-3b-a800m', 'ibm-granite__granite-3.1-3b-a800m-base', (10e12, 0.8e9)),
        ('granite-3.1-1b-a400m', 'ibm-granite__granite-3.1-1b-a400m-base', None), ('SmolLM2-1.7B', 'HuggingFaceTB__SmolLM2-1.7B', None),
        ('Qwen3-1.7B-Base', 'Qwen__Qwen3-1.7B-Base', None), ('Qwen3-0.6B-Base', 'Qwen__Qwen3-0.6B-Base', None),
        ('OLMo-2-1B', 'allenai__OLMo-2-0425-1B', None)]
PUB = []
for n, k, fix in PUBK:
    t, a = fix or (TB[k]['tokens'], TB[k]['active'])
    PUB.append((n, t, a, B[k]['avg8'], (TB.get(k) or {'moe': True})['moe']))

W, H = 1000, 640
px, py, pw, ph = 80, 132, 640, 390
xr, yr = (10.4, 13.75), (56, 72)
X = lambda t: px + (math.log10(t) - xr[0]) / (xr[1] - xr[0]) * pw
Y = lambda v: py + ph - (v - yr[0]) / (yr[1] - yr[0]) * ph
R = lambda act: 4 + 9 * math.sqrt(act / 1.39e9)
s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" {FONT}>',
     f'<rect width="{W}" height="{H}" fill="{SURF}"/>',
     f'<text x="24" y="34" font-size="20" font-weight="700" fill="{INK}">The Epode family: quality per training token</text>',
     f'<text x="24" y="57" font-size="13" fill="{INK2}">Four MoE base models trained from scratch on 47B to 112B tokens; the public models on the right used 4T to 36T tokens.</text>',
     f'<text x="24" y="76" font-size="11.5" fill="{MUTED}">avg8 = 8 zero-shot tasks on identical items. Marker area = active parameters per token.</text>']
a = s.append
a(f'<circle cx="34" cy="102" r="7" fill="{C1}"/><text x="48" y="106" font-size="12" fill="{INK}" font-weight="650">Epode (ours)</text>')
a(f'<circle cx="160" cy="102" r="7" fill="{GRAY}" fill-opacity="0.5"/><text x="174" y="106" font-size="12" fill="{INK2}">public MoE</text>')
a(f'<rect x="268" y="95" width="14" height="14" fill="{GRAY}" fill-opacity="0.5"/><text x="288" y="106" font-size="12" fill="{INK2}">public dense</text>')
for v in range(56, 73, 4):
    a(f'<line x1="{px}" x2="{px + pw}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}"/>')
    a(f'<text x="{px - 8}" y="{Y(v) + 4:.1f}" font-size="11" fill="{MUTED}" text-anchor="end">{v}</text>')
for t, lab in ((3e10, '30B'), (1e11, '100B'), (3e11, '300B'), (1e12, '1T'), (3e12, '3T'), (1e13, '10T'), (3e13, '30T')):
    a(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{py}" y2="{py + ph}" stroke="{GRID}"/>')
    a(f'<text x="{X(t):.1f}" y="{py + ph + 18}" font-size="11" fill="{MUTED}" text-anchor="middle">{lab}</text>')
a(f'<line x1="{px}" x2="{px + pw}" y1="{py + ph}" y2="{py + ph}" stroke="{AXIS}"/>')
a(f'<text x="{px + pw / 2}" y="{py + ph + 40}" font-size="12" fill="{INK2}" text-anchor="middle">tokens trained (log scale)</text>')
a(f'<text x="{px - 46}" y="{py + ph / 2}" font-size="12" fill="{INK2}" text-anchor="middle" transform="rotate(-90 {px - 46} {py + ph / 2})">avg8 (%)</text>')
# public models, grey; labels in a column right of the plot, sorted by avg8, with leader lines
for n, t, act, v, moe in PUB:
    r = R(act)
    if moe:
        a(f'<circle cx="{X(t):.1f}" cy="{Y(v):.1f}" r="{r:.1f}" fill="{GRAY}" fill-opacity="0.45" stroke="{SURF}" stroke-width="1.5"/>')
    else:
        a(f'<rect x="{X(t) - r * 0.89:.1f}" y="{Y(v) - r * 0.89:.1f}" width="{1.78 * r:.1f}" height="{1.78 * r:.1f}" fill="{GRAY}" fill-opacity="0.45" stroke="{SURF}" stroke-width="1.5"/>')
col = sorted(PUB, key=lambda p: -p[3])
ys = []
for i, (n, t, act, v, moe) in enumerate(col):
    y = max(Y(v) + 4, (ys[-1] + 17) if ys else 0); ys.append(y)
    a(f'<polyline points="{X(t):.1f},{Y(v):.1f} {px + pw + 14},{y - 4:.1f} {px + pw + 22},{y - 4:.1f}" fill="none" stroke="{GRAY}" stroke-width="0.8"/>')
    a(f'<text x="{px + pw + 26}" y="{y:.1f}" font-size="11.5" fill="{INK2}">{esc(n)} <tspan font-weight="650">{v:.1f}</tspan>'
      f'<tspan fill="{MUTED}">, {t / 1e12:.3g}T, {act / 1e9:.2g}B act.</tspan></text>')
# ours: blue line through the four, large markers, labels left/above
pts = ' '.join(f'{X(t):.1f},{Y(v):.1f}' for _, t, _, _, v in OURS)
a(f'<polyline points="{pts}" fill="none" stroke="{C1}" stroke-width="2.2" stroke-opacity="0.6"/>')
LAB = {'Epode Note 0.5B': (14, 4, 'start'), 'Epode Verse 1B': (16, 4, 'start'), 'Epode Canto 3.3B': (18, 10, 'start'), 'Epode Saga 7B': (18, 4, 'start')}
for n, t, act, tot, v in OURS:
    x, y = X(t), Y(v); dx, dy, an = LAB[n]
    a(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{R(act) + 2:.1f}" fill="{C1}" stroke="{SURF}" stroke-width="2"/>')
    a(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" font-size="13" fill="{INK}" font-weight="750" text-anchor="{an}">{esc(n)} {v:.2f}</text>')
    a(f'<text x="{x + dx:.1f}" y="{y + dy + 14:.1f}" font-size="10.5" fill="{MUTED}" text-anchor="{an}">{act / 1e9:.2g}B active / {tot / 1e9:.2g}B, {t / 1e9:.0f}B tokens</text>')
a(f'<text x="24" y="{H - 41}" font-size="10.5" fill="{MUTED}">Note, Verse, Canto and the public models: our harness on identical items. Saga: lm-eval 0.4.13 (acc_norm), Saga v2-preview (weight average); '
  f'on OLMoE-1B-7B, scored with both,</text>')
a(f'<text x="24" y="{H - 26}" font-size="10.5" fill="{MUTED}">the two give 69.86 and 70.12. Tokens: authors\' stated pretraining budgets; ours include mid-training. </text>')
a('</svg>')
open('reports/charts/epode_family_tokens_vs_avg8.svg', 'w').write('\n'.join(s))
print('FAMILY', [(n, round(v, 2)) for n, _, _, _, v in OURS])
