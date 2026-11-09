#!/usr/bin/env python3
"""Every base model up to 3.5B total parameters: avg8 against training compute.

x = training compute = 6 x active parameters x training tokens (the standard Kaplan/Chinchilla FLOP estimate). It folds
both knobs the reader cares about into one number: a bigger active model or a longer run both move a point right.
y = avg8 from our harness on identical items (reports/data/baselines14.json), or unibench (keyframe-dailies 807b802,
same item set) for models we have not re-run. Token counts are the authors' stated pretraining budgets.
The gray step line is the public frontier: the best avg8 any public model reached at or below that compute.
Left out: models with no stated token count (Qwen3.5-0.8B/2B, MiniCPM5-1B, Hunyuan-0.5B, ERNIE-4.5-0.3B, EuroMoE-2.6B),
LFM2-350M/700M/1.2B (released only post-trained with SFT + DPO, not base models),
and Falcon3-1B/3B, which were pruned and distilled from Falcon3-7B so their own token count understates their compute.
Output: reports/charts/le3b_compute_vs_avg8.svg
usage: chart_le3b_compute.py
"""
import json, math
from make_report14 import C1, C2, GRAY, INK, INK2, MUTED, GRID, AXIS, SURF, FONT, esc

B = json.load(open('reports/data/baselines14.json'))
T = json.load(open('reports/data/train_budget.json'))['models']
SOUP = json.load(open('reports/e06_mid16_eval/soup_1000_2000.json'))['mc']['avg8']
START = json.load(open('reports/e06_mid16_eval/baseline.json'))['mc']['avg8']

# public models: (short name, active params, tokens, avg8)
POST_TRAINED = {'LiquidAI__LFM2-350M', 'LiquidAI__LFM2-700M', 'LiquidAI__LFM2-1.2B'}   # released only as SFT+DPO checkpoints
PUB = []
for k, m in T.items():
    v = B.get(k, {})
    if k not in POST_TRAINED and v.get('avg8') is not None and (v.get('params') or 0) <= 3.5e9:
        PUB.append((k.split('__')[1].replace('-Base', '').replace('-base', '').replace('-Pretrain', ''), m['active'], m['tokens'], v['avg8']))
PUB.append(('granite-3.1-3b-a800m', 0.80e9, 10e12, B['ibm-granite__granite-3.1-3b-a800m-base']['avg8']))
# unibench-only models (avg8 from keyframe-dailies UNIBENCH.md; tokens from each model card)
PUB += [('phi-2', 2.78e9, 1.4e12, 73.6), ('Zamba2-2.7B', 2.662e9, 3.1e12, 73.1), ('Zamba2-1.2B', 1.215e9, 3.1e12, 69.1),
        ('granite-4.0-h-micro', 3.191e9, 18e12, 71.7), ('granite-4.0-micro', 3.403e9, 15e12, 71.1),
        ('SmolLM3-3B', 3.075e9, 11.2e12, 71.2), ('Falcon-H1-3B', 3.149e9, 2.5e12, 70.8), ('gemma-2-2b', 2.614e9, 2e12, 70.2),
        ('Qwen2.5-3B', 3.086e9, 18e12, 69.9), ('granite-3.3-2b', 2.534e9, 12e12, 69.3), ('Llama-3.2-3B', 3.213e9, 9e12, 68.9),
        ('stablelm-3b-4e1t', 2.795e9, 4e12, 67.0), ('granite-4.0-h-1b', 1.462e9, 15e12, 67.3), ('gemma-3-1b', 1.0e9, 2e12, 62.9),
        ('Llama-3.2-1B', 1.236e9, 9e12, 61.6)]
OURS = [('Keyframe 500M', 0.169e9, 47.2e9, 59.04), ('Keyframe 1B', 0.311e9, 54.2e9, 63.18),
        ('Keyframe E06 3.3B', 0.87e9, 112.0e9, SOUP)]
E06_START = (0.87e9, 107.8e9, START)
C = lambda act, tok: 6 * act * tok

W, H = 1100, 716
px, py, pw, ph = 96, 118, 800, 470
xr, yr = (19.2, 23.75), (45, 75)
X = lambda c: px + (math.log10(c) - xr[0]) / (xr[1] - xr[0]) * pw
Y = lambda v: py + ph - (v - yr[0]) / (yr[1] - yr[0]) * ph

def need(score):
    """Least compute any public model used to reach this avg8, and which model."""
    ok = [(C(a, t), n) for n, a, t, v in PUB if v >= score]
    return min(ok)

s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" {FONT}>',
     f'<rect width="{W}" height="{H}" fill="{SURF}"/>']
a = s.append
ratios = [need(v)[0] / C(act, tok) for _, act, tok, v in OURS]
a(f'<text x="28" y="36" font-size="21" font-weight="700" fill="{INK}">Same score, a fraction of the compute</text>')
a(f'<text x="28" y="60" font-size="13.5" fill="{INK2}">Every base model up to 3.5B parameters. Public models needed '
  f'{min(ratios):.0f}-{max(ratios):.0f}x more training compute to reach the avg8 each Keyframe model reaches.</text>')
a(f'<text x="28" y="80" font-size="12" fill="{MUTED}">Training compute = 6 x active parameters x training tokens. '
  f'All scores from one harness on identical items.</text>')

for v in range(45, 76, 5):
    a(f'<line x1="{px}" x2="{px + pw}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}"/>')
    a(f'<text x="{px - 10}" y="{Y(v) + 4:.1f}" font-size="11.5" fill="{MUTED}" text-anchor="end">{v}</text>')
for e in range(20, 24):  # decade ticks
    a(f'<line x1="{X(10 ** e):.1f}" x2="{X(10 ** e):.1f}" y1="{py}" y2="{py + ph}" stroke="{GRID}"/>')
    a(f'<text x="{X(10 ** e):.1f}" y="{py + ph + 20}" font-size="11.5" fill="{MUTED}" text-anchor="middle">10<tspan dy="-5" font-size="8.5">{e}</tspan></text>')
a(f'<line x1="{px}" x2="{px + pw}" y1="{py + ph}" y2="{py + ph}" stroke="{AXIS}"/>')
a(f'<text x="{px + pw / 2}" y="{py + ph + 46}" font-size="12.5" fill="{INK2}" text-anchor="middle">'
  f'training compute, FLOPs (log scale)  =  6 x active params x tokens</text>')
a(f'<text x="{px - 52}" y="{py + ph / 2}" font-size="12.5" fill="{INK2}" text-anchor="middle" '
  f'transform="rotate(-90 {px - 52} {py + ph / 2})">avg8 (%)</text>')

# public frontier: best avg8 reached at or below each compute
pts = sorted((C(a_, t), v) for _, a_, t, v in PUB)
best, step = -1, []
for c, v in pts:
    if v > best:
        if step:
            step.append((c, best))
        best = v
        step.append((c, v))
step.append((10 ** xr[1], best))
d = ' '.join(f'{"M" if i == 0 else "L"}{X(c):.1f},{Y(v):.1f}' for i, (c, v) in enumerate(step))
a(f'<path d="{d} L{X(10 ** xr[1]):.1f},{py + ph} L{X(step[0][0]):.1f},{py + ph} Z" fill="{GRAY}" fill-opacity="0.08"/>')
a(f'<path d="{d}" fill="none" stroke="{GRAY}" stroke-width="1.6" stroke-dasharray="5 4"/>')
a(f'<text x="{X(2.2e23):.1f}" y="{Y(74.4):.1f}" font-size="11" fill="{MUTED}" text-anchor="middle">public frontier</text>')

# public points
LABEL = {'phi-2': (-8, -8, 'end'), 'Qwen2.5-3B': (8, 4, 'start'), 'Qwen3-1.7B': (8, 4, 'start'), 'Llama-3.2-3B': (8, -6, 'start'),
         'granite-3.1-3b-a800m': (8, 16, 'start'), 'SmolLM2-360M': (8, 12, 'start'), 'Zamba2-1.2B': (-8, -4, 'end')}
for n, act, tok, v in PUB:
    cx, cy = X(C(act, tok)), Y(v)
    a(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="{C1}" fill-opacity="0.45" stroke="{SURF}" stroke-width="1.5"/>')
    if n in LABEL:
        dx, dy, anc = LABEL[n]
        a(f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" font-size="10.5" fill="{MUTED}" text-anchor="{anc}">{esc(n)}</text>')

# ours: compute gap to the frontier, then the point
for (n, act, tok, v), r in zip(OURS, ratios):
    c0, (c1, who) = C(act, tok), need(v)
    x0, x1, yy = X(c0), X(c1), Y(v)
    a(f'<line x1="{x0 + 12:.1f}" x2="{x1 - 7:.1f}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{C2}" stroke-width="1.6" stroke-dasharray="2 4" stroke-opacity="0.85"/>')
    a(f'<circle cx="{x1:.1f}" cy="{yy:.1f}" r="7" fill="none" stroke="{C2}" stroke-width="1.4"/>')
    a(f'<text x="{(x0 + x1) / 2:.1f}" y="{yy - 7:.1f}" font-size="12.5" fill="{C2}" font-weight="700" text-anchor="middle">{r:.0f}x less compute</text>')
xs, ys, xe, ye = X(C(*E06_START[:2])), Y(E06_START[2]), X(C(OURS[2][1], OURS[2][2])), Y(OURS[2][3])
a(f'<circle cx="{xs:.1f}" cy="{ys:.1f}" r="6" fill="{SURF}" stroke="{C2}" stroke-width="1.8"/>')
a(f'<line x1="{xs:.1f}" x2="{xe:.1f}" y1="{ys - 7:.1f}" y2="{ye + 12:.1f}" stroke="{C2}" stroke-width="1.6"/>')
a(f'<text x="{xs + 10:.1f}" y="{ys + 4:.1f}" font-size="10.5" fill="{C2}" text-anchor="start">before mid-training {E06_START[2]:.1f}</text>')
for n, act, tok, v in OURS:
    cx, cy = X(C(act, tok)), Y(v)
    a(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="10" fill="{C2}" stroke="{SURF}" stroke-width="2.5"/>')
    a(f'<text x="{cx:.1f}" y="{cy - 17:.1f}" font-size="13.5" fill="{INK}" font-weight="700" text-anchor="middle">{esc(n)} {v:.1f}</text>')
    sx, sy, sa = (cx - 16, cy + 4, 'end') if n.startswith('Keyframe E06') else (cx, cy + 25, 'middle')
    a(f'<text x="{sx:.1f}" y="{sy:.1f}" font-size="10.5" fill="{INK2}" text-anchor="{sa}">'
      f'{act / 1e9:.2f}B active x {tok / 1e9:.0f}B tokens</text>')

# legend
lx, ly = px + 28, py + ph - 70
a(f'<rect x="{lx - 12}" y="{ly - 18}" width="222" height="76" rx="6" fill="{SURF}" stroke="{GRID}"/>')
a(f'<circle cx="{lx + 6}" cy="{ly}" r="8" fill="{C2}"/><text x="{lx + 22}" y="{ly + 4}" font-size="12.5" fill="{INK}" font-weight="650">Keyframe (ours)</text>')
a(f'<circle cx="{lx + 6}" cy="{ly + 24}" r="4.5" fill="{C1}" fill-opacity="0.45"/><text x="{lx + 22}" y="{ly + 28}" font-size="12" fill="{INK2}">public base models ({len(PUB)})</text>')
a(f'<circle cx="{lx + 6}" cy="{ly + 46}" r="6" fill="none" stroke="{C2}" stroke-width="1.4"/><text x="{lx + 22}" y="{ly + 50}" font-size="11.5" fill="{INK2}">cheapest public model with the same score</text>')

a(f'<text x="28" y="{H - 54}" font-size="10.5" fill="{MUTED}">avg8 = HellaSwag, ARC-E, ARC-C, PIQA, WinoGrande, BoolQ, OBQA, SciQ. Token counts as stated by the authors; '
  f'Keyframe E06 = 107.8B pretraining + 4.2B mid-training tokens.</text>')
a(f'<text x="28" y="{H - 38}" font-size="10.5" fill="{MUTED}">Left out: models with no stated token count (Qwen3.5-0.8B/2B, MiniCPM5-1B, Hunyuan-0.5B, ERNIE-4.5-0.3B, EuroMoE-2.6B) '
  f'and Falcon3-1B/3B (distilled from a 7B teacher).</text>')
a(f'<text x="28" y="{H - 22}" font-size="10.5" fill="{MUTED}">Also left out: LFM2-350M/700M/1.2B, released only as post-trained (SFT + DPO) checkpoints. '
  f'Keyframe E06 starts from its released checkpoint, which had a short SFT stage.</text>')
a('</svg>')
open('reports/charts/le3b_compute_vs_avg8.svg', 'w').write('\n'.join(s))
for (n, act, tok, v), r in zip(OURS, ratios):
    print(n, v, f'{C(act, tok):.2e}', 'needs', need(v), f'{r:.0f}x')
print(len(PUB), 'public models')
